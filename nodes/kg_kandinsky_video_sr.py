"""KG Kandinsky Video SR Upscale — Kandinsky 视频超分,输出放大后的 IMAGE 帧。

仿照 ComfyUI-KandinskySR 的 `Kandinsky Video SR Upscale`,区别只在输出:
原节点把拼接好的帧直接丢给编码器、产出一个(有损)mp4;本节点**只输出
IMAGE 帧**,即真正放大后的逐帧画面(按输出顺序,已含窗口交叉淡化),
可以直接接 VHS_VideoCombine / SaveImage / 下游节点,自己选编码器与码率,
或者干脆只保存 PNG 序列(不落盘、不重新编码)。

推理引擎随插件一起分发(`kg_kandinsky_vsr.video`,改自 ComfyUI-KandinskySR),
模型对象由本插件自带的 "KG Load Kandinsky Video SR Models" 节点提供,因此本插件
不依赖 ComfyUI-KandinskySR 即可独立运行。

实现要点(推理与原节点一致):
  - 输入帧按 temporal window 分块,每个 window 内做 KVAE 编码 → latent 放大
    → DiT 两步 pi-Flow → 解码 → 拼 tile,相邻 window 重叠 9 帧线性交叉淡化;
  - 交叉淡化后的最终 uint8 帧被 `.to("cpu")` 留一份,全部结束后一次性拼成
    float32 [T,H,W,3] / 255 的 IMAGE batch。

控制台(ssh 日志)输出与 sampler 节点同款的 tqdm 进度条:每完成一次 DiT 调用 /
解码一个 tile 更新一格,进度条带速率和剩余时间;每次更新另起一行打印单步耗时、
平均步时、已用时间和 ETA。多窗口时每窗口结束再打一行窗口进度和总 ETA。

⚠️ IMAGE batch 是整段视频全部帧同时驻留内存,输出尺寸越大/帧数越多内存越大
   (1080p 361 帧约 9 GB)。输出是唯一结果,无法像原节点那样只留文件。

倍率选项(scale 下拉直接选,1.25x ~ 4x 共 10 档):
  模型只带 x2 / x4 两个 latent 放大器,上游的 2.25x 就是「像素域 1.125x 双线性预缩放
  × 2x」。其余倍率沿用同一机制拆成 总倍率 S = tiling × pre:
  - pre > 1(如 2.5x → 1.25×2):先把输入双线性放大,再走原生任务,输入细节不丢;
  - pre < 1(如 1.5x → 0.75×2、3x → 0.75×4):先把输入缩小,再走原生任务 ——
    模型任务不变,但真实细节被丢弃,由模型重新生成。
    耗时按 tile 数跳变:896×512 源下 1.25x/1.5x=4 tile、1.75x=6、2x=9、
    2.25x/2.5x=12、2.75x=16、3x=20、3.5x/4x=30。
  DiT 本身不感知倍率(每 tile 恒为 512×768),除了 pre 与输出尺寸,推理路径完全不变。
"""

import logging
import math
import threading
import time

import numpy as np
import torch
from tqdm.auto import tqdm

import comfy.model_management
import comfy.utils
from comfy_api.latest import io

from ..kg_kandinsky_vsr.video import pipeline, video_io

logger = logging.getLogger(__name__)

# 与上游 kandinsky_sr/video/nodes.py 的 SCALES 保持一致;
# 硬编码是为了在 define_schema 阶段不依赖插件是否已导入(注册期也能出下拉选项)。
# 模型只提供 x2 / x4 两个 latent 放大器;总倍率 = tiling × 像素域预缩放 pre
# (上游 pipeline.SCALES,2.25x 就是 1.125 × 2)。除官方三档外,其余倍率都按这套
# 机制自动拆解,见 _scale_config()。
_SCALES = {
    "1.25x": 1.25, "1.5x": 1.5, "1.75x": 1.75,
    "2x": 2.0, "2.25x": 2.25, "2.5x": 2.5, "2.75x": 2.75,
    "3x": 3.0, "3.5x": 3.5, "4x": 4.0,
}

def _auto_base(scale):
    """选 x2 还是 x4:取与目标倍率「对数距离」更近的固定放大器(1.5→2,2.5→2,3→4,3.5→4)。"""
    return 2 if abs(math.log(scale / 2.0)) <= abs(math.log(scale / 4.0)) else 4


def _scale_config(scale):
    """倍率 → Plan 需要的 (tiling, pre):总倍率 = tiling(固定 x2/x4 放大器)× pre(像素域双线性预缩放)。

    2x / 4x 得到 (2,1)/(4,1),2.25x 得到 (2,1.125)——与官方完全一致。
    其余倍率取对数距离更近的放大器(1.5→2,3→4),pre = scale/tiling:
      pre > 1:先把输入双线性放大(pre=1.5 即 1.5x),再走原生 2x/4x 任务,输入细节不丢;
      pre < 1:先缩小输入(1.5x → 0.75),再走原生任务——模型任务不变,但真实细节被丢弃。
    """
    tiling = _auto_base(scale)
    return tiling, scale / tiling


def _fmt_seconds(seconds):
    """时长 → ‘35.1s’ / ‘4m12s’ / ‘1h02m03s’,用于每步日志和 ETA。"""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{sec:02d}s"


class _ConsoleProgress:
    """ComfyUI 网页进度条 + 控制台 tqdm + 每步耗时/ETA。

    pipeline 每完成一次 DiT 调用、或解码一个 tile 就调一次 update(1)
    (latent 拼接模式下解码是一批,update(n));total = windows × tiles × (nfe + 1),
    与上游自己的 ProgressBar 一致。多卡时 update 来自各 worker 线程,所以计数和
    日志都加锁。

    控制台长这样(和 sampler 的 tqdm 一样,进 ssh 日志/重定向也可见):
        Kandinsky VSR 1.5x w1/2: 42%|####      | 18/43 [00:35<00:48, 1.95s/step]
        [Kandinsky VSR] 18/43 (41.9%) | this 1.83s (1.83s/step) | avg 1.95s | elapsed 35.1s | ETA 48.7s
    """

    def __init__(self, total, desc="Kandinsky VSR"):
        self.total = max(1, int(total))
        self.done = 0
        self._bar = comfy.utils.ProgressBar(self.total)  # 网页 UI 的进度
        self._tqdm = tqdm(total=self.total, desc=desc, unit="step", dynamic_ncols=True,
                          smoothing=0.1, mininterval=0.5, leave=True)
        now = time.perf_counter()
        self._started = self._last = now
        self._lock = threading.Lock()

    def set_description(self, desc):
        """窗口切换时更新前缀(不影响总进度)。"""
        self._tqdm.set_description_str(desc, refresh=False)

    def update(self, n=1):
        n = int(n)
        if n <= 0:
            return
        with self._lock:
            self._bar.update(n)
            self._tqdm.update(n)
            now = time.perf_counter()
            step_time = now - self._last
            self._last = now
            self.done = min(self.total, self.done + n)
            elapsed = now - self._started
            avg = elapsed / max(1, self.done)
            eta = avg * (self.total - self.done)
            # tqdm.write 会先擦掉进度条再输出,终端里不会花屏
            self._tqdm.write(
                f"[Kandinsky VSR] {self.done}/{self.total} ({100.0 * self.done / self.total:.1f}%)"
                f" | this {step_time:.2f}s ({step_time / n:.2f}s/step)"
                f" | avg {avg:.2f}s/step | elapsed {_fmt_seconds(elapsed)} | ETA {_fmt_seconds(eta)}"
            )

    def close(self):
        try:
            self._tqdm.close()
        except Exception:
            pass


def _stack_images(chunks, written, out_h, out_w):
    """把逐块收集的 uint8 [n,H,W,3](CPU)拼成 float32 [T,H,W,3] ∈ [0,1] 的 IMAGE batch。"""
    if not chunks or written <= 0:
        return torch.zeros((0, out_h, out_w, 3), dtype=torch.float32)
    out = torch.empty((written, out_h, out_w, 3), dtype=torch.float32)
    pos = 0
    for chunk in chunks:
        take = min(chunk.shape[0], written - pos)
        if take <= 0:
            break
        out[pos:pos + take] = chunk[:take].float().mul_(1.0 / 255.0)
        pos += take
    return out[:pos]


class KGKandinskyVideoSRUpscale(io.ComfyNode):
    """Kandinsky 视频超分,直接输出放大后的 IMAGE 帧。

    推理行为与上游 Kandinsky Video SR Upscale 完全一致,只是不编码、不落盘。
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KGKandinskyVideoSRUpscale",
            display_name="KG Kandinsky Video SR Upscale",
            category="KG Kandinsky VSR",
            description="Tiled video super-resolution with the Kandinsky 6.0 VSR pipeline, returning the upscaled frames as an "
                        "IMAGE batch (no encoding, no file). Same inference as Kandinsky Video SR Upscale: each tile is "
                        "upscaled in latent space, refined by the DiT in two steps and decoded, and the tiles are blended. "
                        "Sources faster than 24 fps are thinned to 24 fps. Clips longer than window_frames (361, 15 s) run "
                        "in overlapping windows, cross-faded where they meet.",
            inputs=[
                io.Custom("KANDINSKY_VIDEO_SR").Input("models", tooltip="From KG Load Kandinsky Video SR Models."),
                io.Image.Input("images", tooltip="The frames to upscale, in order, at the fps below."),
                io.Combo.Input("scale", options=list(_SCALES), default="2x",
                               tooltip="Output size = input x scale. The model only ships fixed x2 / x4 latent upscalers, so "
                                       "the factor is built as tiling x pixel pre-scale: 2.25x = 1.125 x 2 (official). "
                                       "1.5x = 0.75 x 2, 3x = 0.75 x 4: the model still does its native task, but a pre of "
                                       "<1 shrinks the input first, so real detail is lost and the model re-synthesizes "
                                       "it. Time follows the tile count, which jumps: on 896x512, 1.25x/1.5x are 4 tiles, "
                                       "1.75x is 6, 2x is 9, 2.25x/2.5x are 12, 3x is 20, 4x is 30."),
                io.Int.Input("seed", default=42, min=0, max=0xffffffffffffffff, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Seed of the start noise; tile i uses seed + i (the reference's default is 42)."),
                io.Float.Input("overlap", default=0.2, min=0.0, max=0.9, step=0.05, advanced=True,
                               tooltip="Least overlap between neighbouring tiles, as a fraction of the tile; the grid takes the "
                                       "fewest tiles that keep it. More overlap: more tiles, smoother seams."),
                io.Float.Input("fps", default=24.0, min=1.0, max=240.0, step=0.001, optional=True,
                               tooltip="Frame rate of the input frames; used for window planning and thinning to 24 fps."),
                io.Combo.Input("kernels", options=["fast", "exact"], default="fast", optional=True,
                               tooltip="fast: the DiT's attention with float16 P V, its norms in fused kernels and the KVAE "
                                       "decode in float16 (CUDA with Triton): at the reference's own bf16 noise, faster. "
                                       "exact: the reference's arithmetic."),
                io.Int.Input("window_frames", default=361, min=17, max=505, step=8, advanced=True, optional=True,
                             tooltip="Longest piece of the clip the model sees at once (1 + 8k frames; it was trained on 121 "
                                     "and holds up to 361). A longer clip runs in windows of this many frames that share 9 "
                                     "frames, cross-faded where they meet; detail softens briefly at each join."),
                io.Combo.Input("stitch", options=["pixels", "latent"], default="pixels", optional=True,
                               tooltip="pixels: decode every tile and blend the frames, as the reference does. latent: blend "
                                       "the tiles' latents and decode the whole frame once: about 2x faster to decode, a "
                                       "little sharper where tiles overlap (kernels fast on a CUDA card)."),
            ],
            outputs=[
                io.Image.Output(display_name="images",
                                tooltip="The upscaled frames, in order, as float32 [T,H,W,3] in [0,1] (blended, no recompression). "
                                        "The whole clip is held in RAM: 1080p x 361 frames is about 9 GB."),
            ],
        )

    @classmethod
    def execute(cls, models, images, scale, seed, overlap=0.2, fps=24.0, kernels="fast", stitch="pixels",
                window_frames=361) -> io.NodeOutput:
        if scale not in _SCALES:
            raise ValueError(f"KG Kandinsky Video SR Upscale: unknown scale {scale!r}; options: {list(_SCALES)}")
        scale_value = _SCALES[scale]
        tiling, pre = _scale_config(scale_value)
        if pre != 1.0:
            logger.info("KG Kandinsky VSR: scale %g -> latent x%d with %.3gx pixel pre-scale", scale_value, tiling, pre)
        if images is None or len(images) == 0:
            raise ValueError("KG Kandinsky Video SR Upscale: the images input has no frames")
        source = video_io.ArrayFrames(images, fps)
        started = time.perf_counter()
        device = models.cards[0].device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        try:
            return cls.run(models, source, scale_value, (tiling, pre), seed, overlap,
                           kernels, stitch, window_frames, device, started)
        finally:
            source.close()

    @classmethod
    def run(cls, models, source, scale, tiling_pre, seed, overlap, kernels, stitch, window_frames, device, started):
        """与上游 KandinskyVideoSRUpscale.run 相同:推理路径一致,只是把最终帧全部收集成 IMAGE;
        自定义倍率的 (tiling, pre) 登记进 pipeline.SCALES。"""
        indices, rate = pipeline.frame_plan(source.total, float(source.fps))
        first = source.get(indices[0], indices[0] + 1) if indices else []
        if not len(first):
            raise ValueError("KG Kandinsky Video SR Upscale: the input has no frames")
        count = [len(indices)]  # the container's count until the source runs out earlier
        if rate != float(source.fps):
            logger.info("KG Kandinsky VSR: %d source frames at %.3f fps -> %d frames at %g fps", source.total, float(source.fps), count[0], rate)
        buffer, buffer_start = [first[0]], 0  # the source frames of the current window, from clip frame buffer_start

        def read_until(stop):
            """Source frames up to clip frame `stop`; a file that ends earlier than its container says sets count."""
            while buffer_start + len(buffer) < min(stop, count[0]):
                got = source.get(indices[buffer_start + len(buffer)], indices[buffer_start + len(buffer)] + 1)
                if not len(got):
                    count[0] = buffer_start + len(buffer)
                    break
                buffer.append(got[0])

        # the first window and one frame past it before planning, so the windows come from the frames the file holds
        read_until(window_frames + 1)
        starts, padded = pipeline.window_starts(count[0], window_frames)
        span = window_frames if len(starts) > 1 else padded
        pipeline.SCALES[scale] = tiling_pre  # 自定义倍率:Plan 只认这张表
        plan = pipeline.Plan(span, first.shape[1], first.shape[2], scale, overlap)
        out_h, out_w = plan.out_size
        logger.info("KG Kandinsky VSR: %d frames %dx%d -> %dx%d (x%g = %dx latent, %.3gx pre), %d window(s) of %d frames, "
                    "%d tiles of %dx%d, seed %d, kernels %s, stitch %s", count[0], first.shape[2],
                    first.shape[1], out_w, out_h, scale, plan.tiling, plan.pre, len(starts), span, len(plan.tiles),
                    plan.tile[1], plan.tile[0], seed, kernels, stitch)

        def window_video(start):
            nonlocal buffer, buffer_start
            buffer, buffer_start = buffer[start - buffer_start:], start
            read_until(start + span + 1)  # one frame past the window, so a short file ends the loop before another window
            frames = buffer[:span] + buffer[-1:] * (span - len(buffer))  # past the clip's end: copies of its last frame
            return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()

        upscaler = models.upscaler(plan.tiling)
        steps = len(starts) * len(plan.tiles) * (models.cards[0].dit.sampler["nfe"] + 1)
        progress = _ConsoleProgress(steps, desc=f"Kandinsky VSR {scale:g}x")
        timings, written = {}, [0]
        collected = []  # uint8 [n,H',W',3] on the CPU, in output order
        try:
            with comfy.model_management.cuda_device_context(device):

                def put(frames):
                    take = min(frames.shape[0], count[0] - written[0])
                    if take > 0:
                        collected.append(frames[:take].to("cpu"))
                        written[0] += take

                held, prev_end = None, None  # the previous window's last frames, not written yet, and its end
                for k, start in enumerate(starts):
                    if start >= count[0]:
                        break
                    progress.set_description(f"Kandinsky VSR {scale:g}x w{k + 1}/{len(starts)}")
                    video_u8 = window_video(start)
                    last = k == len(starts) - 1 or starts[k + 1] >= count[0] or count[0] <= start + span
                    fade = prev_end - pipeline.WINDOW_OVERLAP if held is not None else start
                    keep_from = start + span if last else start + span - pipeline.WINDOW_OVERLAP
                    new_held, position = [], [start]

                    def emit(chunk, fade=fade, keep_from=keep_from, held=held, new_held=new_held, position=position):
                        f0 = position[0]
                        position[0] += chunk.shape[0]
                        for a, b, part in ((None, fade, "skip"), (fade, prev_end if held is not None else fade, "blend"),
                                           (prev_end if held is not None else fade, keep_from, "write"), (keep_from, None, "hold")):
                            lo = max(f0, a) if a is not None else f0
                            hi = min(f0 + chunk.shape[0], b) if b is not None else f0 + chunk.shape[0]
                            if hi <= lo or part == "skip":
                                continue
                            frames = chunk[lo - f0:hi - f0]
                            if part == "blend":
                                weight = (torch.arange(lo - fade, hi - fade, device=frames.device) + 1).view(-1, 1, 1, 1) / (pipeline.WINDOW_OVERLAP + 1)
                                frames = (held[lo - fade:hi - fade].float() * (1 - weight) + frames.float() * weight).round_().to(torch.uint8)
                            if part == "hold":
                                new_held.append(frames.clone())
                            else:
                                put(frames)

                    part = pipeline.upscale(models.cards, upscaler, video_u8, plan, seed, emit, kernels=kernels,
                                            stitch_mode=stitch, first_frame=None if len(starts) == 1 else start // 4,
                                            progress=progress)
                    for key, value in part.items():
                        if isinstance(value, float):
                            timings[key] = timings.get(key, 0.0) + value
                        elif isinstance(value, tuple):
                            timings[key] = tuple(round(a + b, 2) for a, b in zip(timings.get(key, (0, 0)), value))
                        else:
                            timings[key] = value
                    held, prev_end = (torch.cat(new_held) if new_held else None), start + span
                    if len(starts) > 1:
                        done_windows = k + 1
                        window_elapsed = time.perf_counter() - started
                        window_eta = window_elapsed / done_windows * (len(starts) - done_windows)
                        logger.info("KG Kandinsky VSR: window %d/%d (frames %d-%d) done at %.1f s (ETA %.1f s), "
                                    "peak VRAM %.1f GB", done_windows, len(starts), start,
                                    min(start + span, count[0]) - 1, window_elapsed, window_eta,
                                    torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0)
                    if last:
                        break
        finally:
            progress.close()
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        logger.info("KG Kandinsky VSR: %d frames in %.1f s (%s), peak VRAM %.1f GB", written[0], elapsed,
                    ", ".join(f"{k} {v:.1f} s" if isinstance(v, float) else f"{k} {v}" for k, v in timings.items()), peak)
        images_out = _stack_images(collected, written[0], out_h, out_w)
        collected = None
        return io.NodeOutput(images_out)
