# ComfyUI_KGKandinskyVSR

Kandinsky 6.0 Video Super-Resolution 2.0 for ComfyUI — upscales a clip and returns the result as **image frames** instead of a re-encoded video file.

Built on [ComfyUI-KandinskySR](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR) by **PedroMarinhoDev**. See [Credits](#credits).

## Nodes

| Node | What it does |
| --- | --- |
| **KG Load Kandinsky Video SR Models** | Loads the SR DiT, the KVAE video autoencoder and the x2 / x4 latent upscalers. Optional second GPU. |
| **KG Kandinsky Video SR Upscale** | Tiled video super-resolution. Returns the upscaled frames, in order and cross-faded between windows, as an `IMAGE` batch. |

## Why this fork

- **Images out, not a video file.** The frames go to `VHS_VideoCombine`, `SaveImage`, a PNG sequence, or any downstream node, with your own codec and bitrate.
- **10 scale presets**, 1.25x to 4x. The model ships fixed x2 / x4 latent upscalers; every factor is built as `latent upscaler × pixel pre-scale` (the official 2.25x is 1.125 × 2). Note that a pre-scale below 1 (1.5x, 3x, …) shrinks the input first, so real detail is dropped and the model re-synthesizes it.
- **Console progress** in the SSH log: a tqdm bar plus per-step time, average, elapsed and ETA, and a VRAM peak per window.
- Inference is unchanged from the original node: KVAE-encode each temporal window, upscale the latent, two-step pi-Flow DiT refine, decode, blend the tiles.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/KingGore/ComfyUI_KGKandinskyVSR.git
```

Restart ComfyUI. Requires ComfyUI **0.44+** (`comfy_api.latest`); no extra dependencies beyond ComfyUI's own (`torch`, `av`, `tqdm`).

Both nodes are under **KG Kandinsky VSR** in the node menu.

## Models

Download the converted ComfyUI files from [PedroMarinhoDev/Kandinsky-SR-ComfyUI](https://huggingface.co/PedroMarinhoDev/Kandinsky-SR-ComfyUI):

| File | Folder |
| --- | --- |
| `kandinsky6_vsr_2.0_distilled2steps_bf16.safetensors` | `models/diffusion_models` |
| `kandinsky_kvae_3d_2.0_t4s16_bf16.safetensors` | `models/vae` |
| `kandinsky6_sr_latent_upscaler_x2_bf16.safetensors` | `models/latent_upscale_models` |
| `kandinsky6_sr_latent_upscaler_x4_bf16.safetensors` | `models/latent_upscale_models` |

Alternatively, convert the original [Diffusers bundle](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) yourself with the scripts in `tools/`.

## Usage

```
Load image / video frames ──► KG Kandinsky Video SR Upscale ──► VHS Video Combine
        KG Load Kandinsky Video SR Models ──┘
```

The `models` output of the loader plugs into `models` on the upscaler. `images` takes a `[T,H,W,3]` batch in `[0,1]` and `fps` sets its frame rate; sources faster than 24 fps are thinned to 24 fps, as in the original pipeline.

**Memory:** the whole clip is held in RAM as one `IMAGE` batch (about 9 GB for 1080p × 361 frames). Clips longer than `window_frames` (361, ~15 s) run in overlapping windows and are cross-faded at the joins; raise `window_frames` only up to 505.

## Credits

This plugin exists because of the work of others:

- **[ComfyUI-KandinskySR](https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR)** by **PedroMarinhoDev** — the original ComfyUI plugin. Its video pipeline, kernels, KVAE, latent upscalers, video I/O and conversion tools are bundled here (under `kg_kandinsky_vsr/` and `tools/`), and the loader node is shipped as **KG Load Kandinsky Video SR Models**. Special thanks to PedroMarinhoDev for building and releasing it.
- **[Kandinsky 6.0 Video Super-Resolution 2.0](https://github.com/kandinskylab/kandinsky-video-sr)** by **kandinskylab** (MIT) — the model and the reference implementation.
- **[ComfyUI-ReCaVSR](https://github.com/PedroMarinhoDev/ComfyUI-ReCaVSR)** by PedroMarinhoDev — the streamed video I/O this pipeline builds on.

This plugin is not affiliated with kandinskylab or with ComfyUI-KandinskySR.

## License

GPL-3.0, the same licence as the upstream plugin. See [LICENSE](LICENSE), [LICENSE-MIT](LICENSE-MIT) and [NOTICE](NOTICE) for the full attribution.
