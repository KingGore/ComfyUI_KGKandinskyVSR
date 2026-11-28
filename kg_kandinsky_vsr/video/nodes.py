"""The model loader of ComfyUI_KGKandinskyVSR.

Adapted from ComfyUI-KandinskySR's `Load Kandinsky Video SR Models`
(https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR, GPL-3.0), renamed to
`KG Load Kandinsky Video SR Models` and bundled so this plugin runs on its own.
"""
import logging
import os

import torch

import comfy.model_management
import folder_paths
from comfy_api.latest import io

from . import kvae as kvae_module
from . import latent_upscaler as lu_module
from . import pipeline
from .loader import load_dit

log = logging.getLogger("KGKandinskyVSR")


def _files(folder, prefix):
    return [f for f in folder_paths.get_filename_list(folder) if os.path.basename(f).startswith(prefix)]


def _other_gpus():
    """CUDA devices other than ComfyUI's, as "cuda:N (name)"."""
    if not torch.cuda.is_available():
        return []
    main = comfy.model_management.get_torch_device()
    return [f"cuda:{i} ({torch.cuda.get_device_name(i)})" for i in range(torch.cuda.device_count())
            if torch.device("cuda", i) != main]


def _default(files, preferred):
    return next((f for f in files if f.endswith(preferred)), files[0] if files else None)


class VideoSRModels:
    """The model set: a DiT and a KVAE per card (pipeline.Card), the latent upscalers on the main card, each loaded
    on the first run at its scale."""

    def __init__(self, cards, upscaler_paths):
        self.cards, self.upscaler_paths, self.upscalers = cards, upscaler_paths, {}

    def upscaler(self, scale):
        if scale not in self.upscalers:
            self.upscalers[scale] = lu_module.load_latent_upscaler(self.upscaler_paths[scale])
        return self.upscalers[scale]


class KGLoadKandinskyVideoSRModels(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        dits = _files("diffusion_models", "kandinsky6_vsr")
        vaes = _files("vae", "kandinsky_kvae")
        x2 = _files("latent_upscale_models", "kandinsky6_sr_latent_upscaler_x2")
        x4 = _files("latent_upscale_models", "kandinsky6_sr_latent_upscaler_x4")
        return io.Schema(
            node_id="KGLoadKandinskyVideoSRModels",
            display_name="KG Load Kandinsky Video SR Models",
            category="KG Kandinsky VSR",
            description="Loads Kandinsky 6.0 Video Super-Resolution 2.0: the SR DiT, the KVAE video autoencoder and the x2 "
                        "and x4 latent upscalers (each read when a run first needs it). Same loader as the one in "
                        "ComfyUI-KandinskySR, bundled so this plugin works on its own.",
            inputs=[
                io.Combo.Input("dit", options=dits, default=_default(dits, "_bf16.safetensors"),
                               tooltip="models/diffusion_models: kandinsky6_vsr_2.0_distilled2steps_bf16 (tools/convert_vsr_dit.py)."),
                io.Combo.Input("kvae", options=vaes, default=_default(vaes, "_bf16.safetensors"),
                               tooltip="models/vae: kandinsky_kvae_3d_2.0_t4s16 (tools/convert_kvae.py)."),
                io.Combo.Input("upscaler_x2", options=x2, default=_default(x2, "_bf16.safetensors"),
                               tooltip="models/latent_upscale_models: the x2 latent upscaler, used by the 2x and 2.25x routes."),
                io.Combo.Input("upscaler_x4", options=x4, default=_default(x4, "_bf16.safetensors"),
                               tooltip="models/latent_upscale_models: the x4 latent upscaler, used by the 4x route."),
                io.Combo.Input("second_gpu", options=["none"] + _other_gpus(), default="none", advanced=True, optional=True,
                               tooltip="Run tiles on a second card too: it gets its own copy of the DiT and the KVAE (about "
                                       "6.5 GB more RAM) and takes the next tile whenever it is free, so a faster card does "
                                       "more of them. Each card computes in its own arithmetic: a tile from another card model "
                                       "differs at the bf16 noise level."),
            ],
            outputs=[io.Custom("KANDINSKY_VIDEO_SR").Output(display_name="models")],
        )

    @classmethod
    def execute(cls, dit, kvae, upscaler_x2, upscaler_x4, second_gpu="none") -> io.NodeOutput:
        path = lambda folder, name: folder_paths.get_full_path_or_raise(folder, name)  # noqa: E731
        devices = [None] + ([torch.device(second_gpu.split(" ")[0])] if second_gpu != "none" else [])
        cards = [pipeline.Card(load_dit(path("diffusion_models", dit), device=device),
                               kvae_module.load_kvae(path("vae", kvae), device=device)) for device in devices]
        return io.NodeOutput(VideoSRModels(cards, {2: path("latent_upscale_models", upscaler_x2),
                                                    4: path("latent_upscale_models", upscaler_x4)}))


NODES = [KGLoadKandinskyVideoSRModels]
