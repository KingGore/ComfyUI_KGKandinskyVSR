"""ComfyUI_KGKandinskyVSR — Kandinsky 6.0 Video Super-Resolution for ComfyUI, as image frames.

Two nodes:
  - KG Load Kandinsky Video SR Models: the SR DiT, the KVAE and the x2 / x4 latent upscalers.
  - KG Kandinsky Video SR Upscale: tiled VSR that returns the upscaled frames as an IMAGE batch.

The video engine in kg_kandinsky_vsr/ is derived from ComfyUI-KandinskySR by
PedroMarinhoDev (GPL-3.0); see NOTICE and README for the attribution.
"""
from typing_extensions import override

from comfy_api.latest import ComfyExtension, io

from .nodes.kg_kandinsky_video_sr import KGKandinskyVideoSRUpscale
from .kg_kandinsky_vsr.video.nodes import KGLoadKandinskyVideoSRModels


class KGKandinskyVSRExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [KGLoadKandinskyVideoSRModels, KGKandinskyVideoSRUpscale]


async def comfy_entrypoint() -> KGKandinskyVSRExtension:
    return KGKandinskyVSRExtension()


__all__ = ["comfy_entrypoint"]
