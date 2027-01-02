"""ComfyUI entry point for ACE Music Flash voice and style references."""

from .ace_music_reference.nodes import (
    AceMusicReference, AceMusicReferenceClip, AceMusicReferenceLatent, AceMusicReferenceTrim,
)

NODE_CLASS_MAPPINGS = {
    "AceMusicReference": AceMusicReference,
    "AceMusicReferenceClip": AceMusicReferenceClip,
    "AceMusicReferenceLatent": AceMusicReferenceLatent,
    "AceMusicReferenceTrim": AceMusicReferenceTrim,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AceMusicReference": "ACE Music Flash · Voice & Style Reference",
    "AceMusicReferenceClip": "ACE Music Flash Reference CLIP",
    "AceMusicReferenceLatent": "ACE Music Flash Reference Latent",
    "AceMusicReferenceTrim": "ACE Music Flash Trim Reference",
}
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
