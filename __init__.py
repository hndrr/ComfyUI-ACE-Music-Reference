"""ComfyUI entry point for ACE Music Flash voice and style references."""

from .ace_music_reference.nodes import AceMusicReference

NODE_CLASS_MAPPINGS = {"AceMusicReference": AceMusicReference}
NODE_DISPLAY_NAME_MAPPINGS = {"AceMusicReference": "ACE Music Flash · Voice & Style Reference"}
WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
