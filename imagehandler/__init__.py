"""2D Animated Imagehandler.

Three tools share one Qt-free core (``imagehandler.core``):

1. Character extraction (magic-wand segmentation, matte cleanup).
2. Layer split + natural visual ordering, PSD export.
3. Live VTuber rigging studio (PSD -> meshes -> rig -> face tracking -> OBS).
"""

__version__ = "0.1.0"
