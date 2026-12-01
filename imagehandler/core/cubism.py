"""Cubism-ready PSD export.

Live2D Cubism has no public writer for a rigged ``.moc3`` or ``.cmox``, so there
is no legitimate way to hand it a *finished* model. What this module does
instead is make the hand-off clean, which is where most of the pain usually is:

1. **Cubism's naming convention** — ``Head``, ``Eye_L_Lid``, ``Mouth_Upper`` …
   Renaming by hand across fifty layers is where mistakes creep in.
2. **Part folders** — Cubism's *Import PSD* dialog turns PSD groups into folders
   in the part list, which is the difference between a usable template and a
   flat wall of layers.
3. **Trimmed, true-offset layers** — the writer already trims to opaque bounds and
   keeps each layer's original position, so art lines up on import and meshing
   is not fighting transparent padding.
4. **A manifest** — ``cubism_manifest.json`` records every layer's part, expected
   parameter roles, depth order and a suggested mesh grid, so the rig you build
   in Cubism matches the one this app would build.

Deliberate non-goals: no ``.cmox``, no ``.moc3``, no attempt to write Cubism's
internal project format. The output is a normal, well-formed PSD plus JSON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .layers import Layer, LayerStack
from .naming import Part
from .ordering import visual_rank
from .psd_writer import write_psd

#: Cubism's own part names, per canonical part. These are the names artists see
#: in Live2D's sample models, which keeps the import familiar.
CUBISM_NAMES: dict[Part, str] = {
    Part.HAIR_FRONT: "Hair_Front",
    Part.HAIR_FRONT_ACCENT: "Hair_Ahoge",
    Part.HAIR_BACK: "Hair_Back",
    Part.EYEBROW_L: "Brow_L",
    Part.EYEBROW_R: "Brow_R",
    Part.EYE_L_LID: "Eye_L_Lid",
    Part.EYE_R_LID: "Eye_R_Lid",
    Part.EYE_L_PUPIL: "Eye_L_Iris",
    Part.EYE_R_PUPIL: "Eye_R_Iris",
    Part.EYE_L_WHITE: "Eye_L_White",
    Part.EYE_R_WHITE: "Eye_R_White",
    Part.MOUTH_TOP: "Mouth_Upper",
    Part.MOUTH_BOTTOM: "Mouth_Lower",
    Part.MOUTH_INSIDE: "Mouth_Inside",
    Part.NOSE: "Nose",
    Part.BEARD: "Beard",
    Part.HEAD_BASE: "Head",
    Part.BODY: "Body",
    Part.OTHER: "Other",
}

#: Which folder each part belongs in. This mirrors how Cubism sample models are
#: organised, so the part list is navigable.
CUBISM_FOLDERS: dict[Part, str] = {
    Part.HAIR_FRONT: "Hair",
    Part.HAIR_FRONT_ACCENT: "Hair",
    Part.HAIR_BACK: "Hair",
    Part.EYEBROW_L: "Brows",
    Part.EYEBROW_R: "Brows",
    Part.EYE_L_LID: "Eyes",
    Part.EYE_R_LID: "Eyes",
    Part.EYE_L_PUPIL: "Eyes",
    Part.EYE_R_PUPIL: "Eyes",
    Part.EYE_L_WHITE: "Eyes",
    Part.EYE_R_WHITE: "Eyes",
    Part.MOUTH_TOP: "Mouth",
    Part.MOUTH_BOTTOM: "Mouth",
    Part.MOUTH_INSIDE: "Mouth",
    Part.NOSE: "Face",
    Part.BEARD: "Face",
    Part.HEAD_BASE: "Face",
    Part.BODY: "Body",
    Part.OTHER: "Other",
}

#: Parameter roles each part is expected to react to, by this app's parameter IDs.
#: Written into the manifest so the rig built in Cubism matches the one here.
PART_PARAMETERS: dict[Part, tuple[str, ...]] = {
    Part.HAIR_FRONT: ("ParamAngleX", "ParamAngleY", "ParamAngleZ"),
    Part.HAIR_FRONT_ACCENT: ("ParamAngleX", "ParamAngleZ"),
    Part.HAIR_BACK: ("ParamAngleX", "ParamAngleY", "ParamAngleZ", "ParamBodyAngleX"),
    Part.EYEBROW_L: ("ParamBrowLY", "ParamAngleZ"),
    Part.EYEBROW_R: ("ParamBrowRY", "ParamAngleZ"),
    Part.EYE_L_LID: ("ParamEyeLOpen", "ParamAngleX", "ParamAngleZ"),
    Part.EYE_R_LID: ("ParamEyeROpen", "ParamAngleX", "ParamAngleZ"),
    Part.EYE_L_PUPIL: ("ParamEyeBallX", "ParamEyeBallY", "ParamEyeLOpen"),
    Part.EYE_R_PUPIL: ("ParamEyeBallX", "ParamEyeBallY", "ParamEyeROpen"),
    Part.EYE_L_WHITE: ("ParamEyeBallX", "ParamAngleX"),
    Part.EYE_R_WHITE: ("ParamEyeBallX", "ParamAngleX"),
    Part.MOUTH_TOP: ("ParamMouthOpenY", "ParamMouthForm"),
    Part.MOUTH_BOTTOM: ("ParamMouthOpenY", "ParamMouthForm"),
    Part.MOUTH_INSIDE: ("ParamMouthOpenY",),
    Part.NOSE: ("ParamAngleZ",),
    Part.BEARD: ("ParamAngleX", "ParamMouthOpenY"),
    Part.HEAD_BASE: ("ParamAngleX", "ParamAngleY", "ParamAngleZ"),
    Part.BODY: ("ParamBodyAngleX", "ParamBreath"),
    Part.OTHER: (),
}


@dataclass
class CubismExport:
    """What a call to :func:`export_for_cubism` produced."""

    psd: Path
    manifest: Path
    layer_count: int
    folder_count: int
    renamed: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        text = (
            f"{self.layer_count} layers in {self.folder_count} folders -> {self.psd.name}"
        )
        if self.renamed:
            text += f", {len(self.renamed)} renamed"
        return text


def cubism_layer_name(layer: Layer) -> str:
    """The Cubism-convention name for a layer.

    Keeps the layer's own name when it already matches the convention, so a
    carefully named file is not churned; otherwise maps the detected part.
    """
    conventional = CUBISM_NAMES.get(layer.part)
    if conventional is None:
        return layer.name
    if layer.name.strip().lower() == conventional.lower():
        return layer.name
    return conventional


def folder_for(layer: Layer) -> str:
    return CUBISM_FOLDERS.get(layer.part, "Other")


def suggest_mesh_grid(layer: Layer) -> dict[str, int]:
    """A starting subdivision for Cubism's auto-mesh, in grid cells.

    Coarse for flat shapes, finer along long parts like hair, which is the same
    heuristic the rig uses so the two agree.
    """
    rect = layer.trimmed_rect
    if rect is None:
        return {"cols": 2, "rows": 2}
    _x, _y, width, height = rect
    cell = max(16, int(0.25 * max(width, height)))
    return {
        "cols": max(2, min(16, round(width / cell))),
        "rows": max(2, min(16, round(height / cell))),
    }


def build_manifest(stack: LayerStack) -> dict:
    """The side-car JSON describing the exported template."""
    layers = []
    for layer in stack.layers:
        x0, y0, x1, y1 = layer.bbox or (0, 0, 0, 0)
        layers.append(
            {
                "name": cubism_layer_name(layer),
                "original_name": layer.name,
                "folder": folder_for(layer),
                "part": getattr(layer.part, "value", str(layer.part)),
                "z": layer.z,
                "opacity": round(float(layer.opacity), 4),
                "visible": bool(layer.visible),
                "bounds": {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0},
                "suggested_mesh": suggest_mesh_grid(layer),
                "parameters": list(PART_PARAMETERS.get(layer.part, ())),
                "depth_rank": visual_rank(layer.part),
            }
        )
    return {
        "format": "imagehandler.cubism-template",
        "version": 1,
        "canvas": {"width": stack.size[0], "height": stack.size[1]},
        "ordering": "bottom-first (as in the PSD)",
        "note": (
            "Import the PSD into Cubism (File > Import PSD). Groups become "
            "folders. This file is a guide for rebuilding the same rig that "
            "Imagehandler would build; Cubism has no importable rig format."
        ),
        "layers": layers,
    "/width": 0,
    }


def export_for_cubism(
    stack: LayerStack,
    path: str | Path,
    *,
    rename_layers: bool = True,
    use_folders: bool = True,
    write_manifest: bool = True,
) -> CubismExport:
    """Write a Cubism-ready PSD (and manifest) for ``stack``.

    ``path`` is the PSD destination; the manifest is written alongside it as
    ``<name>_cubism.json``. The input stack is not modified: renaming happens on
    copies, so a user can export twice with different options.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    renamed: list[tuple[str, str]] = []
    export_layers: list[Layer] = []
    for layer in stack.layers:
        copy = layer.copy()
        if rename_layers:
            new_name = cubism_layer_name(copy)
            if new_name != copy.name:
                renamed.append((copy.name, new_name))
            copy.name = new_name
        export_layers.append(copy)

    groups: dict[str, str] | None = None
    if use_folders:
        groups = {layer.name: folder_for(original) for layer, original in zip(export_layers, stack.layers)}

    export_stack = LayerStack(export_layers, stack.size, source=stack.source)
    write_psd(export_stack, path, groups=groups)

    warnings: list[str] = []
    if not any(layer.part is Part.HEAD_BASE for layer in stack.layers):
        warnings.append(
            "no layer was detected as Head_Base; Cubism needs one master face "
            "layer to attach meshes to"
        )
    empty = [layer.name for layer in stack.layers if layer.bbox is None]
    if empty:
        warnings.append(
            "these layers have no pixels left (trimmed behind opaque layers or "
            f"empty to begin with): {', '.join(empty)}. Cubism can mesh a tiny "
            "layer, but nothing is visible - export without --trim if they "
            "should keep their original pixels."
        )

    manifest_path = path.with_name(f"{path.stem}_cubism.json")
    if write_manifest:
        manifest_path.write_text(json.dumps(build_manifest(export_stack), indent=1), encoding="utf-8")

    return CubismExport(
        psd=path,
        manifest=manifest_path,
        layer_count=len(export_layers),
        folder_count=len({folder_for(layer) for layer in stack.layers}) if use_folders else 0,
        renamed=renamed,
        warnings=warnings,
    )


__all__ = [
    "CUBISM_NAMES",
    "CUBISM_FOLDERS",
    "PART_PARAMETERS",
    "CubismExport",
    "export_for_cubism",
    "cubism_layer_name",
    "folder_for",
    "suggest_mesh_grid",
    "build_manifest",
]
