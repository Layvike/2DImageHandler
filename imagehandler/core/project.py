"""Project persistence: the ``.vtmodel`` bundle.

A ``.vtmodel`` is a zip that contains everything needed to reopen a character on
another machine:

.. code-block:: text

    model.json         format version, name, canvas, physics settings, display
    meshes/<n>.png     one texture per layer, lossless, cropped to its bounds
    meshes/<n>.json    topology: rect, points, triangles, uvs, part, z
    parameters.json    ids and ranges (the Live2D-compatible set)
    curves.json        keyframe curves, if any
    vtube.json         VTube Studio parameter mapping

Layout notes, learned the hard way:

* **Textures are cropped per layer**, not stored as a full canvas each. A face
  and its four expression layers would otherwise be five full-canvas PNGs.
* **Mesh points are stored in document space**, so the file does not depend on
  the renderer's coordinate conventions and can be read by anything.
* Format ``version`` is checked on load and an unknown version is refused rather
  than guessed at, because silently mis-reading geometry is worse than failing.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .layers import Layer, LayerStack
from .mesh import Mesh, grid_mesh
from .naming import Part
from .params import DEFS, ParameterState

FORMAT_VERSION = 1
MANIFEST = "model.json"


def _rgba_to_png_bytes(rgba: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgba), "RGBA").save(buffer, format="PNG", optimize=False)
    return buffer.getvalue()


def _png_bytes_to_rgba(data: bytes) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        return np.array(img.convert("RGBA"), np.uint8)


def layer_texture(layer: Layer) -> np.ndarray:
    """The layer's own pixels, cropped to ``layer.trimmed_rect``."""
    rect = layer.trimmed_rect
    if rect is None:
        return np.zeros((1, 1, 4), np.uint8)
    x, y, w, h = rect
    crop = layer.img[y : y + h, x : x + w]
    return np.ascontiguousarray(crop[..., [2, 1, 0, 3]])  # BGRA -> RGBA


def vtube_mapping() -> dict[str, Any]:
    """The VTube Studio-compatible parameter mapping file."""
    return {
        "Version": 1,
        "Name": "Imagehandler rig",
        "Parameters": [
            {
                "Id": definition.id,
                "Name": definition.label,
                "Min": definition.minimum,
                "Max": definition.maximum,
                "Default": definition.default,
            }
            for definition in DEFS
        ],
    }


@dataclass
class ModelBundle:
    """A model ready to save: canvas, layers, meshes, parts and settings."""

    name: str
    size: tuple[int, int]
    layers: list[Layer]  # bottom-up, paired with ``meshes`` by name
    meshes: list[Mesh]
    physics: dict[str, Any] | None = None
    display: dict[str, Any] | None = None
    mirror: bool = False


def save_model(bundle: ModelBundle, path: str | Path) -> Path:
    """Write ``bundle`` to ``path`` as a ``.vtmodel`` zip."""
    path = Path(path)
    if path.suffix != ".vtmodel":
        path = path.with_suffix(".vtmodel")

    by_name = {layer.name: layer for layer in bundle.layers}
    manifest_meshes = []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for index, mesh in enumerate(bundle.meshes):
            layer = by_name.get(mesh.layer_name)
            if layer is None:
                raise ValueError(f"mesh {mesh.layer_name!r} has no layer")
            texture = layer_texture(layer)
            png_name = f"meshes/{index:03d}.png"
            json_name = f"meshes/{index:03d}.json"
            archive.writestr(png_name, _rgba_to_png_bytes(texture))
            payload = {
                "name": mesh.layer_name,
                "part": getattr(layer.part, "value", str(layer.part)),
                "z": layer.z,
                "rect": list(mesh.rect),
                "texture": png_name,
                "points": np.asarray(mesh.points, np.float32).round(3).tolist(),
                "rest": np.asarray(mesh.rest_points, np.float32).round(3).tolist(),
                "uvs": np.asarray(mesh.uvs, np.float32).round(5).tolist(),
                "triangles": np.asarray(mesh.triangles, np.int32).tolist(),
                "grid_shape": list(mesh.grid_shape),
            }
            if mesh.grid_uv is not None:
                payload["grid_uv"] = np.asarray(mesh.grid_uv, np.float32).round(5).tolist()
            archive.writestr(json_name, json.dumps(payload))
            manifest_meshes.append({"name": mesh.layer_name, "file": json_name})

        manifest = {
            "format": "imagehandler.vtmodel",
            "version": FORMAT_VERSION,
            "name": bundle.name,
            "canvas": list(bundle.size),
            "mirror": bundle.mirror,
            "physics": bundle.physics or {},
            "display": bundle.display or {},
            "meshes": manifest_meshes,
        }
        archive.writestr(MANIFEST, json.dumps(manifest, indent=1))
        archive.writestr("parameters.json", json.dumps({"parameters": [
            {
                "id": d.id,
                "label": d.label,
                "min": d.minimum,
                "max": d.maximum,
                "default": d.default,
                "group": d.group,
            }
            for d in DEFS
        ]}, indent=1))
        archive.writestr("curves.json", json.dumps({"curves": []}))
        archive.writestr("vtube.json", json.dumps(vtube_mapping(), indent=1))
    return path


def load_model(path: str | Path) -> ModelBundle:
    """Read a ``.vtmodel`` back into meshes and layers."""
    path = Path(path)
    with zipfile.ZipFile(path, "r") as archive:
        manifest = json.loads(archive.read(MANIFEST))
        version = manifest.get("version")
        if version != FORMAT_VERSION:
            raise ValueError(
                f"{path.name} is format version {version}, this build reads version "
                f"{FORMAT_VERSION}"
            )
        size = tuple(int(v) for v in manifest["canvas"])
        layers: list[Layer] = []
        meshes: list[Mesh] = []
        for entry in manifest["meshes"]:
            payload = json.loads(archive.read(entry["file"]))
            texture = _png_bytes_to_rgba(archive.read(payload["texture"]))
            x, y, w, h = (int(v) for v in payload["rect"])
            if texture.shape[:2] != (h, w):
                raise ValueError(
                    f"texture for {payload['name']!r} is {texture.shape[1]}x{texture.shape[0]}, "
                    f"geometry says {w}x{h}"
                )
            full = np.zeros((size[1], size[0], 4), np.uint8)
            full[y : y + h, x : x + w] = texture
            layer = Layer.from_rgba(
                payload["name"],
                full,
                part=Part.from_name(payload["name"]),
                z=int(payload.get("z", 0)),
            )
            # The saved part wins over re-classifying the name.
            layer.part = Part.parse(payload["part"])
            mesh = Mesh(
                layer_name=payload["name"],
                points=np.asarray(payload["points"], np.float32),
                triangles=np.asarray(payload["triangles"], np.int32),
                uvs=np.asarray(payload["uvs"], np.float32),
                rect=(x, y, w, h),
                rest_points=np.asarray(payload.get("rest", payload["points"]), np.float32),
                grid_uv=(
                    np.asarray(payload["grid_uv"], np.float32)
                    if "grid_uv" in payload
                    else None
                ),
                grid_shape=tuple(payload.get("grid_shape", (0, 0))),
            )
            layers.append(layer)
            meshes.append(mesh)
    layers.sort(key=lambda item: item.z)
    return ModelBundle(
        name=manifest.get("name", path.stem),
        size=size,
        layers=layers,
        meshes=meshes,
        physics=manifest.get("physics") or None,
        display=manifest.get("display") or None,
        mirror=bool(manifest.get("mirror", False)),
    )


def bundle_from_stack(
    stack: LayerStack, *, name: str = "character", density: float = 0.02
) -> ModelBundle:
    """Convenience: mesh every non-empty layer of a stack."""
    meshes = []
    for layer in stack.layers:
        if not layer.visible or layer.bbox is None:
            continue
        meshes.append(grid_mesh(layer, density=density))
    return ModelBundle(name=name, size=stack.size, layers=[m for m in stack.layers], meshes=meshes)


__all__ = [
    "ModelBundle",
    "save_model",
    "load_model",
    "bundle_from_stack",
    "vtube_mapping",
    "FORMAT_VERSION",
    "ParameterState",
]
