"""A rigged model ready to drive: layers, meshes, rig and physics in one object.

This is the shared piece behind tool 3's window and the headless CLI: open it,
poke parameters, step time, read a frame. Keeping it out of Qt means the whole
live pipeline can be tested without a display.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .layers import LayerStack
from .mesh import Mesh, grid_mesh
from .naming import Part
from .params import DEFS, ParameterState
from .physics import ChainSettings, Physics
from .project import ModelBundle, bundle_from_stack, load_model
from .rig import Rig, auto_rig
from .software_render import LayerTexture, Renderer

#: Parts whose meshes hang from the head and therefore get a physics chain.
PHYSICS_PARTS = (Part.HAIR_FRONT, Part.HAIR_FRONT_ACCENT, Part.HAIR_BACK, Part.BEARD)


def _make_renderer(backend: str):
    """Pick a renderer, falling back to software when there is no usable GPU.

    The software renderer is the reference implementation and always works; the
    GPU one is roughly an order of magnitude faster but ignores blend modes.
    """
    if backend == "software":
        return Renderer()
    try:
        from .gpu_render import make_renderer

        return make_renderer("auto")
    except Exception:
        return Renderer()


@dataclass
class LiveModel:
    """Everything needed to render one frame of a rigged character."""

    name: str
    size: tuple[int, int]
    layers: list
    meshes: list[Mesh]
    rig: Rig
    renderer: Renderer = field(default_factory=Renderer)
    physics: Physics = field(default_factory=Physics)
    physics_enabled: bool = True
    _last_time: float = 0.0
    _last_dt: float = 1.0 / 60.0

    # -- construction -----------------------------------------------------
    @classmethod
    def from_stack(
        cls,
        stack: LayerStack,
        *,
        name: str = "character",
        density: float = 0.02,
        mirror: bool = False,
        backend: str = "auto",
    ) -> "LiveModel":
        meshes = [
            grid_mesh(layer, density=density)
            for layer in stack.layers
            if layer.visible and layer.bbox is not None
        ]
        return cls.from_parts(
            name, stack.size, list(stack.layers), meshes, mirror=mirror, backend=backend
        )

    @classmethod
    def from_bundle(cls, bundle: ModelBundle) -> "LiveModel":
        model = cls.from_parts(
            bundle.name, bundle.size, list(bundle.layers), list(bundle.meshes), mirror=bundle.mirror
        )
        if bundle.physics:
            model.physics.settings = ChainSettings.from_dict(bundle.physics)
            model.physics.bind(
                model.meshes,
                parts={m.layer_name: model.rig.part_map.get(m.layer_name) for m in model.meshes},
            )
        return model

    @classmethod
    def from_parts(cls, name, size, layers, meshes, *, mirror: bool = False, backend: str = "auto") -> "LiveModel":
        rig = auto_rig(meshes, mirror=mirror)
        renderer = _make_renderer(backend)
        renderer.set_canvas(size)
        textures = {}
        by_name = {layer.name: layer for layer in layers}
        for mesh in meshes:
            layer = by_name.get(mesh.layer_name)
            if layer is not None:
                # Crop to the mesh rect: mesh UVs are normalised to it, and a
                # full-canvas texture here renders the art inset (this was the
                # bug that stalled the GL renderer).
                textures[mesh.layer_name] = LayerTexture.from_layer(
                    mesh.layer_name, layer, mesh.rect
                )
        renderer.load(meshes, textures)

        physics = Physics()
        # Pass the rig's resolved part map: layer names are artist names like
        # "hair front 2", so binding by name alone finds no chains at all.
        physics.bind(meshes, parts={m.layer_name: rig.part_map.get(m.layer_name) for m in meshes})
        model = cls(name=name, size=size, layers=layers, meshes=meshes, rig=rig,
                    renderer=renderer, physics=physics)
        model.params.reset()
        model.pose(dt=0.0)
        return model

    # -- live state -------------------------------------------------------
    @property
    def params(self) -> ParameterState:
        return self.rig.params

    def pose(self, dt: float = 0.0) -> None:
        """Advance the rig by ``dt`` seconds (does not render).

        Order matters: the rig poses every mesh from the parameters, physics
        anchors are read from those *rig* positions, then the chain offsets are
        added. Anchoring from the already-offset mesh would feed the chain's own
        displacement back into its target, and the hair would settle at a
        permanent lean instead of returning to rest.
        """
        self.rig.update()
        if not (self.physics_enabled and self.physics.chains):
            return
        anchors = {}
        for mesh in self.meshes:
            if mesh.layer_name in self.physics.chains:
                # Top-centre of the layer's rest extent, carried by the rig.
                rest = mesh.rest_points
                rest_top = float(rest[:, 1].min())
                shift_x = float(mesh.points[:, 0].mean() - rest[:, 0].mean())
                shift_y = float(mesh.points[:, 1].mean() - rest[:, 1].mean())
                x = float((rest[:, 0].min() + rest[:, 0].max()) * 0.5) + shift_x
                anchors[mesh.layer_name] = np.array([x, rest_top + shift_y], np.float32)
        self.physics.step(dt, anchors)
        self.physics.apply(self.meshes)

    def frame(self) -> np.ndarray:
        """Render the current pose; returns canvas-sized RGBA."""
        self.renderer.draw()
        return self.renderer.read_pixels()

    def step(self, dt: float | None = None) -> np.ndarray:
        """One frame at wall-clock speed (or a fixed ``dt`` for tests)."""
        now = time.perf_counter()
        if dt is None:
            dt = min(0.1, max(0.0, now - self._last_time)) if self._last_time else 1 / 60
        self._last_time = now
        self._last_dt = max(dt, 0.0)
        self.pose(dt)
        return self.frame()

    def reset(self) -> None:
        self.params.reset()
        self.rig.reset()
        self.physics.reset()
        self.pose(dt=0.0)

    # -- tracking ---------------------------------------------------------
    def apply_observation(self, observation, mapper) -> bool:
        """Drive the parameters from one face observation.

        Returns ``False`` when no face was seen, in which case the previous pose
        is held rather than snapping to neutral -- a momentary detection dropout
        should not make the character flinch.
        """
        if observation is None or not getattr(observation, "found", False):
            return False
        targets = mapper.map(observation)
        if not targets:
            return False
        self.params.smooth_towards(targets, self._last_dt)
        return True

    def apply_audio(self, open_amount: float) -> None:
        """Lip-sync: raise the mouth, never lower an already-open one from video."""
        if open_amount > self.params.values.get("ParamMouthOpenY", 0.0):
            self.params["ParamMouthOpenY"] = open_amount

    # -- persistence ------------------------------------------------------
    def to_bundle(self) -> ModelBundle:
        settings = self.physics.settings.to_dict() if self.physics_enabled else {}
        return ModelBundle(
            name=self.name,
            size=self.size,
            layers=self.layers,
            meshes=self.meshes,
            physics=settings,
            mirror=self.rig.template.mirror,
        )

    def parameters(self):
        return DEFS
