"""Secondary motion: hair, beard and clothing following the head.

A chin-length rope of points per layer, each a spring-damper node chasing an
anchor. Position-based (Verlet) integration is used rather than explicit forces
because it is unconditionally stable at the frame rates a tracker actually
delivers: a dropped frame never makes the hair explode.

The simulation is driven by the *layers' anchors* (their tops for hair, their
bottoms for capes), which the rig has already posed from the head parameters,
so turning the head drags the hair after it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Largest integration step. Small enough that the spring stays accurate, large
#: enough that a 60 fps frame is one step and not two.
_MAX_SUBSTEP = 1.0 / 90.0


@dataclass
class ChainSettings:
    """Tuning for one chain.

    These are *physical* values, not per-frame constants: the length constraint
    is integrated with dt, so the same numbers behave the same at 15 fps and at
    144 fps. ``stiffness`` and ``damping`` are spring constants in ``1/s``.
    """

    stiffness: float = 90.0  # spring constant (rad/s^2); higher = snappier
    damping: float = 12.0  # velocity damping (1/s); higher = calmer
    gravity: float = 240.0  # downward acceleration in document pixels/s^2
    length: float = 0.6  # chain extent as a fraction of the layer height
    segments: int = 4  # nodes per chain (more = smoother, slower)
    iterations: int = 6  # length-constraint relaxation passes per step

    def to_dict(self) -> dict:
        return {
            "stiffness": self.stiffness,
            "damping": self.damping,
            "gravity": self.gravity,
            "length": self.length,
            "segments": self.segments,
            "iterations": self.iterations,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ChainSettings":
        defaults = cls()
        return cls(
            **{
                key: data.get(key, getattr(defaults, key))
                for key in defaults.to_dict()
            }
        )


@dataclass
class PhysicsState:
    """Mutable per-layer chain state, kept across frames."""

    positions: np.ndarray  # (segments, 2)
    previous: np.ndarray  # (segments, 2)
    rest: np.ndarray  # (segments, 2) rest positions, document space
    settings: ChainSettings = field(default_factory=ChainSettings)


class Physics:
    """Spring-damper chains for a set of layers.

    Layers opt in by name; everything else is untouched. Call :meth:`step` once
    per frame *after* the rig has posed the anchors, then :meth:`apply` to write
    the chain offsets back into the meshes.
    """

    def __init__(self, settings: ChainSettings | None = None) -> None:
        self.settings = settings or ChainSettings()
        self.chains: dict[str, PhysicsState] = {}
        #: per-layer multiplier so long hair swings more than a short beard
        self.strength: dict[str, float] = {}
        self._initialised = False

    # -- setup ------------------------------------------------------------
    def bind(
        self,
        meshes,
        *,
        hair_parts: set[str] | None = None,
        parts: dict[str, object] | None = None,
    ) -> None:
        """Create a chain for every layer that should follow the head.

        ``parts`` maps a layer name to its :class:`~imagehandler.core.naming.Part`.
        It matters: the layer names in real PSDs are things like ``"hair front
        2"``, so matching on the name would silently give *no* chains at all.
        Callers pass the rig's resolved part map; without it the name is
        classified, which at least keeps tests and simple callers working.
        """
        from .naming import Part

        default_parts = {Part.HAIR_FRONT, Part.HAIR_FRONT_ACCENT, Part.HAIR_BACK, Part.BEARD}
        wanted: set[str] | None = hair_parts
        self.chains.clear()
        self.strength.clear()
        for mesh in meshes:
            name = mesh.layer_name
            part = parts.get(name) if parts else None
            if part is None:
                part = Part.from_name(name)
            if wanted is not None:
                key = getattr(part, "value", str(part))
                if key not in wanted and name not in wanted:
                    continue
            elif part not in default_parts:
                continue
            x0, y0, x1, y1 = mesh.bounds()
            width = max(x1 - x0, 1.0)
            height = max(y1 - y0, 1.0)
            count = max(2, int(self.settings.segments))
            # Chain hangs from the layer's top, one node per segment.
            ys = y0 + np.linspace(0.0, height * self.settings.length, count)
            xs = np.full(count, x0 + width * 0.5)
            rest = np.stack([xs, ys], axis=1).astype(np.float32)
            self.chains[name] = PhysicsState(
                positions=rest.copy(), previous=rest.copy(), rest=rest, settings=self.settings
            )
            self.strength[name] = 1.0 if "Hair" in getattr(part, "value", str(part)) else 0.5
        self._initialised = True

    # -- simulation -------------------------------------------------------
    def step(self, dt: float, anchors: dict[str, np.ndarray] | None = None) -> None:
        """Advance every chain by ``dt`` seconds towards its anchor.

        ``anchors`` maps a layer name to the current top-centre point; missing
        entries fall back to the chain's rest position, so an unrigged layer
        simply hangs still.

        Frames longer than ``_MAX_SUBSTEP`` are split, and the spring is
        integrated semi-implicitly with exponential damping, so the simulation
        is stable for any frame rate a tracker can produce (a webcam really
        does drop to 10 fps when the CPU is busy).
        """
        if not self._initialised:
            return
        anchors = anchors or {}
        remaining = min(max(dt, 0.0), 0.5)  # ignore absurd gaps (paused window)
        while remaining > 1e-9:
            sub_dt = min(_MAX_SUBSTEP, remaining)
            self._substep(sub_dt, anchors)
            remaining -= sub_dt

    def _substep(self, dt: float, anchors: dict[str, np.ndarray]) -> None:
        for name, chain in self.chains.items():
            settings = chain.settings
            anchor = anchors.get(name, chain.rest[0]).astype(np.float32)
            velocity = chain.positions - chain.previous

            # Semi-implicit: damping is exact for any dt, and gravity is a real
            # acceleration rather than a per-frame offset.
            velocity *= float(np.exp(-settings.damping * dt))
            positions = chain.positions + velocity
            positions[:, 1] += settings.gravity * dt * dt
            positions[0] = anchor

            # Spring towards the rigid rest shape, then enforce segment lengths.
            target = chain.rest + (anchor - chain.rest[0])
            stiffness = 1.0 - float(np.exp(-settings.stiffness * dt))
            positions[1:] += (target[1:] - positions[1:]) * stiffness
            positions[0] = anchor
            self._relax(chain.rest, positions, settings)

            chain.previous = chain.positions
            chain.positions = positions

    def _relax(self, rest: np.ndarray, positions: np.ndarray, settings: ChainSettings) -> None:
        """Position-based length constraint: keep the chain a constant length.

        Without this the chain stretches until it is a straight line and stops
        responding to motion; it is also what makes the simulation safe, because
        moves are clamped rather than left to diverge.
        """
        rest_lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
        for _ in range(max(1, settings.iterations)):
            for index in range(len(positions) - 1):
                a = positions[index]
                b = positions[index + 1]
                delta = b - a
                distance = float(np.linalg.norm(delta))
                if distance < 1e-6:
                    direction = np.array([0.0, 1.0], np.float32) * rest_lengths[index]
                    positions[index + 1] = a + direction
                    continue
                correction = (distance - rest_lengths[index]) / distance
                if index == 0:
                    # Node 0 is pinned to the anchor: move only the child.
                    positions[index + 1] = b - delta * correction
                else:
                    positions[index] = a + delta * correction * 0.5
                    positions[index + 1] = b - delta * correction * 0.5

    def offsets(self, name: str) -> np.ndarray:
        """Per-node ``(x, y)`` offset from the rest chain."""
        chain = self.chains[name]
        return chain.positions - chain.rest

    def apply(self, meshes) -> None:
        """Blend chain motion into the meshes' points (top = least motion)."""
        for mesh in meshes:
            if mesh.layer_name not in self.chains:
                continue
            offset = self.offsets(mesh.layer_name)
            if mesh.grid_uv is None:
                continue
            uv_y = np.clip(mesh.grid_uv[:, 1], 0.0, 1.0)
            # Interpolate the chain offset along the layer's height.
            nodes = np.linspace(0.0, 1.0, len(offset))
            dx = np.interp(uv_y, nodes, offset[:, 0])
            dy = np.interp(uv_y, nodes, offset[:, 1])
            mesh.points[:, 0] += dx.astype(np.float32)
            mesh.points[:, 1] += dy.astype(np.float32)

    def reset(self) -> None:
        for chain in self.chains.values():
            chain.positions = chain.rest.copy()
            chain.previous = chain.rest.copy()
