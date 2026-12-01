"""Full end-to-end walk through all three tools, as a user would.

Not a unit test file: this drives the real windows and core on generated input
and prints what worked, so gaps are visible rather than assumed absent.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

RESULTS: list[tuple[str, str, str]] = []


def check(name: str, fn) -> None:
    try:
        detail = fn() or ""
        RESULTS.append(("PASS", name, str(detail)))
    except Exception as exc:
        RESULTS.append(("FAIL", name, f"{type(exc).__name__}: {exc}"))
        traceback.print_exc()


def main() -> int:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])

    from imagehandler.core.assembly import Assembly
    from imagehandler.core.cubism import export_for_cubism
    from imagehandler.core.fixtures import build_character_layers, write_demo_psd, write_demo_scene
    from imagehandler.core.live import LiveModel
    from imagehandler.core.naming import Part
    from imagehandler.core.project import load_model, save_model
    from imagehandler.core.psd_io import load_psd, save_psd
    from imagehandler.core.segment import magic_wand, subject_mask

    tmp = Path(tempfile.mkdtemp(prefix="ih_audit_"))
    psd = write_demo_psd(tmp / "character.psd")
    scene = write_demo_scene(tmp / "scene.png")

    # ---- tool 1 -------------------------------------------------------
    def extract_core():
        import numpy as np
        from PIL import Image

        rgb = np.array(Image.open(scene).convert("RGB"))
        truth = build_character_layers()[0].composite()[..., 3] > 0
        art_h, art_w = truth.shape
        H, W = rgb.shape[:2]
        ox, oy = (W - art_w) // 2, max(8, H - art_h - 24)
        placed = np.zeros((H, W), bool)
        placed[oy : oy + art_h, ox : ox + art_w] = truth
        mask = subject_mask(rgb, tolerance=18)
        kept = (mask & placed).sum() / placed.sum()
        leak = (mask & ~placed).sum()
        want = magic_wand(rgb, (3, 3), tolerance=18).mask & ~placed
        return f"subject kept {kept:.1%}, bg leak {leak} px, wand click found {want.mean():.1%} of bg"

    check("T1 core: subject auto-detect", extract_core)

    def extract_wand():
        import numpy as np
        from PIL import Image

        rgb = np.array(Image.open(scene).convert("RGB"))
        result = magic_wand(rgb, (5, 5), tolerance=20)
        return f"{result.area:,} px ({result.fraction:.0%}), warnings={result.warnings}"

    check("T1 core: magic wand", extract_wand)

    def extract_gui():
        from imagehandler.gui.tool1_extract import ExtractWindow

        window = ExtractWindow()
        window.open_image(str(scene))
        window.canvas.select_subject()
        out = tmp / "cutout.png"
        window.save_png(str(out))
        import numpy as np
        from PIL import Image

        cut = np.array(Image.open(out))
        return f"cut-out {cut.shape} alpha coverage {(cut[...,3]>0).mean():.1%}"

    check("T1 window: open, select, save PNG", extract_gui)

    # ---- tool 2 -------------------------------------------------------
    def layers_core():
        stack = load_psd(psd)
        assembly = Assembly.from_stack(stack)
        result = assembly.reorder("labels")
        problems = assembly.check()
        return (
            f"{len(stack)} layers, top={assembly.top_down()[0].part.value}, "
            f"warnings={len(result.warnings)}, problems={problems}"
        )

    check("T2 core: open PSD + natural order", layers_core)

    def layers_trim():
        stack = load_psd(psd)
        assembly = Assembly.from_stack(stack)
        assembly.reorder("labels")
        before = assembly.composite()
        reports = assembly.trim()
        after = assembly.composite()
        import numpy as np

        diff = np.abs(after.astype(int) - before.astype(int)).mean()
        return f"trimmed {sum(r.removed for r in reports):,} px, image diff {diff:.3f}"

    check("T2 core: trim hidden pixels", layers_trim)

    def layers_export():
        stack = load_psd(psd)
        assembly = Assembly.from_stack(stack)
        assembly.reorder("labels")
        out = save_psd(assembly.stack, tmp / "ordered.psd")
        reloaded = load_psd(out)
        return f"{len(reloaded)} layers round-trip"

    check("T2: export PSD", layers_export)

    def layers_cubism():
        stack = load_psd(psd)
        result = export_for_cubism(stack, tmp / "cubism.psd")
        return f"{result.summary()}, manifest={result.manifest.exists()}"

    check("T2: export for Cubism", layers_cubism)

    def layers_gui():
        from imagehandler.gui.tool2_layers import LayersWindow

        window = LayersWindow()
        window.open_file(str(psd))
        window.apply_order("labels")
        window.export_cubism(str(tmp / "gui_cubism.psd"))
        return window.statusBar().currentMessage()

    check("T2 window: open, order, Cubism export", layers_gui)

    # ---- tool 3 -------------------------------------------------------
    def rig_open():
        model = LiveModel.from_stack(load_psd(psd), density=0.05)
        frame = model.step(dt=0.0)
        return f"{len(model.meshes)} meshes, frame {frame.shape}, coverage {(frame[...,3]>0).mean():.0%}"

    check("T3 core: open + render", rig_open)

    def rig_params():
        import numpy as np

        model = LiveModel.from_stack(load_psd(psd), density=0.05)
        base = model.step(dt=0.0)
        model.params.set(ParamAngleX=30, ParamEyeLOpen=0.0, ParamMouthOpenY=1.0)
        moved = model.step(dt=0.0)
        return f"frame changed by {np.abs(moved.astype(int)-base.astype(int)).mean():.2f}"

    check("T3 core: parameters deform the model", rig_params)

    def rig_physics():
        import numpy as np

        model = LiveModel.from_stack(load_psd(psd), density=0.05)
        model.params.set(ParamAngleX=30)
        for _ in range(30):
            model.step(dt=1 / 60)
        swung = max(float(np.abs(model.physics.offsets(n)).max()) for n in model.physics.chains)
        model.params.set(ParamAngleX=0)
        for _ in range(120):
            model.step(dt=1 / 60)
        rest = max(float(np.abs(model.physics.offsets(n)).max()) for n in model.physics.chains)
        return f"swing {swung:.1f}px, settles to {rest:.2f}px"

    check("T3 core: hair physics", rig_physics)

    def rig_vtmodel():
        model = LiveModel.from_stack(load_psd(psd), density=0.05)
        path = save_model(model.to_bundle(), tmp / "m.vtmodel")
        reloaded = LiveModel.from_bundle(load_model(path))
        return f"{len(reloaded.meshes)} meshes reopened, {path.stat().st_size:,} bytes"

    check("T3: .vtmodel save + reopen", rig_vtmodel)

    def rig_gui():
        from imagehandler.gui.tool3_rig import RigWindow

        window = RigWindow()
        window.open_psd(str(psd))
        window._sliders["ParamAngleX"].setValue(1000)
        return f"{len(window._sliders)} sliders, angle={window.model.params['ParamAngleX']:.0f}"

    check("T3 window: open + slider", rig_gui)

    def rig_output():
        from imagehandler.core.output import OutputSettings, composite_for_output

        model = LiveModel.from_stack(load_psd(psd), density=0.05)
        frame = model.step(dt=0.0)
        chroma = composite_for_output(frame, OutputSettings(background="chroma"))
        return f"chroma opaque={chroma[...,3].min()==255}, corner={tuple(chroma[0,0,:3])}"

    check("T3: OBS chroma output", rig_output)

    def rig_shortcut_and_drop():
        from imagehandler.gui.hub import tool_for_path

        return f"psd->{tool_for_path(psd)}, png->{tool_for_path(scene)}, model->{tool_for_path('x.vtmodel')}"

    check("launcher: drop routing", rig_shortcut_and_drop)

    # ---- messy, real-world shaped input --------------------------------
    def realworld_shapes():
        """Groups, trailing spaces, a hidden layer, a half-opacity layer."""
        import numpy as np

        from imagehandler.core.layers import Layer, LayerStack
        from imagehandler.core.psd_writer import write_psd

        def mk(name, part, rect, alpha=255, rgb=(180, 120, 90)):
            x, y, w, h = rect
            a = np.zeros((128, 128, 4), np.uint8)
            a[y : y + h, x : x + w] = (*rgb, alpha)
            return Layer.from_rgba(name, a, part=part)

        layers = [
            mk("Hair back (copy)", Part.HAIR_BACK, (10, 10, 40, 40)),
            mk("ROBE ", Part.BODY, (20, 70, 90, 50)),
            mk("Hair front", Part.HAIR_FRONT, (25, 15, 50, 30)),
            mk("Head", Part.HEAD_BASE, (30, 30, 60, 60), rgb=(232, 190, 160)),
            mk("hidden thing", Part.OTHER, (5, 5, 10, 10)),
        ]
        layers[-1].visible = False
        half = mk("cape", Part.OTHER, (10, 80, 30, 40))
        half.opacity = 0.5
        layers.append(half)
        path = tmp / "messy.psd"
        write_psd(
            LayerStack(layers, (128, 128)), path, groups={"Head": "Head"}
        )
        model = LiveModel.from_stack(load_psd(path), density=0.08)
        return (
            f"{len(model.meshes)} meshes, chains={len(model.physics.chains)}, "
            f"opacity kept={round(load_psd(path).find('cape').opacity, 2)}"
        )

    check("real-world PSD shapes (groups, hidden, opacity)", realworld_shapes)

    def perf():
        import time

        t = time.perf_counter()
        model = LiveModel.from_stack(load_psd(psd))
        rig_ms = (time.perf_counter() - t) * 1000
        model.step(dt=0.0)
        start = time.perf_counter()
        frames = 5
        for _ in range(frames):
            model.step(dt=1 / 60)
        frame_ms = (time.perf_counter() - start) / frames * 1000
        return f"rig {rig_ms:.0f} ms, {frame_ms:.0f} ms/frame ({1000 / frame_ms:.1f} fps)"

    check("performance at default density", perf)

    def heavy_document():
        """120 layers, blend modes, hidden layers, duplicate names."""
        from imagehandler.core.awkward import build_awkward_layers
        from imagehandler.core.psd_writer import write_psd

        path = tmp / "awkward.psd"
        write_psd(build_awkward_layers(), path)
        heaved = load_psd(path)
        blends = sorted({layer.blend for layer in heaved})
        masks = sum(1 for layer in heaved if layer.mask is not None)
        clipped = sum(1 for layer in heaved if layer.clipping)
        assembly = Assembly.from_stack(heaved)
        assembly.reorder("labels")
        heads = [layer for layer in heaved if layer.part is Part.HEAD_BASE]
        bodies = [layer for layer in heaved if layer.part is Part.BODY]
        exported = export_for_cubism(heaved, tmp / "awkward_cubism.psd")
        model = LiveModel.from_stack(heaved, density=0.08)
        return (
            f"{len(heaved)} layers, blends={blends}, masks={masks}, clipped={clipped}, "
            f"masters={len(heads)} head/{len(bodies)} body, "
            f"cubism {exported.folder_count} folders, rig {len(model.meshes)} meshes"
        )

    check("heavy real-world document (120 layers)", heavy_document)

    # ---- report -------------------------------------------------------
    width = max(len(name) for _, name, _ in RESULTS)
    print("\n=== END TO END AUDIT ===")
    for status, name, detail in RESULTS:
        print(f"[{status}] {name:<{width}}  {detail}")
    failures = sum(1 for status, _, _ in RESULTS if status == "FAIL")
    print(f"\n{len(RESULTS) - failures}/{len(RESULTS)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
