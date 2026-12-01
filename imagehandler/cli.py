"""Command line interface.

Every tool is usable both from the GUI and headlessly, which is how they get
validated without a mouse::

    python -m imagehandler extract photo.jpg -o cutout.png     # tool 1
    python -m imagehandler gui extract                          # tool 1 window
    python -m imagehandler generate samples/character.psd      # demo PSD
    python -m imagehandler inspect samples/character.psd
    python -m imagehandler reorder samples/character.psd -o out.psd
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import naming
from .core.ordering import infer_visual_order, order_by_labels
from .core.psd_io import load_psd, save_psd


def _cmd_extract(args: argparse.Namespace) -> int:
    """Tool 1, headless: subject auto-detect plus optional magic-wand seeds."""
    import numpy as np
    from PIL import Image

    from .core.segment import apply_mask, feather, magic_wand, refine_edges, subject_mask

    if args.path.lower().endswith(".psd"):
        rgba = load_psd(args.path).composite()
    else:
        with Image.open(args.path) as img:
            rgba = np.array(img.convert("RGBA"), np.uint8)
    rgb = rgba[..., :3]
    alpha = rgba[..., 3]

    if args.wand:
        seeds = [tuple(int(v) for v in pair.split(",")) for pair in args.wand]
        mask = magic_wand(rgb, seeds, tolerance=args.tolerance, contiguous=not args.global_mode).mask
    elif alpha.min() < 250:
        mask = alpha > 0
    else:
        mask = subject_mask(rgb, tolerance=args.tolerance)
    if args.refine:
        mask = refine_edges(rgb, mask, spread=2, snap=22)
    out = apply_mask(rgb, feather(mask, radius=args.feather))
    Image.fromarray(out, "RGBA").save(args.output)
    print(f"wrote {args.output} ({int(mask.sum()):,} px selected, {mask.mean():.1%})")
    return 0


def _cmd_fetch_model(args: argparse.Namespace) -> int:
    """Download the MediaPipe face landmarker used by camera tracking."""
    import urllib.request

    from .core.tracker import DEFAULT_MODEL

    target = Path(args.path) if args.path else DEFAULT_MODEL
    url = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    )
    if target.exists() and not args.force:
        print(f"already present: {target} ({target.stat().st_size:,} bytes)")
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    try:
        urllib.request.urlretrieve(url, target)
    except Exception as exc:
        print(f"error: could not download the face model: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {target} ({target.stat().st_size:,} bytes)")
    return 0


def _cmd_cubism(args: argparse.Namespace) -> int:
    """Export a Cubism-ready PSD (named layers, part folders) plus a manifest."""
    from .core.assembly import Assembly
    from .core.cubism import export_for_cubism

    stack = load_psd(args.path)
    assembly = Assembly.from_stack(stack)
    if not args.no_order:
        assembly.reorder("labels")
    if args.trim:
        assembly.trim()
    result = export_for_cubism(
        assembly.stack,
        Path(args.output),
        rename_layers=not args.no_rename,
        use_folders=not args.no_folders,
    )
    print(result.summary())
    print(f"  PSD      {result.psd}")
    print(f"  manifest {result.manifest}")
    if result.renamed:
        for old, new in result.renamed:
            print(f"  renamed: {old!r} -> {new!r}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    """Launch the hub, or one tool window directly."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    if args.tool in (None, "hub"):
        from .gui.hub import HubWindow

        window = HubWindow()
        if args.path and args.path.lower().endswith(".psd"):
            window.open_tool("layers").open_file(args.path)
        elif args.path:
            window.open_tool("extract").open_image(args.path)
    elif args.tool == "extract":
        from .gui.tool1_extract import ExtractWindow

        window = ExtractWindow()
        if args.path:
            window.open_image(args.path)
    elif args.tool == "layers":
        from .gui.tool2_layers import LayersWindow

        window = LayersWindow()
        if args.path:
            window.open_file(args.path)
    elif args.tool == "rig":
        from .gui.tool3_rig import RigWindow

        window = RigWindow()
        if args.path:
            if args.path.lower().endswith(".vtmodel"):
                window.open_model(args.path)
            else:
                window.open_psd(args.path)
    else:
        print(f"error: tool {args.tool!r} is not built yet", file=sys.stderr)
        return 2
    window.show()
    return app.exec()


def _cmd_generate(args: argparse.Namespace) -> int:
    from .core.fixtures import write_demo_psd, write_demo_scene

    if args.flat:
        path = write_demo_scene(args.path)
        with __import__("PIL.Image").Image.open(path) as img:
            print(f"wrote {path} ({img.width}x{img.height}) for tool 1 practice")
        return 0
    path = write_demo_psd(args.path, messy=not args.clean)
    stack = load_psd(path)
    print(f"wrote {path} ({stack.size[0]}x{stack.size[1]}, {len(stack)} layers)")
    for layer in stack.top_down():
        box = layer.bbox if layer.bbox else "empty"
        print(f"  {layer.part.value:18s} {layer.name:22s} bbox={box}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    stack = load_psd(args.path)
    print(f"{args.path}: {stack.size[0]}x{stack.size[1]}, {len(stack)} layers")
    print(f"{'z':>3}  {'classified':18s} {'name':24s} {'opacity':>7} visible  bbox")
    for layer in stack:
        box = layer.bbox or ("empty",)
        print(
            f"{layer.z:>3}  {layer.part.value:18s} {layer.name:24s} "
            f"{layer.opacity:7.2f} {str(layer.visible):7s}  {box}"
        )
    unknown = [layer.name for layer in stack if layer.part is naming.Part.OTHER]
    if unknown:
        print(f"\n{len(unknown)} unclassified layer(s): {', '.join(unknown)}")
    return 0


def _cmd_reorder(args: argparse.Namespace) -> int:
    stack = load_psd(args.path)
    result = order_by_labels(stack.layers) if args.method == "labels" else infer_visual_order(stack.layers)
    for warning in result.warnings:
        print(f"warning: {warning}")
    reordered = type(stack)(list(result.order), stack.size, source=stack.source)
    print(f"{args.method} order (top to bottom):")
    for layer in reordered.top_down():
        print(f"  {layer.name}")
    if args.output:
        save_psd(reordered, Path(args.output))
        print(f"\nwrote {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="imagehandler", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a synthetic multi-layer character PSD")
    gen.add_argument("path", nargs="?", default="samples/character.psd")
    gen.add_argument("--clean", action="store_true", help="use canonical layer names")
    gen.add_argument("--flat", action="store_true", help="write a flat PNG instead (tool 1 practice)")
    gen.set_defaults(func=_cmd_generate)

    ext = sub.add_parser("extract", help="extract the character to a transparent PNG (tool 1)")
    ext.add_argument("path")
    ext.add_argument("-o", "--output", default="cutout.png")
    ext.add_argument("--tolerance", type=float, default=18.0)
    ext.add_argument("--feather", type=int, default=1, help="edge softness in pixels")
    ext.add_argument("--no-refine", dest="refine", action="store_false", help="skip edge refinement")
    ext.add_argument(
        "--wand",
        action="append",
        metavar="X,Y",
        help="seed the magic wand at a pixel (repeatable) instead of auto-detecting",
    )
    ext.add_argument("--global-mode", action="store_true", help="wand matches colours anywhere, not contiguous")
    ext.set_defaults(func=_cmd_extract)

    gui = sub.add_parser("gui", help="open the app hub or a tool window")
    gui.add_argument("tool", nargs="?", choices=["hub", "extract", "layers", "rig"], default=None)
    gui.add_argument("path", nargs="?", help="image or PSD to open")
    gui.set_defaults(func=_cmd_gui)

    fetch = sub.add_parser("fetch-model", help="download the face-tracking model (~3.6 MB)")
    fetch.add_argument("path", nargs="?", help="destination (defaults to assets/models/)")
    fetch.add_argument("--force", action="store_true", help="re-download even if present")
    fetch.set_defaults(func=_cmd_fetch_model)

    cub = sub.add_parser("cubism", help="export a Cubism-ready PSD + manifest")
    cub.add_argument("path", help="layered PSD to convert")
    cub.add_argument("-o", "--output", default="cubism_template.psd")
    cub.add_argument("--trim", action="store_true", help="trim hidden pixels first")
    cub.add_argument("--no-order", action="store_true", help="leave the existing layer order")
    cub.add_argument("--no-rename", action="store_true", help="keep original layer names")
    cub.add_argument("--no-folders", action="store_true", help="write flat layers, no groups")
    cub.set_defaults(func=_cmd_cubism)

    insp = sub.add_parser("inspect", help="list layers, classifier results and bounds")
    insp.add_argument("path")
    insp.set_defaults(func=_cmd_inspect)

    order = sub.add_parser("reorder", help="re-stack layers by labels or by occlusion")
    order.add_argument("path")
    order.add_argument("-o", "--output")
    order.add_argument(
        "--method",
        choices=["labels", "ink"],
        default="labels",
        help="labels = natural visual order; ink = infer from occlusion",
    )
    order.set_defaults(func=_cmd_reorder)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # keep the CLI friendly; the UI shows the same text
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
