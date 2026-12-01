# 2D Animated Imagehandler

Three tools, one Qt-free core:

1. **Character extraction** — magic-wand segmentation and matte cleanup.
2. **Layer split + natural ordering** — label every part and re-stack it in the
   visual order anime characters need, then export a layered `.psd` (including a
   Cubism-ready template).
3. **VTuber studio** — PSD → meshes → rig → live face tracking → OBS.

## Start it

**Double-click `Imagehandler.bat`** in this folder. It uses the project's own
`.venv`, so nothing needs installing globally, and it shows a readable message if
the environment is missing.

For a proper desktop icon instead:

```sh
.venv\Scripts\python.exe -m imagehandler.make_shortcut        # desktop
.venv\Scripts\python.exe -m imagehandler.make_shortcut start  # Start menu
```

Both write a normal `.lnk` with the app icon, launching `pythonw -m
imagehandler.app` (no console window).

From a terminal, for development:

```sh
.venv\Scripts\python.exe -m imagehandler gui                      # hub
.venv\Scripts\python.exe -m imagehandler gui rig samples\character.psd
```

## Status

| Phase | Contents | State |
|---|---|---|
| 1 | Project skeleton, layer model, name classifier, natural visual order, PSD read/write (true per-layer offsets), CLI | done |
| 2 | Tool 1: character extraction (wand, subject auto-detect, mask brush) + GUI | done |
| 3 | Tool 2: layer order/label/trim, PSD export, tool 1 → tool 2 hand-off | done |
| 4 | Tool 3a: meshes, auto-rig, physics, software renderer, `.vtmodel`, rig window | done |
| 5 | Tool 3b: webcam tracking, calibration, mic lip-sync, OBS/chroma output | done |

## Setup

```sh
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
# face-tracking model (~3.6 MB), needed only for camera tracking
.venv/Scripts/python.exe -m imagehandler fetch-model
```

Optional extras (see `requirements-cam.txt` / `requirements-audio.txt`).
The virtual-camera output needs the **OBS virtual-camera driver** installed;
without it the app uses OBS Window/Game Capture on the transparent or
chroma-keyed canvas instead.

## Try it

```sh
# a flat scene for tool 1 to cut out
.venv/Scripts/python.exe -m imagehandler generate samples/scene.png --flat
# cut the character out (same code the wand UI uses)
.venv/Scripts/python.exe -m imagehandler extract samples/scene.png -o samples/cutout.png
# open the app hub and pick a tool
.venv/Scripts/python.exe -m imagehandler gui
# open tool 2 directly on a PSD
.venv/Scripts/python.exe -m imagehandler gui layers samples/character.psd
# open the rig and drive the character from the sliders
.venv/Scripts/python.exe -m imagehandler gui rig samples/character.psd
```

# a synthetic 17-layer character PSD with messy artist layer names
.venv/Scripts/python.exe -m imagehandler generate samples/character.psd
.venv/Scripts/python.exe -m imagehandler inspect samples/character.psd
.venv/Scripts/python.exe -m imagehandler reorder samples/character.psd -o samples/ordered.psd
```

### Tool 1 (Extract character)

Open an image or PSD, then:

- **Wand** — click-drag over the background. Each seeded point is unioned into
  the selection, so one gesture can pick up several regions. *Tolerance* is a
  perceptual (Lab) distance; *Contiguous* limits to one connected region;
  *Refine edges* snaps the selection across anti-aliased rims.
- **Select subject** — no clicks: uses the file's alpha if it has one, else
  floods the border away (gradient-aware) and keeps the rest.
- **Brush / Eraser** — fix up hair and fingers by hand.
- **Mask view** — magenta wash so you can see exactly what is selected.
- **Save PNG** — transparent cut-out with feathered edges.

The wand ran at 137 s on a 2 MP image in the first cut; it is now ~0.2 s, and
`tests/test_segment.py` fails if a wand click takes longer than 2 s.

**Limitation worth knowing:** a character that touches the frame edge is
indistinguishable from the background along that edge (its pixels *are*
border pixels). Subject auto-detect therefore trims such parts, and the demo
scene deliberately insets the character. Use the wand on those regions.

### Tool 2 (Layers)

Open a layered PSD, or press **Send to Layers** in tool 1 to drop the cut-out in
as a layer. Then:

- **Apply natural order** re-stacks the layers into the visual order a rig
  needs (`Hair_Front → brows → lids → pupils → whites → mouth → beard →
  Head_Base → nose → mouth-inside → body → Hair_Back`).
- **Order by occlusion** infers the stack from the pixels instead, for art with
  unhelpful layer names.
- **Part drop-down** per row relabels a layer; **drag rows** to re-order by hand.
- **Split selected** turns one layer into one layer per connected blob (two eyes
  on one layer → two layers), each ready to label.
- **Trim hidden pixels** removes what each layer hides. This is not just
  housekeeping: double-painted pixels smudge when a part slides at rig time.
  Trimming never changes the composite (a test asserts it).
- **Export PSD** writes the ordered, trimmed stack with the artist's real layer
  bounds — for Photoshop, Clip Studio, Live2D Cubism or tool 3.
- **Export for Cubism** writes a Cubism-ready template (see below).

The layer list also states the problems that would break the rig (no
`Head_Base`, two layers claiming the same part, order not applied yet).

#### Export for Cubism

Live2D Cubism has **no public writer** for a rigged `.moc3` or `.cmox`, so no tool
can hand it a finished model — anyone claiming otherwise is reverse-engineering
a proprietary binary. What this export does instead is remove the tedious,
error-prone part of the hand-off:

- **Cubism layer names** — `FACE` → `Head`, `L Iris` → `Eye_L_Iris`,
  `Right sclera` → `Eye_R_White`, and so on (`core/cubism.py: CUBISM_NAMES`).
  Names that already match are left alone.
- **Part folders** — `Eyes/`, `Mouth/`, `Hair/`, `Face/`, `Brows/`, `Body/`,
  written as real PSD groups so Cubism's *Import PSD* shows a navigable part
  list. Folders are kept contiguous (a folder per layer is useless).
- **True layer bounds** — each layer keeps its position, so the art lines up on
  import and meshing is not fighting padding.
- **`<name>_cubism.json`** — every layer's part, folder, bounds, suggested mesh
  grid, depth rank and the parameters it should react to, so a rig built in
  Cubism matches the one this app would build.

From the CLI:

```sh
.venv/Scripts/python.exe -m imagehandler cubism art.psd -o template.psd
# 17 layers in 6 folders -> template.psd, 16 renamed
```

**Do not trim before exporting to Cubism.** Trimming removes pixels hidden
behind opaque layers, which is right for this app's rig but leaves layers like
brows and the inner mouth empty — Cubism needs those layers to mesh. The exporter
warns when it finds an emptied layer.

### Tool 3 (Rig)

Open a PSD or a `.vtmodel`. Every visible layer becomes an art mesh, the
**1-click humanoid template** binds it to the parameter set, and 13 sliders drive
it live on a 60 Hz timer:

- Head yaw/pitch/roll with **parallax depth** (front hair slides most, back hair
  the opposite way), so turning the head has volume instead of looking like a
  flat slide.
- Eyes: gaze moves the iris but is **clamped inside the white**, and the lid
  squashes the iris as it closes rather than deleting it.
- Mouth: jaw separation where `Mouth_Inside` stretches to fill the opening, so
  it never shows the layer behind the face.
- Brows raise per side; body sways with the shoulders moving more than the feet;
  breathing scales gently.
- **Physics** on hair and beard: spring-damper chains that swing when the head
  turns and settle back to rest — stable even at 10 fps.
- **Save `.vtmodel`** writes the textures, mesh topology, physics settings and a
  VTube Studio-compatible `vtube.json` into one portable zip.

Parameter ranges are the Live2D-compatible ones (`ParamAngleX` -30..30 …
`ParamBreath` 0..1).

### Live tracking (camera + microphone)

In the rig window:

- **Start camera** — MediaPipe Face Landmarker (478 landmarks + 52 blendshapes
  from the bundled `.task` model) at 30 Hz, mapped onto every parameter.
- **Calibrate neutral pose** — records *your* resting face as zero. Without it a
  natural head tilt or brow position registers as a permanent offset on the
  avatar; with it, "looking at the screen" means "looking at the viewer".
- **Mic lip-sync** — microphone level with auto-gain, added on top of camera
  mouth tracking. Optional; if there is no microphone the button says so.
- If the face is lost for a frame, the last pose is **held** rather than snapping
  to neutral, so a detection dropout does not make the character flinch.

Smoothing happens once, inside `ParameterState`, with per-parameter time
constants — the tracker never smooths, so the two cannot double-filter.

### OBS Studio

Output mode is chosen in the rig window:

| Mode | Use in OBS |
|---|---|
| Transparent window | **Window Capture**, alpha on. Nothing to install. |
| Chroma key green | Window Capture + Chroma Key filter (colour `#00FF00`). |
| Solid background | Window Capture, no keying. |

The canvas is always `Renderer` → RGBA; `output.composite_for_output` flattens it
only when a mode needs it, so transparent stays pixel-exact.

## Tests

```sh
.venv/Scripts/python.exe -m pytest
```

## Layout

```
imagehandler/
  core/            Qt-free, headless, unit-tested
    layers.py      canvas-sized BGRA layer + LayerStack, source_rect (true offsets)
    naming.py      canonical Part enum, scored name classifier
    ordering.py    natural visual order + occlusion ("ink order") inference
    psd_io.py      psd-tools reader (offsets, masks, groups), canvas padding
    psd_writer.py  small spec-correct RGB 8-bit PSD writer
    segment.py     Lab colour distance, wand, subject mask, edge refine, feather
    assembly.py    tool 2 document: reorder, relabel, trim hidden pixels, checks
    cubism.py      Cubism-ready export: names, part folders, manifest
    mesh.py        grid + Delaunay art meshes
    params.py      the 13 parameters, clamping, frame-rate-independent smoothing
    rig.py         auto-rig: parallax, eyes, mouth, brows, body, breath
    physics.py     spring-damper chains with length constraints
    software_render.py  deterministic numpy rasteriser (see notes below)
    live.py        LiveModel: rig + physics + renderer, one frame per step
    tracker.py     MediaPipe face tracking, calibration, mapping
    audio.py       microphone lip-sync with auto-gain
    output.py      chroma / transparent / virtual-camera compositing
    project.py     .vtmodel save/load
    fixtures.py    synthetic character PSD and flat scenes
  gui/             PySide6; importing it is the only place Qt is required
    hub.py         launcher for the three tools
    tool1_extract.py  band canvas, wand/brush/eraser, mask view, PNG + hand-off
    tool2_layers.py   layer list (drag, part drop-down), order, trim, PSD export
    tool3_rig.py      live rig canvas, parameter sliders, tracking, .vtmodel I/O
    qt_image.py       numpy <-> QImage/QPixmap
  app.py           GUI entry point used by the shortcut (no console)
  make_shortcut.py creates the desktop / Start-menu shortcut
  make_icon.py     generates assets/icon.ico from the app's palette
  cli.py           generate / extract / fetch-model / gui / cubism / inspect / reorder
```

`assets/models/face_landmarker.task` is downloaded by `fetch-model`, not
committed.

## Notes and known limits

- PSD scope: RGB 8-bit. Blend modes, clipping masks and layer masks are read,
  written and rendered; groups are flattened on import and rebuilt per part
  folder on Cubism export. Adjustment layers, smart objects and layer effects
  are not written back out.
- Layers are stored canvas-sized (a layer's alpha doubles as a split mask, and
  compositing is plain numpy), while `Layer.source_rect` remembers where the
  layer sat in the source document. Writing a PSD restores that exact rectangle
  per layer, so a read → reorder → write cycle preserves the artist's layer
  bounds instead of flattening everything to the canvas. This is verified
  against `psd-tools` as an independent reader.
- Colour stored under fully transparent pixels is dropped on read (the writer
  trims to opaque bounds, so it could not survive a round trip anyway).
- Occlusion inference ("ink order") assumes the art was painted back-to-front.
  When two layers hide nothing of each other it keeps their existing order and
  says so instead of inventing a stack.
- **The renderer is software (numpy), not OpenGL.** The GL path was abandoned
  after a bug in which geometry and texture sampling disagreed in a way that
  could not be resolved quickly; the software rasteriser is deterministic and
  every pixel is explainable. Measured cost is ~100–140 ms per frame for the
  17-layer demo at a very fine mesh density — fine for a preview, short of
  60 fps. `software_render.Renderer` deliberately keeps the shape a GPU
  backend would need (`load` / `draw` / `read_pixels`), so one can be dropped
  in without touching the rig, the UI or the tests.
- **Mesh UVs are normalised to each layer's cropped rect.** A full-canvas
  texture handed to such a mesh renders the art inset — that was the actual bug
  behind the renderer investigation. Always build textures with
  `LayerTexture.from_layer` (or `project.layer_texture`), never from
  `layer.rgba()`.
- Test art is deliberately flat, so some parameters (an eyelid over an
  identical white eye) change geometry but not the rendered pixels. The
  parameter coverage test therefore measures mesh movement, not pixels.
- Camera and microphone are **optional**: tracking needs the `.task` model, and
  lip-sync needs `sounddevice`. Both report a readable reason when unavailable
  instead of failing. Neither is exercised in tests (no hardware), but the whole
  mapping/calibration path is tested against synthetic observations, and the
  tracker was verified end to end against the real model on a drawn face.
- No virtual-camera driver is installed on the development machine, so the
  `pyvirtualcam` path is exercised only for its failure message.

## License

MIT — see [LICENSE](LICENSE).
