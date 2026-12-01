# Status: what works, what doesn't

Run `python audit.py` to re-check the end-to-end paths yourself. This file is the
honest summary; where something is limited it says so rather than implying it is
finished.

## Working

| Area | Evidence |
|---|---|
| Tool 1: subject auto-detect | keeps 99.9% of the character, 562 stray px |
| Tool 1: magic wand | ~200 ms per click on a 2 MP image |
| Tool 1: wand / brush / eraser / mask view | driven headlessly in tests |
| Tool 2: open PSD, label, natural order | 17 messy-named layers, 0 problems reported |
| Tool 2: trim hidden pixels | 41k px removed, composite diff 0.000 |
| Tool 2: export PSD | round-trips pixel-exact with true offsets |
| Tool 2: export for Cubism | 6 contiguous folders, 16 renamed, manifest written |
| Tool 3: open PSD, mesh, render | 17 meshes, 60% coverage |
| Tool 3: all 13 parameters | each verified to move geometry |
| Tool 3: hair/beard physics | swings 9.5 px, settles to 0.00 px |
| Tool 3: `.vtmodel` save/reopen | 54 KB bundle, 17 meshes |
| Tool 3: face tracking | verified against the real model on a drawn face |
| Tool 3: mic lip-sync | auto-gain, tested with synthetic audio |
| OBS: chroma / transparent | chroma output fully opaque, `#00FF00` |
| Launcher | `.bat` + desktop shortcut + drag-a-file drop |
| Heavy document | 120 layers, blend modes, hidden + duplicate layers, **layer masks and clipping masks**, all survive export and rigging |

## Limited or untested

| Thing | Reality |
|---|---|
| **Frame rate** | **~4 ms/frame (≈260 fps)** with the GPU renderer; the software fallback is ~118 ms. Both correct; the GPU one is what you feel. |
| **Blend modes** | Written, read back, and **rendered** by the software renderer (W3C formulas). The GPU renderer ignores them for speed, so tool 2's preview is the place to see blend modes; Photoshop and Cubism honour them regardless. |
| **Layer masks & clipping** | Written, read and honoured by the compositor and the renderer. |
| **Adjustment layers, smart objects, layer effects** | Read by psd-tools as their own kinds; this app sees them as ordinary layers (an adjustment layer contributes no pixels), and none are written back out. |
| **Never run on real artist art** | Every test uses generated art, now including a 120-layer "awkward" file with blend modes, hidden layers, duplicate names, a clipped layer and a masked layer (`core/awkward.py`). Even so, **real PSDs are unverified**. Expect surprises. |
| **Live2D export** | PSD + manifest only. No `.moc3`, no `.cmox`. Live2D has no public writer for either; the rig is built in Cubism by hand. |
| **Webcam** | Not tested on real hardware (none available). Mapping and calibration are tested with synthetic observations. |
| **Microphone** | `sounddevice` never opened a real device here. Lip-sync maths is tested; capture is not. |
| **Virtual camera** | `pyvirtualcam` failure path tested; the success path needs the OBS virtual-camera driver, which is not installed. |
| **Tool 1's subject detection on border-touching art** | Art that runs off the frame edge is treated as background along that edge. Use the wand there. |
| **Trim before Cubism export** | `--trim` can empty layers (brows, inner mouth). The exporter warns; do not trim for Cubism. |
| **Untested combinations**: very large PSDs (100+ layers), non-RGB PSDs, 16-bit PSDs, rotated/flipped layers, a second monitor, high-DPI scaling | All refused or unhandled as described in the README. |

## Bugs found by audits (and fixed)

1. **Physics never bound to real PSDs.** `Physics.bind` matched on layer *name*
   (`"hair front 2"`) while the parts are values (`"Hair_Front"`), so **hair
   never moved** on any PSD with artist names. Every earlier test used canonical
   names, which is why it passed. Now the rig's resolved part map is passed in,
   with a regression test.
2. **Blend modes were silently flattened.** The PSD writer hardcoded `norm`, so
   every export lost Multiply/Screen/Overlay — wrong in Photoshop and Cubism even
   though this app composites normally either way. All 24 PSD blend signatures
   now round-trip.
3. **Layer masks and clipping masks were dropped entirely.** Now written (mask
   data block + `-2` channel, clipping flag), read back, and honoured by both the
   compositor and the renderer.
4. **Masks were applied twice.** The reader folded a mask into alpha *and* the
   writer emitted the mask again, so each save-and-reopen darkened a masked edge
   further (measured: 40 → 6). Alpha and mask are now kept separate; three
   round trips leave alpha at 255.
5. **Blend modes were not rendered.** The compositor treated every layer as
   normal, so a Multiply shadow looked wrong in the preview even though the file
   was correct. All 24 modes now follow the W3C formulas.
6. **GPU alpha was half.** The GL shader wrote straight alpha with `SRC_ALPHA`
   blending and produced 63 instead of 127 on this driver; it now writes
   premultiplied alpha and blends with `ONE / ONE_MINUS_SRC_ALPHA`.
5. **Shadow and highlight layers claimed the master mesh.** `Body_Shadow` was
   classified as `Body`, `Head_Shading` as `Head_Base`, `Body_Fade` as `Body`. In
   the rig that made a shadow the anchor every other layer follows, and in tool 2
   it raised false "duplicate part" errors. Decoration words are now `Other`;
   genuine duplicates (two `Hair_Front` layers) are still reported.
7. **`write_demo_scene` crashed** on a canvas smaller than the art.
8. **Folders fragmented** in the Cubism export (one folder per layer). Now
   contiguous.
9. **A dropped file could not be opened** 0 the launcher took no argument, so
   drag-and-drop onto the shortcut did nothing.

## Measuring things yourself

```sh
.venv\Scripts\python.exe audit.py          # 18 end-to-end checks
.venv\Scripts\python.exe -m pytest         # 307 unit tests
```
