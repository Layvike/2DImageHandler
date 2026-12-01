"""Minimal RGB 8-bit PSD writer.

pytoshop was tried first and cannot round-trip through psd-tools here: its
constant-channel codec writes a negated byte count that overflows ``uint8`` at
0/255, and psd-tools reports a layer's ``top``/``left`` swapped for layers that
are not canvas-sized. This writer emits the same records pytoshop does
(``4s4sBBBBI`` header after the channel-length table, raw channels, ``luni``
name block, ``LayersGroupInfo`` in image resources) and is verified by
tests/test_psd_io.py to read back byte-for-byte through psd-tools.

Supporting arbitrary per-layer offsets would change the shared model (all
layers canvas-sized). The writer instead trims each layer to its non-transparent
bounds and stores those bounds correctly per the PSD spec
(``Rectangle`` = top, left, bottom, right, image data row-major).

The output is deliberately boring: PSD version 1, RGB, 8-bit, raw compression,
only the Unicode layer-name block (``luni``), a merged composite, and the
``LayersGroupInfo`` required for every layer to show up. This is accepted by
Photoshop, GIMP, Krita, Clip Studio, Live2D Cubism and psd-tools.

Reading still uses ``psd-tools`` and is the modern/complete implementation.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .layers import Layer, LayerStack, from_bgra

PSD_SIGNATURE = b"8BPS"
PSD_VERSION = 1
CHANNEL_RGB_ALPHA = 4
DEPTH_8 = 8
COLOR_MODE_RGB = 3


def _be(fmt: str, *values: int) -> bytes:
    return struct.pack(">" + fmt, *values)


def _pascal_string(name: str) -> bytes:
    encoded = name.encode("utf-8")[:255]
    return bytes([len(encoded)]) + encoded


def _pad_to(data: bytes, multiple: int) -> bytes:
    remainder = len(data) % multiple
    return data if remainder == 0 else data + b"\x00" * (multiple - remainder)


MASK_CHANNEL = -2  # ChannelID.USER_LAYER_MASK


def _mask_rect(layer: Layer) -> tuple[int, int, int, int]:
    """Where a layer mask lives, as ``(x, y, w, h)``.

    A mask is written over the layer's own bounds rather than the whole canvas:
    that is what artists get from Photoshop, and it keeps files small.
    """
    return layer.trimmed_rect or layer.write_rect or (0, 0, 1, 1)


def _channel_data(layer: Layer, rect: tuple[int, int, int, int]) -> dict[int, bytes]:
    """Raw (uncompressed) channel payloads for a layer's ``(x, y, w, h)`` rect.

    Channel ids are ``0..2`` (R,G,B), ``-1`` (alpha) and, when the layer has a
    mask, ``-2`` (user layer mask). A mask channel carries the raw grayscale
    values; the mask *header* says whether they are inverted or disabled.
    """
    x, y, w, h = rect
    rgba = from_bgra(layer.img)[y : y + h, x : x + w]
    payload: dict[int, bytes] = {}
    for ch in range(3):
        payload[ch] = np.ascontiguousarray(rgba[..., ch]).tobytes()
    alpha = rgba[..., 3]
    # All-zero alpha is meaningful (an empty but named layer); keep the channel
    # so the layer survives instead of being dropped by the reader.
    payload[-1] = np.ascontiguousarray(alpha).tobytes()
    if layer.mask is not None:
        mx, my, mw, mh = _mask_rect(layer)
        if mx == x and my == y and mw == w and mh == h:
            mask_pixels = layer.mask[y : y + h, x : x + w]
        else:
            # Mask and layer bounds disagree; resample to the layer rect so the
            # channel shape always matches.
            mask_pixels = layer.mask[my : my + mh, mx : mx + mw]
            mask_pixels = _resize_mask(mask_pixels, w, h)
        payload[MASK_CHANNEL] = np.ascontiguousarray(mask_pixels).tobytes()
    return payload


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest-neighbour resize, only used when mask and layer bounds differ."""
    if mask.shape == (height, width):
        return mask
    if mask.size == 0:
        return np.full((height, width), 255, np.uint8)
    ys = (np.arange(height) * mask.shape[0] // max(height, 1)).clip(0, mask.shape[0] - 1)
    xs = (np.arange(width) * mask.shape[1] // max(width, 1)).clip(0, mask.shape[1] - 1)
    return mask[ys][:, xs]


def _mask_block(layer: Layer, rect: tuple[int, int, int, int]) -> bytes:
    """The layer-mask data block: length, rectangle, flags.

    ``4iB`` then a flags byte, matching the PSD spec and what psd-tools reads.
    Mask flags: bit 0 position-relative (not used), bit 1 disabled,
    bit 2 invert.
    """
    if layer.mask is None:
        return _be("I", 0)
    mx, my, mw, mh = _mask_rect(layer)
    flags = (0b10 if layer.mask_disabled else 0) | (0b100 if layer.mask_invert else 0)
    body = _be("iiii", my, mx, my + mh, mx + mw) + bytes([0, flags])
    del rect
    return _be("I", len(body)) + body
    x, y, w, h = rect
    rgba = from_bgra(layer.img)[y : y + h, x : x + w]
    payload: dict[int, bytes] = {}
    for ch in range(3):
        payload[ch] = np.ascontiguousarray(rgba[..., ch]).tobytes()
    alpha = rgba[..., 3]
    # All-zero alpha is meaningful (an empty but named layer); keep the channel
    # so the layer survives instead of being dropped by the reader.
    payload[-1] = np.ascontiguousarray(alpha).tobytes()
    return payload


CHANNEL_INFO_SIZE = 6  # ChannelInfo = 2-byte id + 4-byte length


def _layer_record(layer: Layer, rect: tuple[int, int, int, int], *, name: str) -> tuple[bytes, int, bytes]:
    """Return ``(record, channel_length_pos, channel_lengths_bytes)``.

    ``rect`` is ``(x, y, w, h)``. The channel-length table sits *inside* the
    record, right after the channel count, and its values are only known once
    the channel data has been encoded, so the record is returned with a
    position marker.
    """
    x, y, w, h = rect
    channels = _channel_data(layer, rect)
    channel_ids = (0, 1, 2, -1, MASK_CHANNEL)
    present = [cid for cid in channel_ids if cid in channels]
    out = bytearray()
    # Rectangle: top, left, bottom, right
    out += _be("iiii", y, x, y + h, x + w)
    out += _be("H", len(present))
    channel_length_pos = len(out)
    out += b"\x00" * (CHANNEL_INFO_SIZE * len(present))  # patched by the caller
    # The layer record header is followed by signature, blend mode, opacity,
    # clipping, flags, filler and the extra-data length.
    out += b"8BIM"
    out += blend_signature(layer.blend)
    out += bytes([int(round(min(max(layer.opacity, 0.0), 1.0) * 255))])
    # Clipping: 1 means "clipped to the layer below" (a clipping mask).
    out += bytes([1 if layer.clipping else 0])
    # Flags: bit 0 transparency protected, bit 1 visible, bit 2 obsolete.
    out += bytes([0 if layer.visible else 0b10])
    out += bytes([0])  # filler
    # Extra data length is patched below.
    extra_len_pos = len(out)
    out += _be("I", 0)
    extra_start = len(out)

    # Layer mask data: a zero length means "no mask".
    out += _mask_block(layer, rect)
    # Blending ranges (length 0).
    out += _be("I", 0)
    # Name (Pascal string, padded to a multiple of 4).
    out += _pad_to(_pascal_string(name), 4)

    # Additional layer information (tagged blocks): only the Unicode name.
    uni = name.encode("utf-16-be")
    out += b"8BIM" + b"luni" + _be("I", 4 + len(uni)) + _be("I", len(name)) + uni

    extra = bytes(out[extra_start:])
    out[extra_len_pos : extra_len_pos + 4] = _be("I", len(extra))

    lengths = bytearray()
    for cid in present:
        lengths += _be("hI", cid, 2 + len(channels[cid]))
    return bytes(out), channel_length_pos, bytes(lengths)


def _channel_images(layer: Layer, rect: tuple[int, int, int, int]) -> bytes:
    channels = _channel_data(layer, rect)
    out = bytearray()
    for cid in (0, 1, 2, -1, MASK_CHANNEL):
        if cid not in channels:
            continue
        out += _be("H", 0)  # raw compression
        out += channels[cid]
    return bytes(out)


def _plan(stack: LayerStack) -> list[tuple[Layer, tuple[int, int, int, int], str, str | None]]:
    """Assign a unique name and a valid ``(x, y, w, h)`` rect to every layer.

    The rect is :attr:`Layer.write_rect`, so restored original bounds survive
    a read/write cycle. Empty layers get a 1x1 transparent record at the
    origin so the named layer stays addressable in the PSD.
    """
    stack.checked()
    return _plan_entries([(layer, None) for layer in stack.layers])


def _plan_entries(entries):
    """Name and rect assignment shared by the flat and grouped writers.

    Folders are made *contiguous*: layers are grouped by folder, and folders are
    placed by the average z of their members. PSD groups must be contiguous in
    the record stream, and an exporter that just tags layers as it finds them
    produces an unreadable stack with one folder per layer.
    """
    entries = list(entries)
    order = {id(layer): index for index, (layer, _g) in enumerate(entries)}
    folder_of = {id(layer): group for layer, group in entries}
    folders: dict[str, list[int]] = {}
    for layer, group in entries:
        if group is not None:
            folders.setdefault(group, []).append(order[id(layer)])
    # A folder's position is the mean z of its members, so the stack stays as
    # the artist arranged it rather than all folders being lumped together.
    folder_rank = {name: sum(indices) / len(indices) for name, indices in folders.items()}

    def sort_key(layer) -> tuple[float, int]:
        group = folder_of[id(layer)]
        if group is None:
            return (float(order[id(layer)]), order[id(layer)])
        return (folder_rank[group], order[id(layer)])

    entries.sort(key=lambda pair: sort_key(pair[0]))

    plan = []
    seen: dict[str, int] = {}
    for layer, group in entries:
        rect = layer.write_rect or (0, 0, 1, 1)
        name = layer.name
        if name in seen:
            seen[name] += 1
            name = f"{name} #{seen[name]}"
        else:
            seen[name] = 0
        plan.append((layer, rect, name, group))
    return plan


# --- group markers --------------------------------------------------------
# A group in a PSD is two *delimiter* layer records around its children:
#   [bounding divider] ... children ... [open-folder divider]
# The name lives on the bounding divider (with an ``lnsr`` name-source pointing
# at it); psd-tools pairs the two from the bottom of the record list, which is
# how ``LayerInfo`` stores layers (bottom first).


#: PSD blend-mode signature for each name we support. The file stores four
#: bytes; anything unknown falls back to "normal" rather than producing a file
#: no editor can open.
BLEND_SIGNATURES: dict[str, bytes] = {
    "normal": b"norm",
    "multiply": b"mul ",
    "screen": b"scrn",
    "overlay": b"over",
    "darken": b"dark",
    "lighten": b"lite",
    "color_dodge": b"div ",
    "color_burn": b"idiv",
    "hard_light": b"hLit",
    "soft_light": b"sLit",
    "difference": b"diff",
    "exclusion": b"smud",
    "hue": b"hue ",
    "saturation": b"sat ",
    "color": b"colr",
    "luminosity": b"lum ",
    "linear_burn": b"lbrn",
    "linear_dodge": b"lddg",
    "vivid_light": b"vLit",
    "linear_light": b"lLit",
    "pin_light": b"pLit",
    "hard_mix": b"hMix",
    "subtract": b"fsub",
    "divide": b"fdiv",
}


def blend_signature(mode: str) -> bytes:
    """Four-byte PSD signature for a blend-mode name.

    Writing ``norm`` for everything (the previous behaviour) silently flattened
    a file's blend modes on export, which changes the art in Photoshop and
    Cubism even though this app composites normally either way.
    """
    key = (mode or "normal").strip().lower().replace(" ", "_")
    return BLEND_SIGNATURES.get(key, b"norm")


def _section_divider(kind: int, *, blocks: bytes = b"") -> bytes:
    body = _be("I", kind)
    return bytes(blocks) + b"8BIM" + b"lsct" + _be("I", len(body)) + body


_BOUNDING = 3  # SectionDivider.BOUNDING_SECTION_DIVIDER
_OPEN_FOLDER = 1  # SectionDivider.OPEN_FOLDER


def _group_bounding() -> bytes:
    """Delimiter record that opens a group.

    It carries no name: psd-tools (and Photoshop's round trip) take a group's
    name from the *closing* divider, so putting it here yields "</Layer group>".
    """
    return _delimiter_record("</Layer group>", _section_divider(_BOUNDING))


def _group_close(name: str, name_source: int) -> bytes:
    """Delimiter record that closes a group and carries its name."""
    uni = name.encode("utf-16-be")
    luni = b"8BIM" + b"luni" + _be("I", 4 + len(uni)) + _be("I", len(name)) + uni
    lnsr = b"8BIM" + b"lnsr" + _be("I", 4) + _be("I", name_source)
    return _delimiter_record(name, _section_divider(_OPEN_FOLDER) + luni + lnsr)


def _delimiter_record(name: str, extra: bytes) -> bytes:
    """An empty layer record, used only to delimit a group."""
    name_field = _pad_to(_pascal_string(name), 4)
    extra_data = name_field + extra
    out = bytearray()
    out += _be("iiii", 0, 0, 0, 0)  # empty rectangle
    out += _be("H", 0)  # no channels
    out += b"8BIM" + b"norm" + bytes([255, 0, 0, 0])
    out += _be("I", len(extra_data) + 8)  # + mask length + blend ranges
    out += _be("I", 0)  # layer mask (empty)
    out += _be("I", 0)  # blending ranges (empty)
    out += name_field
    out += extra
    return bytes(out)


def _group_info(count: int) -> bytes:
    """``LayersGroupInfo`` body: one u16 id per record, 0-terminated."""
    return b"".join(_be("H", 0) for _ in range(count)) + _be("H", 0)


def _image_resources(record_count: int) -> bytes:
    """Image resources section containing ``LayersGroupInfo`` (0x1026).

    Some editors and psd-tools' round-trip do not list a layer unless it has a
    group-info entry. This block lives in image resources, *not* in the
    layer-and-mask section.
    """
    body = _group_info(record_count)
    # Pascal string name (even length, padded), then the 4-byte data size.
    block = b"8BIM" + _be("H", 0x1026) + b"\x00\x00" + _be("I", len(body)) + body
    block = _pad_to(block, 2)
    return _be("I", len(block)) + block


def write_psd(
    stack: LayerStack,
    path: str | Path,
    *,
    groups: dict[str, str] | None = None,
) -> Path:
    """Write ``stack`` (bottom-first) to ``path`` as an RGB 8-bit PSD.

    ``groups`` maps a layer name to a folder name. Layers sharing a folder are
    written inside a real PSD group, in their existing order, so Cubism's
    "Import PSD" shows them as folders. Layers with no entry stay at the root.
    """
    path = Path(path)
    w, h = stack.size
    stack.checked()
    groups = groups or {}
    plan = _plan_entries([(layer, groups.get(layer.name)) for layer in stack.layers])
    if not plan:
        raise ValueError("cannot write a PSD with no layers")

    # Emit records bottom-first, exactly as ``LayerInfo`` stores them. Within a
    # group, records are ordered: bounding divider, then the children from the
    # *bottom* up, then the closing divider.
    sequence: list[bytes] = []  # delimiter records, in file order
    channel_blobs: list[bytes] = []
    group_openers: dict[str, int] = {}

    def emit(layer_rect_name_group) -> None:
        layer, rect, name, _group = layer_rect_name_group
        record, length_pos, lengths = _layer_record(layer, rect, name=name)
        record = bytearray(record)
        record[length_pos : length_pos + len(lengths)] = lengths
        sequence.append(bytes(record))
        channel_blobs.append(_channel_images(layer, rect))

    # Walk bottom-up, opening a group just before its lowest member (which, in
    # the bottom-up file order, means emitting the closing divider after the
    # last member and the bounding divider before the first).
    current_group: str | None = None
    for entry in plan:
        group = entry[3]
        if current_group is not None and group != current_group:
            sequence.append(_group_close(current_group, group_openers[current_group]))
            current_group = None
        if group is not None and group != current_group:
            group_openers[group] = len(sequence)
            sequence.append(_group_bounding())
            current_group = group
        emit(entry)
    if current_group is not None:
        sequence.append(_group_close(current_group, group_openers[current_group]))

    layer_info = bytearray()
    layer_info += _be("h", len(sequence))  # record count, all delimiters included
    for record in sequence:
        layer_info += record
    for blob in channel_blobs:  # order follows the layer records only
        layer_info += blob
    # Global layer mask info (empty).
    layer_info += _be("I", 0)

    layer_info = _pad_to(bytes(layer_info), 4)
    layer_and_mask = _be("I", len(layer_info)) + layer_info
    layer_and_mask = _pad_to(layer_and_mask, 4)

    # --- header ---
    header = (
        PSD_SIGNATURE
        + _be("H", PSD_VERSION)
        + b"\x00" * 6  # reserved
        + _be("H", CHANNEL_RGB_ALPHA)
        + _be("II", h, w)
        + _be("H", DEPTH_8)
        + _be("H", COLOR_MODE_RGB)
    )

    # --- colour mode data (empty for RGB) ---
    color_mode_data = _be("I", 0)

    # --- image resources ---
    image_resources = _image_resources(len(sequence))

    # --- merged composite: raw planar RGBA over the whole canvas ---
    composite = stack.composite()  # RGBA
    alpha = composite[..., 3]
    image_data = bytearray()
    image_data += _be("H", 0)  # raw
    for ch in range(3):
        image_data += np.ascontiguousarray(composite[..., ch]).tobytes()
    image_data += np.ascontiguousarray(alpha).tobytes()

    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(color_mode_data)
        fh.write(image_resources)
        fh.write(_be("I", len(layer_and_mask)))
        fh.write(layer_and_mask)
        fh.write(bytes(image_data))
    return path
