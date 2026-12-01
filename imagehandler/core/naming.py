"""Canonical parts, name classification and the natural visual order.

``Part`` is the shared vocabulary of all three tools. PSD layer names are
user-authored and wildly inconsistent ("Hair_Front", "hair front 2", "FRONT
HAIR", "Bangs"), so classification is a scored, alias-driven matcher rather
than a regex table of exact names.

The visual order is the top-to-bottom stack that makes anime characters look
right. Note this is a *layer stack* order, not a semantic list: ``Beard`` sits
above ``Head_Base`` because it is drawn on top of the chin, while
``Mouth_Inside`` sits below ``Head_Base`` (inner mouth is behind the face).
The layer whose basename is "Head_Base"/"Face"/"Body" is always the master
mesh everything else attaches to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable

from .ordering import visual_rank


class Part(str, Enum):
    HAIR_FRONT = "Hair_Front"
    HAIR_FRONT_ACCENT = "Hair_Front_Accent"
    EYEBROW_L = "Eyebrow_L"
    EYEBROW_R = "Eyebrow_R"
    EYE_L_LID = "Eye_L_Lid"
    EYE_R_LID = "Eye_R_Lid"
    EYE_L_PUPIL = "Eye_L_Pupil"
    EYE_R_PUPIL = "Eye_R_Pupil"
    EYE_L_WHITE = "Eye_L_White"
    EYE_R_WHITE = "Eye_R_White"
    MOUTH_TOP = "Mouth_Top"
    MOUTH_BOTTOM = "Mouth_Bottom"
    MOUTH_INSIDE = "Mouth_Inside"
    NOSE = "Nose"
    BEARD = "Beard"
    HEAD_BASE = "Head_Base"
    BODY = "Body"
    HAIR_BACK = "Hair_Back"
    OTHER = "Other"

    def __str__(self) -> str:  # nicer logging / JSON
        return self.value

    @classmethod
    def parse(cls, value: "str | Part | None") -> "Part":
        """Map an exact canonical name to a part (``OTHER`` otherwise)."""
        if isinstance(value, Part):
            return value
        if not value:
            return cls.OTHER
        for part in cls:
            if part.value.lower() == str(value).strip().lower():
                return part
        return cls.OTHER

    @classmethod
    def from_name(cls, name: str | None) -> "Part":
        """Classify a (possibly messy) PSD layer name."""
        return classify(name or "")


# "L"/"R" below mean "as named in the art", not screen side. Anime art is
# frequently drawn with the character's left on the viewer's right; rather
# than guess from pixels, we keep the artist's naming and expose a single
# "Mirror character" switch in the rig (see rig/params).
def _is_right(part: Part) -> bool:
    """True for right-side parts, parsed without the "_L"-in-"Pupil" trap."""
    name = part.name  # enum member name: EYE_L_PUPIL, EYEBROW_R, EYE_R_WHITE
    return "_R_" in name or name.endswith("_R")


_ALIASES: dict[Part, tuple[str, ...]] = {
    Part.HAIR_FRONT: ("hairfront", "fronthair", "bangs", "bang", "frontalhair", "front_fringe"),
    Part.HAIR_FRONT_ACCENT: ("ahoge", "cowlick", "antenna", "stray_hair", "hairwhorl"),
    Part.HAIR_BACK: ("hairback", "backhair", "behindhair", "rearhair"),
    Part.EYEBROW_L: ("eyebrowl", "lewbrow", "browl", "lbrow", "eyebrowleft"),
    Part.EYEBROW_R: ("eyebrowr", "rewbrow", "browr", "rbrow", "eyebrowright"),
    Part.EYE_L_LID: ("eyelid", "eyellid", "lid", "eyelidleft"),
    Part.EYE_R_LID: ("eyerlid", "eyerlid", "rlid", "eyelidright"),
    Part.EYE_L_PUPIL: ("eyelpupil", "eye_pupil_l", "lpupil", "pupill", "irisl", "irisleft"),
    Part.EYE_R_PUPIL: ("eyerpupil", "rpupil", "pupilr", "irisr", "irisright"),
    Part.EYE_L_WHITE: ("eyelwhite", "lwhite", "scleral", "eyewhiteleft"),
    Part.EYE_R_WHITE: ("eyerwhite", "rwhite", "sclerar", "eyewhiteright"),
    Part.MOUTH_TOP: ("mouthtop", "upperlip", "toplip", "mouthupper", "lipupper"),
    Part.MOUTH_BOTTOM: ("mouthbottom", "lowerlip", "bottomlip", "mouthlower", "liplower"),
    Part.MOUTH_INSIDE: ("mouthinside", "mouthback", "mouthinner", "innermouth", "mouth_bg", "tongue"),
    Part.NOSE: ("nose",),
    Part.BEARD: ("beard", "moustache", "mustache", "goatee", "whiskers"),
    Part.HEAD_BASE: (
        "head",
        "face",
        "headbase",
        "head_base",
        "baseface",
        "facebase",
        "skin",
        "sketch_head",
        "headskin",
    ),
    Part.BODY: ("body", "robe", "clothes", "cloth", "torso", "dress", "outfit", "shirt", "cloak"),
}

_SIDE_PAIRS: dict[Part, Part] = {
    Part.EYEBROW_L: Part.EYEBROW_R,
    Part.EYE_L_LID: Part.EYE_R_LID,
    Part.EYE_L_PUPIL: Part.EYE_R_PUPIL,
    Part.EYE_L_WHITE: Part.EYE_R_WHITE,
}
_MIRROR = {**{k: v for k, v in _SIDE_PAIRS.items()}, **{v: k for k, v in _SIDE_PAIRS.items()}}


def _is_right(part: Part) -> bool:
    """True for right-side parts, parsed without the "_L"-in-"Pupil" trap."""
    name = part.name  # enum member name: EYE_L_PUPIL, EYEBROW_R, EYE_R_WHITE
    return "_R_" in name or name.endswith("_R")


# Generic tokens that may co-occur with a specific part ("hair" + "front").
_CONTEXT_TOKENS = {
    "hair",
    "head",
    "face",
    "eye",
    "eyes",
    "brow",
    "eyebrow",
    "lid",
    "pupil",
    "white",
    "iris",
    "mouth",
    "lip",
    "lips",
    "inside",
    "inner",
    "top",
    "upper",
    "bottom",
    "lower",
    "back",
    "front",
    "body",
    "nose",
}

_SIDE_L = {"l", "left"}
_SIDE_R = {"r", "right"}

#: Words that mark a layer as *decoration on* a part rather than the part itself.
#: "Body_Shadow" is not the body mesh; claiming it as one would make a shadow
#: the anchor every other layer follows, and would raise a false duplicate-part
#: warning in tool 2. These are deliberately checked before the anatomy rules.
_DECORATION_TOKENS = {
    "shadow",
    "shadows",
    "shading",
    "shade",
    "highlight",
    "highlights",
    "light",
    "lights",
    "glow",
    "blush",
    "sheen",
    "rim",
    "reflection",
    "reflections",
    "specular",
    "noise",
    "texture",
    "overlay",
    "detail",
    "details",
    "effects",
    "fx",
    "copy",
    "fade",
    "faded",
    "gradient",
    "grad",
    "tone",
    "toned",
    "soft",
    "blend",
    "grain",
    "dust",
    "vignette",
    "atmosphere",
    "smoke",
    "sparkle",
    "sparkles",
}

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")


@dataclass(frozen=True)
class Classification:
    part: Part
    confidence: float
    reason: str


def _tokens(name: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(name)]


def _compact(tokens: Iterable[str]) -> str:
    return "".join(t for t in tokens if not t.isdigit())


def _has_any(tokens: set[str], words: Iterable[str]) -> bool:
    return any(w in tokens for w in words)


def _side(tokens: set[str], compact: str) -> str | None:
    """Detect the named side from tokens *or* a glued suffix ("eyelid_R")."""
    if tokens & _SIDE_L:
        return "L"
    if tokens & _SIDE_R:
        return "R"
    # "eyelidr", "browr", "irisl", "eyewhiteright": side is a suffix once
    # digits are dropped. Check right first so "right" wins over a stray "r".
    if compact.endswith("right") or compact.endswith("r"):
        return "R"
    if compact.endswith("left") or compact.endswith("l"):
        return "L"
    return None


def classify(name: str) -> Part:
    """Best-effort exact part for a PSD layer name (``OTHER`` if unsure)."""
    return classify_detailed(name).part


def classify_detailed(name: str) -> Classification:
    """Classify a layer name, returning confidence and a human-readable reason.

    The matcher is ordered from most-specific to least-specific so that e.g.
    ``Eye_L_White`` never matches the generic ``eyelid`` rule and ``Hair_Back``
    is not swallowed by the bare ``back`` token.
    """
    raw = name or ""
    tokens = _tokens(raw)
    toks = set(tokens)
    compact = _compact(tokens)
    if not compact:
        return Classification(Part.OTHER, 0.0, "empty name")

    side = _side(toks, compact)

    # 1. Exact formal names such as "Eye_L_Pupil" or "eyel".
    parsed = Part.parse(raw)
    if parsed is not Part.OTHER:
        return Classification(parsed, 1.0, "exact part name")
    formal = {
        "eyelid": "Eye_L_Lid",
        "eyerlid": "Eye_R_Lid",
        "eyelpupil": "Eye_L_Pupil",
        "eyerpupil": "Eye_R_Pupil",
        "eyelwhite": "Eye_L_White",
        "eyerwhite": "Eye_R_White",
    }
    if compact in formal:
        return Classification(Part.parse(formal[compact]), 0.99, "formal eye name")

    # 2. Compound rules (side + type). Most art uses these forms.
    eye_kind: Part | None = None
    if _has_any(toks, ("pupil", "iris")):
        eye_kind = Part.EYE_L_PUPIL if side == "L" else Part.EYE_R_PUPIL if side == "R" else None
    elif "white" in toks or "sclera" in toks or "sclerae" in toks:
        eye_kind = Part.EYE_L_WHITE if side == "L" else Part.EYE_R_WHITE if side == "R" else None
    elif "lid" in toks or ("eye" in toks and "eyelid" in compact):
        eye_kind = Part.EYE_L_LID if side == "L" else Part.EYE_R_LID if side == "R" else None
    if eye_kind is not None:
        return Classification(eye_kind, 0.95 if side else 0.75, "eye part with side")

    if ("brow" in compact or "eyebrow" in toks) and side:
        part = Part.EYEBROW_L if side == "L" else Part.EYEBROW_R
        return Classification(part, 0.95, "eyebrow with side")
    if ("brow" in compact or "eyebrow" in toks) and not side:
        # A single unlabelled eyebrow sheet is ambiguous; leave it for the user.
        return Classification(Part.OTHER, 0.4, "eyebrow without side")

    if "mouth" in toks or "lip" in toks or "lips" in toks:
        if _has_any(toks, ("inside", "inner", "back", "bg", "background", "tongue")):
            return Classification(Part.MOUTH_INSIDE, 0.95, "inner mouth")
        if _has_any(toks, ("top", "upper")):
            return Classification(Part.MOUTH_TOP, 0.95, "upper lip")
        if _has_any(toks, ("bottom", "lower")):
            return Classification(Part.MOUTH_BOTTOM, 0.95, "lower lip")
        return Classification(Part.OTHER, 0.4, "mouth without a half")

    if "nose" in toks:
        return Classification(Part.NOSE, 0.95, "nose")

    # Decoration on a part (shadow, highlight, duplicate) is not the part. Checked
    # after the unambiguous anatomy names (nose, mouth halves) so "mouth shadow"
    # still resolves sensibly, but before head/body matching.
    if toks & _DECORATION_TOKENS:
        return Classification(Part.OTHER, 0.5, "decoration on a part, not the part")

    if _has_any(toks, ("beard", "mustache", "moustache", "goatee", "whiskers")):
        return Classification(Part.BEARD, 0.95, "beard")

    if _has_any(toks, ("ahoge", "cowlick", "antenna", "stray")):
        return Classification(Part.HAIR_FRONT_ACCENT, 0.9, "hair accent")
    if "hair" in toks or "bangs" in toks or "bang" in toks:
        if _has_any(toks, ("back", "behind", "rear")):
            return Classification(Part.HAIR_BACK, 0.95, "back hair")
        if _has_any(toks, ("front", "bangs", "bang", "frontal", "fringe")):
            return Classification(Part.HAIR_FRONT, 0.95, "front hair")
        # "ahoge" / "cowlick" / "sidelock" / unknown hair pieces belong in front.
        return Classification(Part.HAIR_FRONT, 0.6, "hair, assumed front")

    if _has_any(toks, ("head", "face", "skin")):
        return Classification(Part.HEAD_BASE, 0.9, "head base")

    if _has_any(toks, ("body", "robe", "clothes", "cloth", "torso", "dress", "outfit", "shirt", "cloak")):
        return Classification(Part.BODY, 0.9, "body")

    # 3. Alias fallback on the compacted token string. Longest alias wins, so
    #    "eyewhiteright" is not captured by the shorter "eyewhite" first. An
    #    explicit side token in the layer name wins over the alias's suffix.
    best: tuple[int, Part, str, str | None] | None = None
    for part, aliases in _ALIASES.items():
        for alias in aliases:
            if not (compact == alias or compact.startswith(alias) or alias in compact):
                continue
            alias_side = _side({alias}, alias)
            priority = len(alias) + (1 if alias_side else 0)
            if best is None or priority > best[0]:
                best = (priority, part, alias, alias_side)
    if best is not None:
        _, part, alias, alias_side = best
        # A side written in the layer name ("eyelid_R") is authoritative; the
        # alias only supplies one when the name does not ("eyewhiteright").
        chosen_side = side or alias_side
        target = part
        if chosen_side is not None and part in _MIRROR:
            if (chosen_side == "R") != _is_right(part):
                target = _MIRROR[part]
        return Classification(target, 0.7, f"alias {alias!r}")

    if toks and toks <= _CONTEXT_TOKENS:
        return Classification(Part.OTHER, 0.2, "generic anatomy word only")
    return Classification(Part.OTHER, 0.0, "no rule matched")


# --- visual order --------------------------------------------------------

#: Top-to-bottom visual stack. Bare names the same as :class:`Part` values.
VISUAL_ORDER: tuple[str, ...] = (
    "Hair_Front_Accent",
    "Hair_Front",
    "Eyebrow_L",
    "Eyebrow_R",
    "Eye_L_Lid",
    "Eye_R_Lid",
    "Eye_L_Pupil",
    "Eye_R_Pupil",
    "Eye_L_White",
    "Eye_R_White",
    "Mouth_Top",
    "Mouth_Bottom",
    "Beard",
    "Head_Base",
    "Nose",
    "Mouth_Inside",
    "Body",
    "Hair_Back",
)


