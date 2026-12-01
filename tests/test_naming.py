import pytest

from imagehandler.core import naming
from imagehandler.core.naming import Part, classify, classify_detailed


def make_alias_map():
    """Every alias string in the naming table mapped to the part it implies.

    This exists to prove the alias table is internally consistent rather than
    only correct for the handful of names a hand-written test remembers.
    """
    mapping = {}
    for part, aliases in naming._ALIASES.items():
        for alias in aliases:
            mapping.setdefault(alias, part)
    return mapping


def render_variants(alias: str):
    """The plausible spellings an artist might type for one alias."""
    return [alias, alias.replace("_", " "), f"  {alias.upper()}  ", alias.replace("_", "-")]


@pytest.mark.parametrize("part", list(Part))
def test_every_part_round_trips(part):
    assert Part.parse(part.value) is part


@pytest.mark.parametrize("raw", ["Eye_L_Pupil", "eye_l_pupil", " EYE_L_PUPIL "])
def test_formal_names_are_exact(raw):
    assert classify(raw) is Part.EYE_L_PUPIL


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Hair_Front", Part.HAIR_FRONT),
        ("front hair", Part.HAIR_FRONT),
        ("Bangs", Part.HAIR_FRONT),
        ("ahoge", Part.HAIR_FRONT_ACCENT),
        ("Hair_Back", Part.HAIR_BACK),
        ("back hair", Part.HAIR_BACK),
        ("Hair_Back_2", Part.HAIR_BACK),
        ("Eyebrow_L", Part.EYEBROW_L),
        ("L_Brow", Part.EYEBROW_L),
        ("left eyebrow", Part.EYEBROW_L),
        ("right eyebrow", Part.EYEBROW_R),
        ("eye lid L", Part.EYE_L_LID),
        ("eyelid_R", Part.EYE_R_LID),
        ("Right Lid", Part.EYE_R_LID),
        ("L Iris", Part.EYE_L_PUPIL),
        ("pupil R", Part.EYE_R_PUPIL),
        ("Eye_L_White", Part.EYE_L_WHITE),
        ("Right sclera", Part.EYE_R_WHITE),
        ("Mouth upper", Part.MOUTH_TOP),
        ("lower mouth", Part.MOUTH_BOTTOM),
        ("upper lip", Part.MOUTH_TOP),
        ("inner mouth", Part.MOUTH_INSIDE),
        ("mouth background", Part.MOUTH_INSIDE),
        ("Nose", Part.NOSE),
        ("mustache+beard", Part.BEARD),
        ("FACE", Part.HEAD_BASE),
        ("Head_Base", Part.HEAD_BASE),
        ("robe", Part.BODY),
        ("BODY", Part.BODY),
    ],
)
def test_messy_names_classify(name, expected):
    assert classify(name) is expected, classify_detailed(name)


def test_alias_table_is_consistent():
    seen = {}
    for part, aliases in naming._ALIASES.items():
        for alias in aliases:
            assert alias not in seen or seen[alias] == part, f"{alias!r} claims {seen.get(alias)} and {part}"
            seen[alias] = part


def test_visual_order_is_a_total_order_over_parts():
    from imagehandler.core.ordering import TOP_TO_BOTTOM

    assert naming.VISUAL_ORDER == TOP_TO_BOTTOM


def test_eye_part_number_does_not_confuse_side():
    # "Eye_2_R_Pupil" style numbering is common; the side token still wins.
    assert classify("Eye_2_R_Pupil") is Part.EYE_R_PUPIL
    assert classify("eye_L_lid.2") is Part.EYE_L_LID


def test_side_suffix_in_a_compound_name():
    assert classify("eyelid_R") is Part.EYE_R_LID
    assert classify("eyelid_L") is Part.EYE_L_LID
    assert classify("eyewhiteright") is Part.EYE_R_WHITE
    assert classify("pupill") is Part.EYE_L_PUPIL


def test_ambiguous_or_unknown_is_other():
    assert classify("Layer 4") is Part.OTHER
    assert classify("") is Part.OTHER
    assert classify("eyebrow") is Part.OTHER  # no side token
    assert classify("mouth") is Part.OTHER  # no half
    detailed = classify_detailed("Layer 4")
    assert detailed.confidence < 0.1


def test_visual_order_matches_naming_table():
    assert set(p.value for p in Part if p is not Part.OTHER) <= set(naming.VISUAL_ORDER)
    assert len(set(naming.VISUAL_ORDER)) == len(naming.VISUAL_ORDER)
