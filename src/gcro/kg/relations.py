"""Frozen conservative relation equivalence used only for reproducible evaluation."""

from __future__ import annotations

from ..text import normalize_relation

RELATION_EQUIVALENCE_VERSION = "relation_families_v1"

# These are lexical paraphrase families, not an ontology-completion model.  The
# list is frozen before test evaluation and deliberately excludes broad partial
# token matching (for example, plain ``date`` never matches ``date_of_birth``).
_RAW_FAMILIES: dict[str, set[str]] = {
    "birth_date": {"birth_date", "date_of_birth", "born_on", "birthday"},
    "birth_place": {"birth_place", "place_of_birth", "born_in"},
    "death_date": {"death_date", "date_of_death", "died_on"},
    "death_place": {"death_place", "place_of_death", "died_in"},
    "citizenship": {"citizenship", "country_of_citizenship", "nationality"},
    "location": {
        "location",
        "located_in",
        "location_in",
        "country",
        "administrative_territorial_entity",
    },
    "founding_date": {"founding_date", "founded", "inception", "established"},
    "release_date": {
        "release_date",
        "publication_date",
        "published_on",
        "premiere_date",
    },
    "creator": {"creator", "created_by", "author", "written_by"},
    "director": {"director", "directed_by"},
    "screenwriter": {"screenwriter", "screenplay_by", "written_by"},
    "composer": {"composer", "composed_by", "music_by"},
    "performer": {"performer", "performed_by", "cast_member", "actor"},
    "parent": {"parent", "father", "mother", "child_of"},
    "child": {"child", "son", "daughter", "parent_of"},
    "spouse": {"spouse", "married_to", "wife", "husband"},
    "member": {"member", "member_of", "part_of", "belongs_to"},
    "educated_at": {"educated_at", "education", "alma_mater"},
    "employer": {"employer", "employed_by", "worked_for"},
    "occupation": {"occupation", "profession", "job"},
    "headquarters": {"headquarters", "headquartered_in", "head_office_location"},
    # ``capital_of`` commonly reverses the head/tail convention, so it is not
    # treated as a same-direction paraphrase of ``capital``.
    "capital": {"capital"},
    "language": {"language", "official_language", "languages_spoken"},
    "owned_by": {"owned_by", "owner", "parent_organization"},
    "part_of_series": {"part_of_series", "series", "installment_of"},
}

RELATION_FAMILIES: dict[str, frozenset[str]] = {
    family: frozenset(normalize_relation(value) for value in values | {family})
    for family, values in _RAW_FAMILIES.items()
}

_FAMILY_BY_RELATION: dict[str, frozenset[str]] = {}
for _family, _members in RELATION_FAMILIES.items():
    for _member in _members:
        # Ambiguous members (notably written_by) retain every possible family.
        _FAMILY_BY_RELATION[_member] = _FAMILY_BY_RELATION.get(
            _member, frozenset()
        ) | frozenset({_family})


def relation_equivalent(left: str, right: str) -> bool:
    """Return exact-normalized or same-frozen-family equivalence."""

    normalized_left = normalize_relation(left)
    normalized_right = normalize_relation(right)
    if normalized_left == normalized_right:
        return True
    return bool(
        _FAMILY_BY_RELATION.get(normalized_left, frozenset())
        & _FAMILY_BY_RELATION.get(normalized_right, frozenset())
    )
