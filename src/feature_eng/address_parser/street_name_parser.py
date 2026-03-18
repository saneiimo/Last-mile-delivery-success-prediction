import re
from typing import Iterable

import pandas as pd

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler
from src.config.config import (
    STREET_TYP_MAPPING,
    STREET_DIR_MAPPING,
    SECONDARY_ADDRESS_PATTERNS,
)


# =============================================================================
# Address-Matching Utilities
# =============================================================================
#
# What this script provides:
# 1) Text normalization helpers for declared and master addresses.
# 2) A scoring function that combines multiple fuzzy metrics.
# 3) An optimized matcher that caches repeated work and returns:
#    - best_matches_df: one best candidate per declared address
#    - scored_candidates_df: all candidate scores (optional, for debugging)
#
# Key optimization ideas:
# - Normalize each unique candidate street triple once.
# - Parse each declared address once per group id.
# - Score in one pass using itertuples(name=None) to reduce pandas overhead.
# - Select best row per group with groupby(...).idxmax().
# =============================================================================


# ---------------------------------------------------------------------
# 1) Build reusable regex rules once
# ---------------------------------------------------------------------
def build_phrase_rules(mapping_dict: dict) -> list[tuple[re.Pattern, str]]:
    """
    Build compiled regex replacement rules from a phrase mapping.

    Parameters
    ----------
    mapping_dict : dict
        Mapping of raw phrase -> canonical abbreviation.
        Example:
            {
                "NORTH EAST": "NE",
                "STREET": "ST"
            }

    Returns
    -------
    list[tuple[re.Pattern, str]]
        List of compiled (pattern, replacement) rules.

    Notes
    -----
    - Rules are sorted longest phrase first, so specific phrases are applied
      before shorter overlapping phrases.
    - Spaces and hyphens in source phrases are treated as equivalent separators.
    - Word boundaries are enforced so substrings inside larger words are not
      accidentally replaced.
    """
    compiled_rules = []

    for raw_phrase, canonical_value in sorted(
        mapping_dict.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        parts = re.split(r"[\s\-]+", str(raw_phrase).upper().strip())
        phrase_pattern = r"[\s\-]+".join(re.escape(part) for part in parts if part)
        pattern = re.compile(rf"(?<!\w){phrase_pattern}(?!\w)")
        compiled_rules.append((pattern, str(canonical_value).upper().strip()))

    return compiled_rules


# Compile once so we do not recompile regexes for every address.
DIR_RULES = build_phrase_rules(STREET_DIR_MAPPING)
TYPE_RULES = build_phrase_rules(STREET_TYP_MAPPING)


# ---------------------------------------------------------------------
# 2) Text normalization helpers
# ---------------------------------------------------------------------
def _apply_phrase_rules(text: str, compiled_rules: list) -> str:
    """
    Apply a sequence of precompiled phrase replacement rules.

    Parameters
    ----------
    text : str
        Input text to normalize.
    compiled_rules : list[tuple[re.Pattern, str]]
        Output from build_phrase_rules(...).

    Returns
    -------
    str
        Text after all replacements are applied in order.
    """
    for pattern, replacement in compiled_rules:
        text = pattern.sub(replacement, text)
    return text


def _remove_secondary_address_parts(text: str) -> str:
    """
    Remove apartment/suite/floor/buzzer-like fragments from address text.

    Parameters
    ----------
    text : str
        Raw address text.

    Returns
    -------
    str
        Cleaned text with extra whitespace collapsed.

    Notes
    -----
    Secondary-unit fragments are often noise for street matching and can
    reduce fuzzy score quality if left in place.
    """
    for pattern in SECONDARY_ADDRESS_PATTERNS:
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalize_free_text(text: object) -> str:
    """
    Lightweight text normalization used across declared and candidate strings.

    Steps:
    1) Convert to uppercase.
    2) Remove low-value punctuation.
    3) Collapse repeated whitespace.

    Parameters
    ----------
    text : any
        Input text to normalize.

    Returns
    -------
    str
        Clean normalized text, or empty string when input is null-like.
    """
    if pd.isna(text):
        return ""

    text = str(text).upper().strip()
    text = re.sub(r"[.,;/()]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_declared_address(
    address_line: str,
    street_types_valid: Iterable,
    street_dirs_valid: Iterable,
) -> dict:
    """
    Purpose
    -------
    Convert a free-form declared address line into structured fields for matching
    against master street data:
        - street_name
        - street_type
        - street_dir

    Why this parser exists
    ----------------------
    Real customer-entered addresses are noisy and often incomplete. This parser is
    designed to improve matching quality while keeping the logic general and
    maintainable.

    Typical messy inputs handled
    ----------------------------
    - 150 WEST DR
    - 631-576 FRONT
    - 595 BAY
    - 6 CRESCENT
    - UNIT 3-21Avenue Road
    - SUITE 1305 - 1031st Street

    Key rules and safeguards
    ------------------------
    1) Normalize and denoise text
    - Uppercase and remove low-value punctuation
    - Remove secondary-unit fragments (unit, suite, floor, buzzer, etc.)
    - Repair common missing spacing patterns around numeric tokens

    2) Direction normalization strategy
    - Apply direction phrase normalization globally for multi-word forms
        (for example, NORTH EAST to NE)
    - Do not globally normalize street types in free text, to avoid corrupting
        names that contain type-like words (for example, AVENUE ROAD)

    3) Leading numeric stripping
    - Remove civic or unit-like numeric prefixes before street parsing
    - Remove range-like prefixes such as 631-576 when they are not street names

    4) Non-empty street-name protection
    - Never extract a type or direction token if doing so would leave no
        street-name token
    - Prevents over-extraction in short/ambiguous inputs:
        - 595 BAY stays name=BAY (not type=BAY)
        - 6 CRESCENT stays name=CRESCENT (not type=CRES)
        - 631-576 FRONT stays name=FRONT
        - 150 WEST DR keeps WEST as street name; DR can remain street type

    5) Suffix-first extraction with prefix fallback
    - Prefer extracting suffix direction/type in standard street format
    - If no suffix direction is found, allow optional prefix direction
        (for example, E MAIN ST)

    Parameters
    ----------
    address_line : str
        Raw declared address text.
    street_types_valid : iterable
        Known street-type values from the master table.
    street_dirs_valid : iterable
        Known street-direction values from the master table.

    Returns
    -------
    dict
        {
            "raw_address": original input text,
            "normalized_text": normalized string used for parsing,
            "street_name": parsed street name,
            "street_type": parsed canonical street type or None,
            "street_dir": parsed canonical street direction or None,
            "street_name_tokens": token list used to build street_name
        }
    """

    # ----------------------------------------------------------
    # 1 Normalize text
    # ----------------------------------------------------------

    text = _normalize_free_text(address_line)
    text = _remove_secondary_address_parts(text)

    # Fix missing space between number and letter
    # Example: 21Avenue -> 21 Avenue
    text = re.sub(r"(\d)([A-Z])", r"\1 \2", text)

    # Fix missing space in ordinal streets
    # Example: 1031st -> 10 31st
    text = re.sub(r"(\d{2,})(ST|ND|RD|TH)\b", r"\1 \2", text)

    # ----------------------------------------------------------
    # Normalize direction phrases without abbreviating them
    # ----------------------------------------------------------
    # Convert multi-word directions to single tokens but keep
    # the full word so we don't destroy street names like WEST.

    text = re.sub(r"\bNORTH[\s\-]+EAST\b", "NORTHEAST", text)
    text = re.sub(r"\bNORTH[\s\-]+WEST\b", "NORTHWEST", text)
    text = re.sub(r"\bSOUTH[\s\-]+EAST\b", "SOUTHEAST", text)
    text = re.sub(r"\bSOUTH[\s\-]+WEST\b", "SOUTHWEST", text)

    # French equivalents
    text = re.sub(r"\bNORD[\s\-]+EST\b", "NORDEST", text)
    text = re.sub(r"\bNORD[\s\-]+OUEST\b", "NORDOUEST", text)
    text = re.sub(r"\bSUD[\s\-]+EST\b", "SUDEST", text)
    text = re.sub(r"\bSUD[\s\-]+OUEST\b", "SUDOUEST", text)

    # Convert hyphens to spaces
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split() if text else []

    # ----------------------------------------------------------
    # 2 Remove numeric prefixes
    # ----------------------------------------------------------

    # Remove numeric ranges like 631-576
    while tokens and re.fullmatch(r"\d+\-\d+[A-Z]?", tokens[0]):
        tokens.pop(0)

    # Remove civic numbers
    while tokens and re.fullmatch(r"\d+[A-Z]?", tokens[0]):
        tokens.pop(0)

    # ----------------------------------------------------------
    # 3 Build valid sets
    # ----------------------------------------------------------

    valid_type_set = {str(v).upper().strip() for v in street_types_valid if pd.notna(v)}

    valid_dir_set = {str(v).upper().strip() for v in street_dirs_valid if pd.notna(v)}

    valid_type_set.update(str(v).upper() for v in STREET_TYP_MAPPING.values())
    valid_type_set.update(str(k).upper() for k in STREET_TYP_MAPPING.keys())

    valid_dir_set.update(str(v).upper() for v in STREET_DIR_MAPPING.values())
    valid_dir_set.update(str(k).upper() for k in STREET_DIR_MAPPING.keys())

    type_to_abbr = {k.upper(): v.upper() for k, v in STREET_TYP_MAPPING.items()}
    type_to_abbr.update({v.upper(): v.upper() for v in STREET_TYP_MAPPING.values()})

    dir_to_abbr = {k.upper(): v.upper() for k, v in STREET_DIR_MAPPING.items()}
    dir_to_abbr.update({v.upper(): v.upper() for v in STREET_DIR_MAPPING.values()})

    extracted_type = None
    extracted_dir = None

    # ----------------------------------------------------------
    # 4 Extract suffix type / direction
    # ----------------------------------------------------------

    while tokens:

        last = tokens[-1]

        # Extract direction only if more tokens remain
        if extracted_dir is None and last in valid_dir_set and len(tokens) > 1:
            extracted_dir = dir_to_abbr.get(tokens.pop(), last)
            continue

        # Extract type only if more tokens remain
        if extracted_type is None and last in valid_type_set and len(tokens) > 1:
            extracted_type = type_to_abbr.get(tokens.pop(), last)
            continue

        break

    # ----------------------------------------------------------
    # 5 Prefix direction (E MAIN ST)
    # ----------------------------------------------------------

    if (
        extracted_dir is None
        and tokens
        and tokens[0] in valid_dir_set
        and len(tokens) > 1
    ):
        first = tokens.pop(0)
        extracted_dir = dir_to_abbr.get(first, first)

    # ----------------------------------------------------------
    # 6 Build street name
    # ----------------------------------------------------------

    street_name_tokens = [
        token for token in tokens if not re.fullmatch(r"\d+[A-Z]?", token)
    ]

    street_name = " ".join(street_name_tokens).strip()

    # ----------------------------------------------------------
    # 7 Protection rule (prevents empty street name)
    # ----------------------------------------------------------

    if not street_name and extracted_type:
        street_name = extracted_type
        extracted_type = None

    if not street_name and extracted_dir:
        street_name = extracted_dir
        extracted_dir = None

    return {
        "raw_address": address_line,
        "normalized_text": text,
        "street_name": street_name,
        "street_type": extracted_type,
        "street_dir": extracted_dir,
        "street_name_tokens": street_name_tokens,
    }


def _normalize_master_candidate(candidate_row: dict) -> dict:
    """
    Normalize one master candidate row into the same canonical space as declared addresses.

    Parameters
    ----------
    candidate_row : dict-like
        Must contain keys: street_nam, street_typ, street_dir.

    Returns
    -------
    dict
        {
            "street_name": normalized name,
            "street_type": normalized type or None,
            "street_dir": normalized dir or None,
            "full_street": concatenated canonical text
        }
    """
    street_name = _normalize_free_text(candidate_row.get("street_nam", ""))
    street_type = _normalize_free_text(candidate_row.get("street_typ", ""))
    street_dir = _normalize_free_text(candidate_row.get("street_dir", ""))

    # Keep candidate strings in the same phrase normalization system.
    street_type = _apply_phrase_rules(street_type, TYPE_RULES)
    street_dir = _apply_phrase_rules(street_dir, DIR_RULES)

    street_name = street_name.replace("-", " ")
    street_name = re.sub(r"\s+", " ", street_name).strip()

    return {
        "street_name": street_name,
        "street_type": street_type or None,
        "street_dir": street_dir or None,
        "full_street": " ".join(
            part for part in [street_name, street_type, street_dir] if part
        ).strip(),
    }


# ---------------------------------------------------------------------
# 3) Scoring
# ---------------------------------------------------------------------
def _score_candidate(parsed_declared: dict, candidate: dict) -> dict:
    """
    Score one pre-normalized candidate against one parsed declared address.

    Parameters
    ----------
    parsed_declared : dict
        Output of normalize_declared_address(...).
    candidate : dict
        Output of _normalize_master_candidate(...).

    Returns
    -------
    dict
        Detailed score components plus normalized candidate components.

    Notes
    -----
    Scoring rules:
    - Name score: weighted blend of token_set_ratio, WRatio, Jaro-Winkler
    - Type/dir score: 60 if missing in declared, 100 if exact match, 0 if mismatch
    - Final match score: 0.80 * name + 0.10 * type + 0.10 * dir
    """
    declared_name = parsed_declared["street_name"]
    candidate_name = candidate["street_name"]

    if not declared_name:
        name_token_score = 0.0
        name_wratio_score = 0.0
        name_jw_score = 0.0
        name_score = 0.0
    else:
        # Multi-metric blend gives more stable ranking than a single fuzzy metric.
        name_token_score = fuzz.token_set_ratio(declared_name, candidate_name)
        name_wratio_score = fuzz.WRatio(declared_name, candidate_name)
        name_jw_score = 100.0 * JaroWinkler.normalized_similarity(
            declared_name,
            candidate_name,
        )
        name_score = (
            0.50 * name_token_score + 0.30 * name_wratio_score + 0.20 * name_jw_score
        )

    declared_type = parsed_declared["street_type"]
    candidate_type = candidate["street_type"]
    if not declared_type:
        type_score = 60.0
    elif declared_type == candidate_type:
        type_score = 100.0
    else:
        type_score = 0.0

    declared_dir = parsed_declared["street_dir"]
    candidate_dir = candidate["street_dir"]
    if not declared_dir:
        dir_score = 60.0
    elif declared_dir == candidate_dir:
        dir_score = 100.0
    else:
        dir_score = 0.0

    total_score = 0.80 * name_score + 0.10 * type_score + 0.10 * dir_score

    return {
        "match_score": total_score,
        "name_score": name_score,
        "name_token_score": name_token_score,
        "name_wratio_score": name_wratio_score,
        "name_jw_score": name_jw_score,
        "type_score": type_score,
        "dir_score": dir_score,
        "candidate_street_name": candidate["street_name"],
        "candidate_street_type": candidate["street_type"],
        "candidate_street_dir": candidate["street_dir"],
        "candidate_full_street": candidate["full_street"],
    }


# ---------------------------------------------------------------------
# 4) Optimized matcher
# ---------------------------------------------------------------------
def match_street_name(
    merged_df: pd.DataFrame,
    street_df: pd.DataFrame,
    group_col: str = "left_row_id",
    address_col: str = "address_line",
    return_scored_candidates: bool = True,
) -> tuple:
    """
    Find the best master-address candidate per declared address (optimized).

    Parameters
    ----------
    merged_df : pd.DataFrame
        Candidate-expanded dataframe after postal-code matching
        (typically declared-address rows joined to master candidates by postal code).
    street_df : pd.DataFrame
        Master street dataframe used only to derive valid type/dir vocabulary.
    group_col : str, default "left_row_id"
        Column that identifies one original declared address row.
    address_col : str, default "address_line"
        Column containing declared address text.
    return_scored_candidates : bool, default True
        - True: return full scored candidate rows (best for debugging)
        - False: return only minimal scoring columns (faster + lower memory)

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        - best_matches_df: One highest-scoring row per group.
        - scored_candidates_df: All scored candidate rows (full or minimal depending on flag).

    Notes
    -----
    Optimizations:
    - Avoids repeated normalization by using lookup caches
    - Uses tuple-based row iteration for lower per-row overhead
    - Uses vectorized groupby idxmax to pick winners
    """
    # Build the known type/dir vocabulary from master data once.
    street_types_valid = (
        street_df["street_typ"].dropna().astype(str).str.upper().unique()
    )
    street_dirs_valid = (
        street_df["street_dir"].dropna().astype(str).str.upper().unique()
    )

    # 1) Cache normalized candidates by unique street triple.
    candidate_cols = ["street_nam", "street_typ", "street_dir"]
    unique_candidates = merged_df[candidate_cols].drop_duplicates()

    candidate_lookup = {}
    for street_nam, street_typ, street_dir in unique_candidates.itertuples(
        index=False, name=None
    ):
        key = (street_nam, street_typ, street_dir)
        candidate_lookup[key] = _normalize_master_candidate(
            {
                "street_nam": street_nam,
                "street_typ": street_typ,
                "street_dir": street_dir,
            }
        )

    # 2) Cache parsed declared addresses by unique group id.
    left_unique = merged_df[[group_col, address_col]].drop_duplicates(
        subset=[group_col], keep="first"
    )
    declared_lookup = {}
    for left_id, addr in left_unique.itertuples(index=False, name=None):
        declared_lookup[left_id] = normalize_declared_address(
            addr,
            street_types_valid=street_types_valid,
            street_dirs_valid=street_dirs_valid,
        )

    # Build a column-position map once for fast tuple indexing.
    cols = list(merged_df.columns)
    col_pos = {c: i for i, c in enumerate(cols)}
    i_group = col_pos[group_col]
    i_street_nam = col_pos["street_nam"]
    i_street_typ = col_pos["street_typ"]
    i_street_dir = col_pos["street_dir"]

    # 3) Score each merged row exactly once.
    scored_rows = []
    for row in merged_df.itertuples(index=False, name=None):
        left_id = row[i_group]
        parsed_declared = declared_lookup[left_id]

        key = (row[i_street_nam], row[i_street_typ], row[i_street_dir])
        candidate_norm = candidate_lookup[key]

        score_parts = _score_candidate(parsed_declared, candidate_norm)

        if return_scored_candidates:
            # Full output for diagnostics and detailed review.
            rec = dict(zip(cols, row))
            rec["declared_street_name"] = parsed_declared["street_name"]
            rec["declared_street_type"] = parsed_declared["street_type"]
            rec["declared_street_dir"] = parsed_declared["street_dir"]
            rec["declared_normalized_text"] = parsed_declared["normalized_text"]
            rec.update(score_parts)
            scored_rows.append(rec)
        else:
            # Minimal output if only ranking metrics are required.
            scored_rows.append(
                {
                    group_col: left_id,
                    "match_score": score_parts["match_score"],
                    "name_score": score_parts["name_score"],
                    "name_token_score": score_parts["name_token_score"],
                    "name_wratio_score": score_parts["name_wratio_score"],
                    "name_jw_score": score_parts["name_jw_score"],
                    "type_score": score_parts["type_score"],
                    "dir_score": score_parts["dir_score"],
                }
            )

    scored_candidates_df = pd.DataFrame(scored_rows)

    # 4) Pick top candidate per group.
    idx = scored_candidates_df.groupby(group_col, dropna=False)["match_score"].idxmax()
    best_matches_df = scored_candidates_df.loc[idx].reset_index(drop=True)

    return best_matches_df, scored_candidates_df
