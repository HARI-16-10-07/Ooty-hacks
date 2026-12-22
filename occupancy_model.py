"""Descriptive ecological observation baseline without occupancy-label access.

The reference occupancy file is deliberately not opened by this module. The
available detector table is not a complete survey-by-species matrix, so absent
keys are unknown observations rather than non-detections. Consequently this
module reports observed detection flags, qualified effort, covariates, and
carefully qualified follow-up signals; it does not estimate occupancy or
detection probabilities and does not perform supervised training or evaluation.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


SURVEY_COLUMNS = (
    "survey_id",
    "site_id",
    "wave",
    "replicate",
    "modality",
    "scheduled_minutes",
    "active_minutes",
    "noise_index",
    "obstruction_index",
    "rain_index",
    "firmware",
    "time_of_day",
)
DETECTOR_COLUMNS = (
    "survey_id",
    "species_id",
    "reported_detection",
    "model_score",
    "event_count",
)
HABITAT_COLUMNS = (
    "site_id",
    "wave",
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
)
SITE_COLUMNS = (
    "site_id",
    "region",
    "elevation_m",
    "initial_canopy",
    "initial_isolation",
    "audit_cost",
)
SPECIES_COLUMNS = (
    "species_id",
    "guild",
    "audio_suitability",
    "camera_suitability",
    "conservation_weight",
)

DATASET_COLUMNS = {
    "surveys.csv": SURVEY_COLUMNS,
    "detector_outputs.csv": DETECTOR_COLUMNS,
    "habitat_by_wave.csv": HABITAT_COLUMNS,
    "sites.csv": SITE_COLUMNS,
    "species.csv": SPECIES_COLUMNS,
}
NUMERIC_COLUMNS = {
    "surveys.csv": (
        "replicate",
        "scheduled_minutes",
        "active_minutes",
        "noise_index",
        "obstruction_index",
        "rain_index",
    ),
    "detector_outputs.csv": ("model_score", "event_count"),
    "habitat_by_wave.csv": (
        "canopy_fraction",
        "fragmentation",
        "disturbance_index",
        "water_availability",
    ),
    "sites.csv": (
        "elevation_m",
        "initial_canopy",
        "initial_isolation",
        "audit_cost",
    ),
    "species.csv": (
        "audio_suitability",
        "camera_suitability",
        "conservation_weight",
    ),
}
SURVEY_ENVIRONMENT_COLUMNS = (
    "noise_index",
    "obstruction_index",
    "rain_index",
)
HABITAT_COVARIATE_COLUMNS = (
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
)
MISSING_TOKENS = frozenset(("", "NA", "N/A", "NULL", "NAN", "NONE"))
POSITIVE_FLAGS = frozenset(("1", "true"))
NEGATIVE_FLAGS = frozenset(("0", "false"))
BASELINE_COLUMNS = (
    "site_id",
    "species_id",
    "wave",
    "survey_count",
    "expected_survey_species_keys",
    "detector_keys_present",
    "missing_detector_key_count",
    "conflicting_detector_key_count",
    "unknown_observation_key_count",
    "positive_reported_detection_count",
    "negative_reported_detection_count",
    "missing_reported_detection_count",
    "invalid_reported_detection_count",
    "valid_flag_count",
    "qualified_effort_flag_count",
    "unqualified_effort_flag_count",
    "qualified_effort_minutes",
    "qualified_effort_hours",
    "positive_flags_with_qualified_effort",
    "positive_flags_per_active_hour",
    "complete_observed_non_detection_history",
    "observation_signal",
    "mean_scheduled_minutes",
    "mean_active_minutes",
    "qualified_survey_effort_minutes",
    "qualified_effort_survey_count",
    "zero_active_minutes_survey_count",
    "negative_active_minutes_survey_count",
    "missing_active_minutes_survey_count",
    "invalid_active_minutes_survey_count",
    "mean_noise_index",
    "missing_noise_index_count",
    "invalid_noise_index_count",
    "mean_obstruction_index",
    "missing_obstruction_index_count",
    "invalid_obstruction_index_count",
    "mean_rain_index",
    "missing_rain_index_count",
    "invalid_rain_index_count",
    "observed_modalities",
    "region",
    "elevation_m",
    "initial_canopy",
    "initial_isolation",
    "audit_cost",
    "guild",
    "audio_suitability",
    "camera_suitability",
    "conservation_weight",
    "canopy_fraction",
    "fragmentation",
    "disturbance_index",
    "water_availability",
)


@dataclass
class OccupancyBaseline:
    """Contain the descriptive observation table and its audit diagnostics."""

    baseline: pd.DataFrame
    candidates: pd.DataFrame
    diagnostics: Dict[str, object]


def _is_missing(value: object) -> bool:
    """Recognize blank and explicit null-like CSV tokens without changing them."""
    return value is None or str(value).strip().upper() in MISSING_TOKENS


def _normalize_wave(value: object) -> str:
    """Trim and uppercase wave labels for grouping without changing identifiers."""
    if _is_missing(value):
        return ""
    return str(value).strip().upper()


def _coerce_text_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Copy a frame as text so exact source keys and spellings remain intact."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("{} must be a pandas DataFrame.".format(label))
    if frame.columns.duplicated().any():
        raise ValueError("{} has duplicate column names.".format(label))
    copied = frame.copy(deep=True).reset_index(drop=True)
    for column in copied.columns:
        copied[column] = copied[column].map(
            lambda value: "" if value is None or pd.isna(value) else str(value)
        )
    return copied


def _validate_schema(
    frame: pd.DataFrame, expected: Sequence[str], label: str
) -> None:
    """Fail on missing, extra, or reordered columns instead of guessing."""
    actual = tuple(frame.columns)
    if actual != tuple(expected):
        missing = sorted(set(expected).difference(actual))
        extra = sorted(set(actual).difference(expected))
        raise ValueError(
            "{} schema mismatch; missing={}, extra={}, expected_order={}"
            .format(label, missing, extra, actual != tuple(expected))
        )


def _read_csv(path: Path, expected: Sequence[str]) -> pd.DataFrame:
    """Read one non-reference input as text and validate its exact schema."""
    if not path.is_file():
        raise FileNotFoundError("Required input file does not exist: {}".format(path))
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        header = next(csv.reader(source), None)
    if header is None:
        raise ValueError("{} has no header row.".format(path.name))
    if len(set(header)) != len(header):
        raise ValueError("{} has duplicate column names.".format(path.name))
    frame = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        encoding="utf-8-sig",
    )
    frame = _coerce_text_frame(frame, path.name)
    _validate_schema(frame, expected, path.name)
    return frame


def _numeric_values(
    values: pd.Series,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return finite numbers and distinct missing and invalid masks."""
    missing = values.map(_is_missing)
    parsed = pd.to_numeric(values.mask(missing), errors="coerce").astype(float)
    finite = pd.Series(
        np.isfinite(parsed.to_numpy()), index=values.index, dtype=bool
    )
    invalid = (~missing) & (parsed.isna() | ~finite)
    return parsed.where(finite & ~invalid), missing, invalid


def _infer_types(frame: pd.DataFrame, dataset_name: str) -> Dict[str, str]:
    """Describe parseable value types without deriving biological rules."""
    numeric_columns = set(NUMERIC_COLUMNS[dataset_name])
    summary: Dict[str, str] = {}
    for column in frame.columns:
        if column not in numeric_columns:
            summary[column] = "text"
            continue
        numeric, missing, invalid = _numeric_values(frame[column])
        present_count = int((~missing).sum())
        valid_count = int(numeric.notna().sum())
        invalid_count = int(invalid.sum())
        if present_count == 0:
            result = "all values missing"
        elif valid_count == 0:
            result = "text or invalid numeric"
        elif invalid_count:
            result = "mixed numeric/text"
        elif (numeric.dropna() % 1 == 0).all():
            result = "integer-like numeric"
        else:
            result = "numeric"
        summary[column] = result
    return summary


def _deduplicate_by_key(
    frame: pd.DataFrame, key_columns: Sequence[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object], Set[Tuple[str, ...]]]:
    """Collapse exact repeats and exclude conflicting or incomplete key groups.

    The returned key table contains one row for every complete source key,
    including conflicting keys, so later coverage calculations can distinguish
    an absent detector row from a present but unusable duplicate group.
    """
    missing_key_mask = frame[list(key_columns)].apply(
        lambda column: column.map(_is_missing)
    ).any(axis=1)
    complete = frame.loc[~missing_key_mask]
    key_table = complete.loc[:, list(key_columns)].drop_duplicates().copy()
    retained_indices: List[int] = []
    exact_duplicate_groups = 0
    exact_duplicate_rows = 0
    conflicting_groups: Set[Tuple[str, ...]] = set()
    conflicting_rows = 0
    repeated_groups = 0

    for key, group in complete.groupby(
        list(key_columns), sort=False, dropna=False
    ):
        key_tuple = key if isinstance(key, tuple) else (key,)
        normalized_key = tuple(str(value) for value in key_tuple)
        if len(group) == 1:
            retained_indices.append(int(group.index[0]))
            continue
        repeated_groups += 1
        distinct_rows = group.drop_duplicates(subset=list(frame.columns))
        if len(distinct_rows) == 1:
            exact_duplicate_groups += 1
            exact_duplicate_rows += len(group) - 1
            retained_indices.append(int(group.index[0]))
        else:
            conflicting_groups.add(normalized_key)
            conflicting_rows += len(group)

    retained = frame.loc[sorted(retained_indices)].copy().reset_index(drop=True)
    stats: Dict[str, object] = {
        "source_rows": int(len(frame)),
        "incomplete_key_rows": int(missing_key_mask.sum()),
        "repeated_key_groups": int(repeated_groups),
        "exact_duplicate_groups": int(exact_duplicate_groups),
        "exact_duplicate_rows_removed": int(exact_duplicate_rows),
        "conflicting_duplicate_groups": int(len(conflicting_groups)),
        "conflicting_duplicate_rows_excluded": int(conflicting_rows),
        "unique_complete_keys": int(len(key_table)),
        "records_retained_for_analysis": int(len(retained)),
    }
    return retained, key_table, stats, conflicting_groups


def _prepare_surveys(
    frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object], Set[str]]:
    """Deduplicate survey records and attach wave and effort status fields."""
    retained, _, stats, conflicts = _deduplicate_by_key(frame, ("survey_id",))
    retained["__wave_key"] = retained["wave"].map(_normalize_wave)
    numeric, missing, invalid = _numeric_values(retained["active_minutes"])
    status = pd.Series("qualified", index=retained.index, dtype=object)
    status.loc[missing] = "missing"
    status.loc[invalid] = "invalid"
    status.loc[numeric.eq(0)] = "zero"
    status.loc[numeric.lt(0)] = "negative"
    retained["__active_minutes_numeric"] = numeric
    retained["__effort_status"] = status
    return retained, stats, {key[0] for key in conflicts}


def _prepare_detector_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Classify only explicit binary report flags; other fields are not outcomes."""
    result = frame.copy()
    values = result["reported_detection"]
    normalized = values.str.strip().str.lower()
    status = pd.Series("invalid", index=result.index, dtype=object)
    missing = values.map(_is_missing)
    status.loc[missing] = "missing"
    status.loc[normalized.isin(POSITIVE_FLAGS)] = "positive"
    status.loc[normalized.isin(NEGATIVE_FLAGS)] = "negative"
    result["__reported_status"] = status
    return result


def _numeric_group_values(
    frame: pd.DataFrame, column: str
) -> Tuple[float, int, int]:
    """Summarize one numeric covariate without imputing its missing values."""
    values, missing, invalid = _numeric_values(frame[column])
    observed = values.dropna()
    mean = float(observed.mean()) if not observed.empty else np.nan
    return mean, int(missing.sum()), int(invalid.sum())


def _site_wave_summaries(surveys: pd.DataFrame) -> pd.DataFrame:
    """Summarize unique surveys and covariates for each exact site-wave group."""
    eligible = surveys.loc[
        ~surveys["site_id"].map(_is_missing) & surveys["__wave_key"].ne("")
    ]
    rows: List[Dict[str, object]] = []
    for (site_id, wave), group in eligible.groupby(
        ["site_id", "__wave_key"], sort=False, dropna=False
    ):
        qualified = group.loc[group["__effort_status"] == "qualified"]
        row: Dict[str, object] = {
            "site_id": site_id,
            "wave": wave,
            "survey_count": int(group["survey_id"].nunique()),
            "qualified_survey_effort_minutes": float(
                qualified["__active_minutes_numeric"].sum()
            ),
            "qualified_effort_survey_count": int(len(qualified)),
            "zero_active_minutes_survey_count": int(
                (group["__effort_status"] == "zero").sum()
            ),
            "negative_active_minutes_survey_count": int(
                (group["__effort_status"] == "negative").sum()
            ),
            "missing_active_minutes_survey_count": int(
                (group["__effort_status"] == "missing").sum()
            ),
            "invalid_active_minutes_survey_count": int(
                (group["__effort_status"] == "invalid").sum()
            ),
            "mean_active_minutes": _numeric_group_values(
                group, "active_minutes"
            )[0],
            "mean_scheduled_minutes": _numeric_group_values(
                group, "scheduled_minutes"
            )[0],
            "observed_modalities": json.dumps(
                sorted(
                    {
                        str(value)
                        for value in group["modality"]
                        if not _is_missing(value)
                    }
                ),
                ensure_ascii=False,
            ),
        }
        for column in SURVEY_ENVIRONMENT_COLUMNS:
            mean, missing_count, invalid_count = _numeric_group_values(
                group, column
            )
            row["mean_{}".format(column)] = mean
            row["missing_{}_count".format(column)] = missing_count
            row["invalid_{}_count".format(column)] = invalid_count
        rows.append(row)
    return pd.DataFrame(rows)


def _map_detector_keys(
    keys: pd.DataFrame,
    surveys: pd.DataFrame,
    species_ids: Set[str],
) -> pd.DataFrame:
    """Attach exact survey metadata to detector keys and discard unmatched keys."""
    survey_columns = (
        "survey_id",
        "site_id",
        "__wave_key",
        "__active_minutes_numeric",
        "__effort_status",
    )
    mapped = keys.merge(
        surveys.loc[:, list(survey_columns)],
        on="survey_id",
        how="inner",
        validate="many_to_one",
    )
    mapped = mapped.rename(columns={"__wave_key": "wave"})
    return mapped.loc[
        mapped["species_id"].isin(species_ids)
        & ~mapped["site_id"].map(_is_missing)
        & mapped["wave"].ne("")
    ].copy()


def _flag_group_counts(
    mapped_flags: pd.DataFrame,
    group_columns: Sequence[str],
) -> pd.DataFrame:
    """Count explicit outcomes and effort-qualified flags per group."""
    columns = list(group_columns) + [
        "positive_reported_detection_count",
        "negative_reported_detection_count",
        "missing_reported_detection_count",
        "invalid_reported_detection_count",
        "qualified_effort_flag_count",
        "unqualified_effort_flag_count",
        "qualified_effort_minutes",
        "positive_flags_with_qualified_effort",
    ]
    if mapped_flags.empty:
        return pd.DataFrame(columns=columns)
    rows: List[Dict[str, object]] = []
    for key, group in mapped_flags.groupby(
        list(group_columns), sort=False, dropna=False
    ):
        values = key if isinstance(key, tuple) else (key,)
        row: Dict[str, object] = dict(zip(group_columns, values))
        status = group["__reported_status"]
        row["positive_reported_detection_count"] = int(
            (status == "positive").sum()
        )
        row["negative_reported_detection_count"] = int(
            (status == "negative").sum()
        )
        row["missing_reported_detection_count"] = int(
            (status == "missing").sum()
        )
        row["invalid_reported_detection_count"] = int(
            (status == "invalid").sum()
        )
        valid_flag = status.isin(("positive", "negative"))
        qualified = valid_flag & group["__effort_status"].eq("qualified")
        row["qualified_effort_flag_count"] = int(qualified.sum())
        row["unqualified_effort_flag_count"] = int(
            (valid_flag & ~group["__effort_status"].eq("qualified")).sum()
        )
        effort = group.loc[qualified, "__active_minutes_numeric"]
        row["qualified_effort_minutes"] = float(effort.sum())
        row["positive_flags_with_qualified_effort"] = int(
            (qualified & status.eq("positive")).sum()
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def _format_covariate_joins(
    expected: pd.DataFrame,
    habitats: pd.DataFrame,
    sites: pd.DataFrame,
    species: pd.DataFrame,
) -> pd.DataFrame:
    """Attach documented site, species, and site-wave covariates exactly."""
    result = expected.merge(
        sites,
        on="site_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_site"),
    )
    result = result.merge(
        species,
        on="species_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_species"),
    )
    habitat_columns = [
        "site_id",
        "__wave_key",
    ] + list(HABITAT_COVARIATE_COLUMNS)
    habitat = habitats.loc[:, habitat_columns].rename(
        columns={"__wave_key": "wave"}
    )
    return result.merge(
        habitat,
        on=["site_id", "wave"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_habitat"),
    )


def _make_baseline(
    surveys: pd.DataFrame,
    detector_rows: pd.DataFrame,
    detector_keys: pd.DataFrame,
    detector_conflicts: Set[Tuple[str, ...]],
    habitats: pd.DataFrame,
    sites: pd.DataFrame,
    species: pd.DataFrame,
) -> pd.DataFrame:
    """Build the full expected site-species-wave table without imputing absences."""
    species_catalog = species["species_id"].drop_duplicates().tolist()
    site_wave = _site_wave_summaries(surveys)
    if site_wave.empty or not species_catalog:
        return pd.DataFrame(columns=BASELINE_COLUMNS)

    expected = site_wave.assign(__join_key=1).merge(
        species.loc[:, ["species_id"]].assign(__join_key=1),
        on="__join_key",
        how="inner",
    )
    expected = expected.drop(columns="__join_key")
    expected = _format_covariate_joins(
        expected, habitats, sites, species.loc[:, list(SPECIES_COLUMNS)]
    )

    group_columns = ("site_id", "species_id", "wave")
    mapped_presence = _map_detector_keys(
        detector_keys, surveys, set(species_catalog)
    )
    mapped_presence["__is_conflict"] = mapped_presence.apply(
        lambda row: (
            str(row["survey_id"]), str(row["species_id"])
        ) in detector_conflicts,
        axis=1,
    )
    presence_counts = (
        mapped_presence.groupby(list(group_columns), sort=False, dropna=False)
        .agg(
            detector_keys_present=("survey_id", "nunique"),
            conflicting_detector_key_count=("__is_conflict", "sum"),
        )
        .reset_index()
    )

    mapped_flags = _map_detector_keys(
        detector_rows, surveys, set(species_catalog)
    )
    outcome_counts = _flag_group_counts(mapped_flags, group_columns)
    result = expected.merge(
        presence_counts,
        on=list(group_columns),
        how="left",
        validate="one_to_one",
    ).merge(
        outcome_counts,
        on=list(group_columns),
        how="left",
        validate="one_to_one",
    )

    count_columns = (
        "detector_keys_present",
        "conflicting_detector_key_count",
        "positive_reported_detection_count",
        "negative_reported_detection_count",
        "missing_reported_detection_count",
        "invalid_reported_detection_count",
        "qualified_effort_flag_count",
        "unqualified_effort_flag_count",
        "positive_flags_with_qualified_effort",
    )
    for column in count_columns:
        result[column] = (
            pd.to_numeric(result[column], errors="coerce")
            .fillna(0)
            .astype(int)
        )
    result["qualified_effort_minutes"] = result[
        "qualified_effort_minutes"
    ].where(result["qualified_effort_minutes"].notna(), 0.0)
    result["expected_survey_species_keys"] = result["survey_count"].astype(int)
    result["missing_detector_key_count"] = (
        result["expected_survey_species_keys"] - result["detector_keys_present"]
    ).clip(lower=0)
    result["valid_flag_count"] = (
        result["positive_reported_detection_count"]
        + result["negative_reported_detection_count"]
    )
    result["unknown_observation_key_count"] = (
        result["missing_detector_key_count"]
        + result["conflicting_detector_key_count"]
        + result["missing_reported_detection_count"]
        + result["invalid_reported_detection_count"]
        + result["unqualified_effort_flag_count"]
    )
    result["qualified_effort_hours"] = (
        result["qualified_effort_minutes"] / 60.0
    )
    qualified_hours = result["qualified_effort_hours"].where(
        result["qualified_effort_hours"] > 0
    )
    result["positive_flags_per_active_hour"] = (
        result["positive_flags_with_qualified_effort"] / qualified_hours
    )
    result["complete_observed_non_detection_history"] = (
        result["positive_reported_detection_count"].eq(0)
        & result["negative_reported_detection_count"].eq(
            result["expected_survey_species_keys"]
        )
        & result["detector_keys_present"].eq(
            result["expected_survey_species_keys"]
        )
        & result["conflicting_detector_key_count"].eq(0)
        & result["qualified_effort_flag_count"].eq(
            result["expected_survey_species_keys"]
        )
        & result["missing_reported_detection_count"].eq(0)
        & result["invalid_reported_detection_count"].eq(0)
    )
    result["observation_signal"] = "unknown_no_valid_detection_status"
    has_positive = result["positive_reported_detection_count"].gt(0)
    has_negative = result["negative_reported_detection_count"].gt(0)
    complete_negative = result["complete_observed_non_detection_history"]
    result.loc[has_positive, "observation_signal"] = (
        "positive_observation_recorded"
    )
    result.loc[has_negative & ~complete_negative, "observation_signal"] = (
        "no_positive_in_available_rows_unknowns_remain"
    )
    result.loc[complete_negative, "observation_signal"] = (
        "complete_observed_non_detection_history"
    )
    return result.loc[:, list(BASELINE_COLUMNS)].sort_values(
        ["site_id", "species_id", "wave"], kind="stable"
    ).reset_index(drop=True)


def _candidate_signals(baseline: pd.DataFrame) -> pd.DataFrame:
    """Select repeated, complete explicit non-detections for follow-up only."""
    candidates = baseline.loc[
        baseline["complete_observed_non_detection_history"].eq(True)
        & baseline["survey_count"].ge(2)
    ].copy()
    candidates.insert(
        0,
        "candidate_interpretation",
        "At least two distinct surveys show complete explicit non-detections "
        "with positive effort. Follow-up signal only; prior occupancy is "
        "unverified, not evidence of extinction or true absence.",
    )
    return candidates.reset_index(drop=True)


def _prepare_covariate_frames(
    habitat_frame: pd.DataFrame,
    site_frame: pd.DataFrame,
    species_frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Normalize join waves and safely exclude duplicate/conflicting metadata."""
    habitat, _, habitat_stats, _ = _deduplicate_by_key(
        habitat_frame, ("site_id", "wave")
    )
    habitat["__wave_key"] = habitat["wave"].map(_normalize_wave)
    habitat = habitat.loc[habitat["__wave_key"].ne("")].copy()
    sites, _, site_stats, _ = _deduplicate_by_key(site_frame, ("site_id",))
    species, _, species_stats, _ = _deduplicate_by_key(
        species_frame, ("species_id",)
    )
    for column in HABITAT_COVARIATE_COLUMNS:
        habitat[column], _, _ = _numeric_values(habitat[column])
    for column in NUMERIC_COLUMNS["sites.csv"]:
        sites[column], _, _ = _numeric_values(sites[column])
    for column in NUMERIC_COLUMNS["species.csv"]:
        species[column], _, _ = _numeric_values(species[column])
    return habitat, sites, species, {
        "habitat_by_wave.csv": habitat_stats,
        "sites.csv": site_stats,
        "species.csv": species_stats,
    }


def _source_coverage_diagnostics(
    survey_frame: pd.DataFrame,
    detector_frame: pd.DataFrame,
    species_frame: pd.DataFrame,
    surveys: pd.DataFrame,
    detector_keys: pd.DataFrame,
    detector_conflicts: Set[Tuple[str, ...]],
    detector_duplicate_stats: Mapping[str, object],
) -> Dict[str, object]:
    """Quantify exact survey-by-species key coverage and unmatched records."""
    survey_ids = {
        str(value)
        for value in survey_frame["survey_id"]
        if not _is_missing(value)
    }
    retained_survey_ids = set(surveys["survey_id"])
    species_ids = {
        str(value)
        for value in species_frame["species_id"]
        if not _is_missing(value)
    }
    complete_detector = detector_frame.loc[
        ~detector_frame[["survey_id", "species_id"]]
        .apply(lambda column: column.map(_is_missing))
        .any(axis=1)
    ]
    total_expected = len(retained_survey_ids) * len(species_ids)
    keys_inside_expected = detector_keys.loc[
        detector_keys["survey_id"].isin(retained_survey_ids)
        & detector_keys["species_id"].isin(species_ids)
    ]
    matched_unique_keys = int(len(keys_inside_expected))
    unmatched_survey_keys = int(
        len(
            detector_keys.loc[
                ~detector_keys["survey_id"].isin(survey_ids)
            ]
        )
    )
    keys_with_excluded_survey = int(
        len(
            detector_keys.loc[
                detector_keys["survey_id"].isin(survey_ids)
                & ~detector_keys["survey_id"].isin(retained_survey_ids)
            ]
        )
    )
    unknown_species_keys = int(
        len(detector_keys.loc[~detector_keys["species_id"].isin(species_ids)])
    )
    percent = (
        (100.0 * matched_unique_keys / total_expected)
        if total_expected
        else 0.0
    )
    expected_missing = max(total_expected - matched_unique_keys, 0)
    return {
        "unique_usable_survey_ids": int(len(retained_survey_ids)),
        "catalog_species_ids": int(len(species_ids)),
        "expected_cartesian_keys": int(total_expected),
        "unique_detector_keys_in_expected_cartesian": matched_unique_keys,
        "missing_expected_detector_keys": int(expected_missing),
        "observed_key_coverage_percent": float(percent),
        "unique_detector_key_groups": int(len(detector_keys)),
        "exact_duplicate_rows_removed": int(
            detector_duplicate_stats["exact_duplicate_rows_removed"]
        ),
        "conflicting_detector_key_groups": int(len(detector_conflicts)),
        "unique_keys_without_matching_source_survey": unmatched_survey_keys,
        "unique_keys_for_excluded_survey_records": keys_with_excluded_survey,
        "unique_keys_with_unlisted_species": unknown_species_keys,
        "rows_missing_detector_key_part": int(
            len(detector_frame) - len(complete_detector)
        ),
    }


def analyze_frames(
    survey_frame: pd.DataFrame,
    detector_frame: pd.DataFrame,
    habitat_frame: pd.DataFrame,
    site_frame: pd.DataFrame,
    species_frame: pd.DataFrame,
) -> OccupancyBaseline:
    """Create an observation-only baseline without accessing reference labels."""
    raw_frames = {
        "surveys.csv": _coerce_text_frame(survey_frame, "surveys.csv"),
        "detector_outputs.csv": _coerce_text_frame(
            detector_frame, "detector_outputs.csv"
        ),
        "habitat_by_wave.csv": _coerce_text_frame(
            habitat_frame, "habitat_by_wave.csv"
        ),
        "sites.csv": _coerce_text_frame(site_frame, "sites.csv"),
        "species.csv": _coerce_text_frame(species_frame, "species.csv"),
    }
    for dataset_name, frame in raw_frames.items():
        _validate_schema(frame, DATASET_COLUMNS[dataset_name], dataset_name)

    surveys, survey_duplicate_stats, excluded_survey_ids = _prepare_surveys(
        raw_frames["surveys.csv"]
    )
    detector_rows, detector_keys, detector_duplicate_stats, detector_conflicts = (
        _deduplicate_by_key(
            raw_frames["detector_outputs.csv"],
            ("survey_id", "species_id"),
        )
    )
    detector_rows = _prepare_detector_flags(detector_rows)
    habitats, sites, species, other_duplicate_stats = (
        _prepare_covariate_frames(
            raw_frames["habitat_by_wave.csv"],
            raw_frames["sites.csv"],
            raw_frames["species.csv"],
        )
    )
    baseline = _make_baseline(
        surveys,
        detector_rows,
        detector_keys,
        detector_conflicts,
        habitats,
        sites,
        species,
    )
    candidates = _candidate_signals(baseline)
    diagnostics: Dict[str, object] = {
        "analysis_mode": "descriptive_observation_baseline_only",
        "occupancy_model_fitted": False,
        "detection_probability_estimated": False,
        "occupancy_probability_estimated": False,
        "supervised_training_or_evaluation_performed": False,
        "reference_occupancy_opened_or_used": False,
        "blind_labels_read": False,
        "input_rows": {
            name: int(len(frame)) for name, frame in raw_frames.items()
        },
        "observed_types": {
            name: _infer_types(frame, name)
            for name, frame in raw_frames.items()
        },
        "duplicates": {
            "surveys.csv": survey_duplicate_stats,
            "detector_outputs.csv": detector_duplicate_stats,
            **other_duplicate_stats,
        },
        "detector_coverage": _source_coverage_diagnostics(
            raw_frames["surveys.csv"],
            raw_frames["detector_outputs.csv"],
            species,
            surveys,
            detector_keys,
            detector_conflicts,
            detector_duplicate_stats,
        ),
        "detector_reported_detection_status_counts": {
            status: int(
                detector_rows["__reported_status"].eq(status).sum()
            )
            for status in ("positive", "negative", "missing", "invalid")
        },
        "active_effort_status_counts": {
            status: int((surveys["__effort_status"] == status).sum())
            for status in ("qualified", "zero", "negative", "missing", "invalid")
        },
        "excluded_survey_ids_with_duplicate_conflicts": int(
            len(excluded_survey_ids)
        ),
        "site_species_wave_group_count": int(len(baseline)),
        "potential_follow_up_signal_count": int(len(candidates)),
    }
    return OccupancyBaseline(
        baseline=baseline,
        candidates=candidates,
        diagnostics=diagnostics,
    )


def _load_inputs(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Read only the five observation/covariate datasets needed for baseline."""
    return {
        name: _read_csv(Path(data_dir) / name, expected)
        for name, expected in DATASET_COLUMNS.items()
    }


def _write_diagnostics(path: Path, diagnostics: Mapping[str, object]) -> None:
    """Write JSON diagnostics without exposing or including reference labels."""
    path.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def render_report(result: OccupancyBaseline) -> str:
    """Explain the baseline, its evidence, and why probabilities are withheld."""
    diagnostics = result.diagnostics
    coverage = diagnostics["detector_coverage"]
    duplicate_stats = diagnostics["duplicates"]
    rows = [
        "# Occupancy analysis: provisional observation baseline",
        "",
        "## Model status",
        "",
        "This run is descriptive only. No occupancy model, detection model, "
        "occupancy probability, detection probability, training, validation, "
        "feature selection, tuning, or threshold selection was performed.",
        "",
        "`reference_occupancy.csv` is not opened or used by the module. The "
        "available project metadata does not identify CAL versus BLIND rows "
        "independently, so occupancy labels are excluded until a documented "
        "partition mapping is supplied. No occupancy label values are read.",
        "",
        "## Observation completeness",
        "",
        "- Unique usable survey IDs: {:,}; species in the catalog: {:,}; "
        "Cartesian survey-by-species key count: {:,}.".format(
            coverage["unique_usable_survey_ids"],
            coverage["catalog_species_ids"],
            coverage["expected_cartesian_keys"],
        ),
        "- Unique detector keys matching both source lists: {:,} ({:.3f}%); "
        "expected keys with no detector row: {:,}.".format(
            coverage["unique_detector_keys_in_expected_cartesian"],
            coverage["observed_key_coverage_percent"],
            coverage["missing_expected_detector_keys"],
        ),
        "- Missing detector keys remain unknown. They are never converted to "
        "negative detections, and no complete survey-by-species observation "
        "matrix is assumed.",
        "- Detector keys without a matching source survey: {:,}; keys tied to "
        "excluded conflicting survey IDs: {:,}; keys with species not in the "
        "catalog: {:,}.".format(
            coverage["unique_keys_without_matching_source_survey"],
            coverage["unique_keys_for_excluded_survey_records"],
            coverage["unique_keys_with_unlisted_species"],
        ),
        "",
        "## Observation and candidate interpretation",
        "",
        "- Only explicit `reported_detection` values `1`/`true` are positive "
        "and `0`/`false` are negative, following the existing sampling "
        "analysis convention. Blank/null-like values are missing; all other "
        "values are invalid. `model_score` and `event_count` do not define "
        "occupancy or candidate status.",
        "- The reported positive-flag rate is a descriptive count per "
        "qualified active hour, not a detection probability. It is calculated "
        "only from explicit binary flags with positive finite active effort.",
        "- Deduplicated survey effort statuses (qualified/zero/negative/"
        "missing/invalid): {}.".format(
            ", ".join(
                "{}={:,}".format(status, count)
                for status, count in diagnostics[
                    "active_effort_status_counts"
                ].items()
            )
        ),
        "- Candidate rows require at least two distinct surveys in a group, "
        "every key in the observed site-wave survey "
        "records crossed with the species catalog to have a detector row, an "
        "explicit negative flag, and positive finite active effort. This is a "
        "conservative follow-up screen relative to that observed Cartesian "
        "set, not evidence that every combination was scheduled.",
        "- The candidate file identifies repeated complete observed "
        "non-detection histories for follow-up only. The two-survey minimum "
        "means repeated observations, not a biological cutoff. It cannot "
        "establish prior occupancy, "
        "extinction, or true absence; those interpretations require "
        "independent occupancy evidence.",
        "- Other groups are labeled either `no_positive_in_available_rows_"
        "unknowns_remain` or `unknown_no_valid_detection_status` so missing "
        "keys, invalid flags, and missing flags remain distinct from explicit "
        "non-detections.",
        "- Survey and detector IDs are exact-match text. Wave labels are "
        "grouped by trimming whitespace and uppercasing only; source values "
        "are not changed and no unknown wave aliases are invented.",
        "- Exact duplicate rows are collapsed for counting. Conflicting "
        "duplicate keys are excluded from outcomes and counted as unknown. "
        "Environmental, habitat, site, and species values are summarized "
        "without imputation.",
        "- There is no train/test split in this baseline, so repeated surveys "
        "cannot leak across evaluation partitions. A future model must split "
        "by site (or a stricter site/species grouping) before evaluating "
        "repeated surveys.",
        "",
        "## Source and duplicate diagnostics",
        "",
        "| Dataset | Source rows | Exact duplicate groups | Extra exact rows removed | Conflicting groups excluded |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dataset_name in DATASET_COLUMNS:
        stats = duplicate_stats[dataset_name]
        rows.append(
            "| {} | {} | {} | {} | {} |".format(
                dataset_name,
                stats["source_rows"],
                stats["exact_duplicate_groups"],
                stats["exact_duplicate_rows_removed"],
                stats["conflicting_duplicate_groups"],
            )
        )
    rows.extend(
        [
            "",
            "## Observed column types",
            "",
        ]
    )
    for dataset_name, types in diagnostics["observed_types"].items():
        rows.append(
            "- `{}`: {}".format(
                dataset_name,
                "; ".join(
                    "{}: {}".format(column, type_name)
                    for column, type_name in types.items()
                ),
            )
        )
    rows.extend(
        [
            "",
            "## Covariates",
            "",
            "The site-species-wave table carries survey effort and means for "
            "scheduled/active minutes, noise, obstruction, rain, site "
            "elevation/canopy/isolation, habitat canopy/fragmentation/"
            "disturbance/water availability, and documented species "
            "suitability/conservation fields. Categorical region, guild, and "
            "observed modality values are retained. Missing or invalid "
            "covariates remain blank in summaries; no values are imputed.",
            "",
            "## Outputs",
            "",
            "- `site_species_wave_baseline.csv`: one row for each observed "
            "site-wave group crossed with the species catalog, including "
            "positive/negative/missing/invalid counts, missing-key counts, "
            "effort, covariates, and an interpretation status.",
            "- `potential_ghost_population_candidates.csv`: complete explicit "
            "non-detection histories that meet the conservative follow-up "
            "screen. These are not confirmed ghost populations.",
            "- `occupancy_analysis_diagnostics.json`: machine-readable schemas, "
            "key coverage, duplicate handling, and model-status flags.",
            "- `occupancy_analysis_report.md`: this explanation of scope and "
            "limitations.",
            "",
            "Potential follow-up signals in this run: {:,}.".format(
                diagnostics["potential_follow_up_signal_count"]
            ),
        ]
    )
    return "\n".join(rows) + "\n"


def run_analysis(data_dir: Path, output_dir: Path) -> OccupancyBaseline:
    """Analyze the five non-reference inputs and write four separate outputs."""
    source_dir = Path(data_dir).resolve()
    target_dir = Path(output_dir).resolve()
    if target_dir == source_dir or source_dir in target_dir.parents:
        raise ValueError("Output directory must be outside the input data directory.")
    inputs = _load_inputs(source_dir)
    result = analyze_frames(
        inputs["surveys.csv"],
        inputs["detector_outputs.csv"],
        inputs["habitat_by_wave.csv"],
        inputs["sites.csv"],
        inputs["species.csv"],
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    result.baseline.to_csv(
        target_dir / "site_species_wave_baseline.csv",
        index=False,
        na_rep="",
    )
    result.candidates.to_csv(
        target_dir / "potential_ghost_population_candidates.csv",
        index=False,
        na_rep="",
    )
    _write_diagnostics(
        target_dir / "occupancy_analysis_diagnostics.json",
        result.diagnostics,
    )
    (target_dir / "occupancy_analysis_report.md").write_text(
        render_report(result), encoding="utf-8"
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the baseline CLI with explicit input and optional output paths."""
    parser = argparse.ArgumentParser(
        description="Build a conservative ecological observation baseline."
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Folder containing the five non-reference ecological CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent
        / "outputs"
        / "occupancy_analysis",
        help="Separate output folder for baseline tables and report.",
    )
    arguments = parser.parse_args(argv)
    result = run_analysis(arguments.data_dir, arguments.output_dir)
    print(
        "Wrote descriptive baseline to {} ({} site-species-wave groups; {} "
        "follow-up signals).".format(
            arguments.output_dir,
            len(result.baseline),
            len(result.candidates),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
