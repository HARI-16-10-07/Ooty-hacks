"""Summarize survey effort and detector outputs without altering source data.

The analysis uses exact identifier matches and collapses only fully identical
duplicate records. Conflicting duplicate keys are reported and excluded from
metrics. Detection flags and event counts remain separate measures, and all
rates use qualified positive active minutes only.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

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
ENVIRONMENT_COLUMNS = ("noise_index", "obstruction_index", "rain_index")
SURVEY_NUMERIC_COLUMNS = (
    "replicate",
    "scheduled_minutes",
    "active_minutes",
    "noise_index",
    "obstruction_index",
    "rain_index",
)
DETECTOR_NUMERIC_COLUMNS = ("model_score", "event_count")
MISSING_TOKENS = frozenset(("", "NA", "N/A", "NULL", "NAN", "NONE"))
EFFORT_STATUSES = (
    "qualified",
    "zero",
    "negative",
    "missing",
    "invalid",
)
REPORTED_STATUSES = ("positive", "negative", "missing", "invalid")
EVENT_STATUSES = ("valid", "negative", "missing", "invalid")

GROUP_METRIC_COLUMNS = (
    "survey_count",
    "qualified_effort_survey_count",
    "qualified_active_monitoring_minutes",
    "qualified_active_monitoring_hours",
    "zero_active_minutes_survey_count",
    "negative_active_minutes_survey_count",
    "missing_active_minutes_survey_count",
    "invalid_active_minutes_survey_count",
    "surveys_with_detector_output_rows",
    "surveys_without_detector_output_rows",
    "matched_detector_key_count",
    "positive_reported_detection_keys",
    "negative_reported_detection_keys",
    "missing_reported_detection_keys",
    "invalid_reported_detection_keys",
    "valid_event_count_keys",
    "negative_event_count_keys",
    "missing_event_count_keys",
    "invalid_event_count_keys",
    "event_count_sum",
    "positive_keys_in_rate_numerator",
    "positive_flag_rate_survey_count",
    "positive_flag_rate_effort_minutes",
    "positive_flag_rate_effort_hours",
    "positive_flag_rate_per_active_hour",
    "event_count_in_rate_numerator",
    "event_count_rate_survey_count",
    "event_count_rate_effort_minutes",
    "event_count_rate_effort_hours",
    "event_count_rate_per_active_hour",
)


@dataclass
class SamplingAnalysis:
    """Hold the three tabular outputs and diagnostics used by the report."""

    wave_summary: pd.DataFrame
    species_wave_summary: pd.DataFrame
    environmental_analysis: pd.DataFrame
    metadata: Dict[str, object]


def _cell_to_text(value: object) -> str:
    """Keep scalar CSV values as text while representing null cells as blanks."""
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _is_missing(value: object) -> bool:
    """Recognize blank and explicit null-like CSV tokens without changing text."""
    return value is None or str(value).strip().upper() in MISSING_TOKENS


def _normalize_wave_label(value: object) -> str:
    """Trim and uppercase wave labels without mapping unknown categories."""
    if _is_missing(value):
        return ""
    return str(value).strip().upper()


def _coerce_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    """Copy input cells to text so keys and source spellings remain unchanged."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("{} must be a pandas DataFrame.".format(label))
    if frame.columns.duplicated().any():
        raise ValueError("{} has duplicate column names.".format(label))

    result = frame.copy(deep=True).reset_index(drop=True)
    for column in result.columns:
        result[column] = result[column].map(_cell_to_text)
    return result


def _validate_columns(
    frame: pd.DataFrame, required: Sequence[str], label: str
) -> None:
    """Reject missing required fields before analysis can silently omit data."""
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            "{} is missing required columns: {}".format(
                label, ", ".join(missing)
            )
        )


def _read_csv(path: Path, required: Sequence[str]) -> pd.DataFrame:
    """Read one CSV as text and validate its header without coercing null tokens."""
    if not path.is_file():
        raise FileNotFoundError("Required input file does not exist: {}".format(path))
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        header = next(csv.reader(source), None)
    if header is None:
        raise ValueError("{} is empty and has no header.".format(path.name))
    if len(set(header)) != len(header):
        raise ValueError("{} has duplicate column names.".format(path.name))

    frame = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        encoding="utf-8-sig",
    )
    frame = _coerce_frame(frame, path.name)
    _validate_columns(frame, required, path.name)
    return frame


def _numeric_values(
    values: pd.Series,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return finite numbers plus separate missing and invalid-value masks."""
    missing = values.map(_is_missing)
    parsed = pd.to_numeric(values.mask(missing), errors="coerce").astype(float)
    finite = pd.Series(
        np.isfinite(parsed.to_numpy()), index=values.index, dtype=bool
    )
    invalid = (~missing) & (parsed.isna() | ~finite)
    parsed = parsed.where(finite & ~invalid)
    return parsed, missing, invalid


def _infer_column_types(frame: pd.DataFrame) -> Dict[str, str]:
    """Describe observed value types without using them to invent domain rules."""
    types: Dict[str, str] = {}
    for column in frame.columns:
        values = frame[column]
        present = values.loc[~values.map(_is_missing)]
        if present.empty:
            types[column] = "all values missing"
            continue

        parsed = pd.to_numeric(present, errors="coerce")
        parseable = parsed.notna()
        finite = pd.Series(
            np.isfinite(parsed.to_numpy(dtype=float, na_value=np.nan)),
            index=parsed.index,
        )
        if not parseable.any():
            types[column] = "text"
        elif parseable.all() and finite.all():
            types[column] = (
                "integer-like numeric"
                if (parsed % 1 == 0).all()
                else "numeric"
            )
        elif parseable.all():
            types[column] = "numeric with non-finite values"
        else:
            types[column] = "mixed numeric/text"
    return types


def _validate_numeric_columns(
    frame: pd.DataFrame, columns: Sequence[str]
) -> Dict[str, Dict[str, int]]:
    """Count parseable, missing, and malformed values in expected numeric fields."""
    validation: Dict[str, Dict[str, int]] = {}
    for column in columns:
        _, missing, invalid = _numeric_values(frame[column])
        validation[column] = {
            "nonmissing_values": int((~missing).sum()),
            "missing_values": int(missing.sum()),
            "invalid_or_nonfinite_values": int(invalid.sum()),
        }
    return validation


def _deduplicate_by_key(
    frame: pd.DataFrame, key_columns: Sequence[str]
) -> Tuple[pd.DataFrame, Dict[str, object], Set[Tuple[str, ...]]]:
    """Collapse exact repeats and exclude every conflicting or incomplete key."""
    missing_key_mask = frame[list(key_columns)].apply(
        lambda column: column.map(_is_missing)
    ).any(axis=1)
    eligible = frame.loc[~missing_key_mask]

    kept_indices: List[int] = []
    duplicate_groups = 0
    exact_duplicate_groups = 0
    exact_duplicate_rows_removed = 0
    conflicting_groups: List[Tuple[str, ...]] = []
    conflicting_rows_excluded = 0

    for key, group in eligible.groupby(
        list(key_columns), sort=False, dropna=False
    ):
        key_tuple = key if isinstance(key, tuple) else (key,)
        key_tuple = tuple(str(value) for value in key_tuple)
        if len(group) == 1:
            kept_indices.append(int(group.index[0]))
            continue

        duplicate_groups += 1
        distinct_rows = group.drop_duplicates(subset=list(frame.columns))
        if len(distinct_rows) == 1:
            exact_duplicate_groups += 1
            exact_duplicate_rows_removed += len(group) - 1
            kept_indices.append(int(group.index[0]))
        else:
            conflicting_groups.append(key_tuple)
            conflicting_rows_excluded += len(group)

    kept = frame.loc[sorted(kept_indices)].copy().reset_index(drop=True)
    stats: Dict[str, object] = {
        "source_rows": len(frame),
        "incomplete_key_rows": int(missing_key_mask.sum()),
        "duplicate_key_groups": duplicate_groups,
        "exact_duplicate_groups": exact_duplicate_groups,
        "exact_duplicate_rows_removed": exact_duplicate_rows_removed,
        "conflicting_duplicate_groups": len(conflicting_groups),
        "conflicting_duplicate_rows_excluded": conflicting_rows_excluded,
        "metric_records_retained": len(kept),
    }
    return kept, stats, set(conflicting_groups)


def _effort_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach effort status and a numeric denominator without repairing values."""
    result = frame.copy()
    numeric, missing, invalid = _numeric_values(result["active_minutes"])
    status = pd.Series("qualified", index=result.index, dtype=object)
    status.loc[missing] = "missing"
    status.loc[invalid] = "invalid"
    status.loc[numeric.eq(0)] = "zero"
    status.loc[numeric.lt(0)] = "negative"
    result["__active_minutes_numeric"] = numeric
    result["__effort_status"] = status
    return result


def _detector_status_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Classify detection flags and event counts using the approved meanings."""
    result = frame.copy()
    flag_values = result["reported_detection"]
    flag_missing = flag_values.map(_is_missing)
    flag_normalized = flag_values.str.strip().str.lower()
    flag_status = pd.Series("invalid", index=result.index, dtype=object)
    flag_status.loc[flag_missing] = "missing"
    flag_status.loc[flag_normalized.isin(("1", "true"))] = "positive"
    flag_status.loc[flag_normalized.isin(("0", "false"))] = "negative"
    result["__reported_status"] = flag_status

    numeric, count_missing, _ = _numeric_values(
        result["event_count"]
    )
    fractional = numeric.notna() & (numeric % 1 != 0)
    count_status = pd.Series("invalid", index=result.index, dtype=object)
    count_status.loc[count_missing] = "missing"
    count_status.loc[numeric.lt(0)] = "negative"
    count_status.loc[numeric.ge(0) & fractional] = "invalid"
    count_status.loc[numeric.ge(0) & ~fractional & numeric.notna()] = "valid"
    result["__event_count_numeric"] = numeric.where(
        ~fractional & numeric.ge(0)
    )
    result["__event_status"] = count_status
    return result


def _status_counts(
    values: pd.Series, expected: Sequence[str], prefix: str
) -> Dict[str, int]:
    """Return stable zero-inclusive status counts for any reported category."""
    counts = values.value_counts()
    return {
        "{}_{}_count".format(prefix, status): int(counts.get(status, 0))
        for status in expected
    }


def _detector_group_counts(detectors: pd.DataFrame) -> Dict[str, object]:
    """Count detector statuses and sum only valid nonnegative event counts."""
    result: Dict[str, object] = {
        "matched_detector_key_count": len(detectors),
    }
    reported_counts = detectors["__reported_status"].value_counts()
    result.update(
        {
            "positive_reported_detection_keys": int(
                reported_counts.get("positive", 0)
            ),
            "negative_reported_detection_keys": int(
                reported_counts.get("negative", 0)
            ),
            "missing_reported_detection_keys": int(
                reported_counts.get("missing", 0)
            ),
            "invalid_reported_detection_keys": int(
                reported_counts.get("invalid", 0)
            ),
        }
    )
    event_counts = detectors["__event_status"].value_counts()
    result.update(
        {
            "valid_event_count_keys": int(event_counts.get("valid", 0)),
            "negative_event_count_keys": int(event_counts.get("negative", 0)),
            "missing_event_count_keys": int(event_counts.get("missing", 0)),
            "invalid_event_count_keys": int(event_counts.get("invalid", 0)),
        }
    )
    valid_events = detectors.loc[
        detectors["__event_status"] == "valid", "__event_count_numeric"
    ]
    result["event_count_sum"] = (
        float(valid_events.sum()) if not valid_events.empty else np.nan
    )
    return result


def _group_metrics(
    surveys: pd.DataFrame,
    detectors: pd.DataFrame,
    source_detector_ids: Set[str],
) -> Dict[str, object]:
    """Summarize a survey group and calculate rates from qualified effort only."""
    qualified_effort = surveys.loc[
        surveys["__effort_status"] == "qualified",
        "__active_minutes_numeric",
    ]
    qualified_minutes = float(qualified_effort.sum())
    result: Dict[str, object] = {
        "survey_count": len(surveys),
        "qualified_effort_survey_count": int(
            (surveys["__effort_status"] == "qualified").sum()
        ),
        "qualified_active_monitoring_minutes": qualified_minutes,
        "qualified_active_monitoring_hours": qualified_minutes / 60.0,
    }
    effort_labels = {
        "zero": "zero_active_minutes_survey_count",
        "negative": "negative_active_minutes_survey_count",
        "missing": "missing_active_minutes_survey_count",
        "invalid": "invalid_active_minutes_survey_count",
    }
    for status, column in effort_labels.items():
        result[column] = int((surveys["__effort_status"] == status).sum())

    survey_ids_with_any_detector_rows = set(source_detector_ids)
    result["surveys_with_detector_output_rows"] = int(
        surveys["survey_id"].isin(survey_ids_with_any_detector_rows).sum()
    )
    result["surveys_without_detector_output_rows"] = (
        len(surveys) - result["surveys_with_detector_output_rows"]
    )
    result.update(_detector_group_counts(detectors))

    per_survey: Dict[str, Dict[str, float]] = {}
    if not detectors.empty:
        for survey_id, rows in detectors.groupby("survey_id", sort=False):
            reported = rows["__reported_status"]
            events = rows["__event_status"]
            valid_event_values = rows.loc[
                events == "valid", "__event_count_numeric"
            ]
            per_survey[str(survey_id)] = {
                "positive": float((reported == "positive").sum()),
                "valid_reported": float(
                    reported.isin(("positive", "negative")).sum()
                ),
                "valid_event_keys": float((events == "valid").sum()),
                "event_sum": (
                    float(valid_event_values.sum())
                    if not valid_event_values.empty
                    else 0.0
                ),
            }

    positive_numerator = 0.0
    positive_effort = 0.0
    positive_survey_count = 0
    event_numerator = 0.0
    event_effort = 0.0
    event_survey_count = 0
    for _, survey in surveys.iterrows():
        survey_id = str(survey["survey_id"])
        if survey["__effort_status"] != "qualified":
            continue
        measure = per_survey.get(survey_id)
        if measure is None:
            continue
        effort = float(survey["__active_minutes_numeric"])
        if measure["valid_reported"] > 0:
            positive_numerator += measure["positive"]
            positive_effort += effort
            positive_survey_count += 1
        if measure["valid_event_keys"] > 0:
            event_numerator += measure["event_sum"]
            event_effort += effort
            event_survey_count += 1
    positive_effort_hours = positive_effort / 60.0
    event_effort_hours = event_effort / 60.0

    result.update(
        {
            "positive_keys_in_rate_numerator": int(positive_numerator),
            "positive_flag_rate_survey_count": positive_survey_count,
            "positive_flag_rate_effort_minutes": (
                positive_effort if positive_survey_count else np.nan
            ),
            "positive_flag_rate_effort_hours": (
                positive_effort_hours if positive_survey_count else np.nan
            ),
            "positive_flag_rate_per_active_hour": (
                positive_numerator / positive_effort_hours
                if positive_effort_hours > 0
                else np.nan
            ),
            "event_count_in_rate_numerator": (
                int(event_numerator) if event_survey_count else np.nan
            ),
            "event_count_rate_survey_count": event_survey_count,
            "event_count_rate_effort_minutes": (
                event_effort if event_survey_count else np.nan
            ),
            "event_count_rate_effort_hours": (
                event_effort_hours if event_survey_count else np.nan
            ),
            "event_count_rate_per_active_hour": (
                event_numerator / event_effort_hours
                if event_effort_hours > 0
                else np.nan
            ),
        }
    )
    return result


def _wave_summary(
    surveys: pd.DataFrame,
    detectors: pd.DataFrame,
    source_detector_ids: Set[str],
) -> pd.DataFrame:
    """Build wave-level metrics using the normalized internal wave key."""
    rows: List[Dict[str, object]] = []
    eligible_surveys = surveys.loc[surveys["__wave_key"] != ""]
    for wave in eligible_surveys["__wave_key"].drop_duplicates().tolist():
        survey_group = eligible_surveys.loc[
            eligible_surveys["__wave_key"] == wave
        ]
        detector_group = detectors.loc[detectors["__wave_key"] == wave]
        row: Dict[str, object] = {"wave": wave}
        row.update(
            _group_metrics(survey_group, detector_group, source_detector_ids)
        )
        rows.append(row)
    return pd.DataFrame(rows, columns=("wave",) + GROUP_METRIC_COLUMNS)


def _species_wave_summary(
    surveys: pd.DataFrame,
    detectors: pd.DataFrame,
    source_detector_ids: Set[str],
) -> pd.DataFrame:
    """Build exact species-by-normalized-wave metrics without absent combinations."""
    rows: List[Dict[str, object]] = []
    if detectors.empty:
        return pd.DataFrame(
            rows, columns=("species_id", "wave") + GROUP_METRIC_COLUMNS
        )

    for (species_id, wave), detector_group in detectors.groupby(
        ["species_id", "__wave_key"], sort=False, dropna=False
    ):
        survey_ids = set(detector_group["survey_id"])
        survey_group = surveys.loc[surveys["survey_id"].isin(survey_ids)]
        row: Dict[str, object] = {
            "species_id": species_id,
            "wave": wave,
        }
        row.update(
            _group_metrics(survey_group, detector_group, source_detector_ids)
        )
        rows.append(row)
    return pd.DataFrame(
        rows, columns=("species_id", "wave") + GROUP_METRIC_COLUMNS
    )


def _per_survey_detector_metrics(
    detectors: pd.DataFrame,
) -> pd.DataFrame:
    """Create survey-level outcomes while preserving missing and invalid states."""
    columns = (
        "survey_id",
        "detector_key_count",
        "positive_reported_detection_keys",
        "valid_reported_detection_keys",
        "negative_reported_detection_keys",
        "missing_reported_detection_keys",
        "invalid_reported_detection_keys",
        "valid_event_count_keys",
        "event_count_sum",
        "negative_event_count_keys",
        "missing_event_count_keys",
        "invalid_event_count_keys",
    )
    rows: List[Dict[str, object]] = []
    if detectors.empty:
        return pd.DataFrame(rows, columns=columns)

    for survey_id, group in detectors.groupby("survey_id", sort=False):
        reported = group["__reported_status"]
        events = group["__event_status"]
        valid_event_values = group.loc[
            events == "valid", "__event_count_numeric"
        ]
        rows.append(
            {
                "survey_id": survey_id,
                "detector_key_count": len(group),
                "positive_reported_detection_keys": int(
                    (reported == "positive").sum()
                ),
                "valid_reported_detection_keys": int(
                    reported.isin(("positive", "negative")).sum()
                ),
                "negative_reported_detection_keys": int(
                    (reported == "negative").sum()
                ),
                "missing_reported_detection_keys": int(
                    (reported == "missing").sum()
                ),
                "invalid_reported_detection_keys": int(
                    (reported == "invalid").sum()
                ),
                "valid_event_count_keys": int((events == "valid").sum()),
                "event_count_sum": (
                    float(valid_event_values.sum())
                    if not valid_event_values.empty
                    else np.nan
                ),
                "negative_event_count_keys": int(
                    (events == "negative").sum()
                ),
                "missing_event_count_keys": int(
                    (events == "missing").sum()
                ),
                "invalid_event_count_keys": int(
                    (events == "invalid").sum()
                ),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _correlation(left: pd.Series, right: pd.Series) -> float:
    """Return Pearson correlation only when at least two nonconstant pairs exist."""
    pairs = pd.concat(
        [pd.to_numeric(left, errors="coerce"), pd.to_numeric(right, errors="coerce")],
        axis=1,
    ).dropna()
    if len(pairs) < 2 or pairs.iloc[:, 0].nunique() < 2 or pairs.iloc[:, 1].nunique() < 2:
        return np.nan
    return float(pairs.iloc[:, 0].corr(pairs.iloc[:, 1], method="pearson"))


def _environmental_analysis(
    surveys: pd.DataFrame,
    detectors: pd.DataFrame,
    source_detector_ids: Set[str],
) -> pd.DataFrame:
    """Summarize environmental fields and descriptive rate correlations."""
    outcomes = _per_survey_detector_metrics(detectors)
    merged = surveys.merge(
        outcomes, on="survey_id", how="left", validate="one_to_one"
    )
    count_columns = (
        "detector_key_count",
        "positive_reported_detection_keys",
        "valid_reported_detection_keys",
        "negative_reported_detection_keys",
        "missing_reported_detection_keys",
        "invalid_reported_detection_keys",
        "valid_event_count_keys",
        "negative_event_count_keys",
        "missing_event_count_keys",
        "invalid_event_count_keys",
    )
    for column in count_columns:
        merged[column] = merged[column].fillna(0).astype(int)
    merged["__has_detector_rows"] = merged["survey_id"].isin(
        source_detector_ids
    )
    merged["__positive_rate_per_hour"] = np.nan
    positive_eligible = (
        merged["__effort_status"].eq("qualified")
        & merged["valid_reported_detection_keys"].gt(0)
    )
    merged.loc[positive_eligible, "__positive_rate_per_hour"] = (
        60.0
        * merged.loc[
            positive_eligible, "positive_reported_detection_keys"
        ].astype(float)
        / merged.loc[positive_eligible, "__active_minutes_numeric"]
    )

    merged["__event_rate_per_hour"] = np.nan
    event_eligible = (
        merged["__effort_status"].eq("qualified")
        & merged["valid_event_count_keys"].gt(0)
    )
    merged.loc[event_eligible, "__event_rate_per_hour"] = (
        60.0
        * merged.loc[event_eligible, "event_count_sum"]
        / merged.loc[event_eligible, "__active_minutes_numeric"]
    )

    rows: List[Dict[str, object]] = []
    scopes: List[Tuple[str, Optional[str], pd.DataFrame]] = [
        ("overall", None, merged)
    ]
    valid_wave_rows = merged.loc[merged["__wave_key"] != ""]
    for wave in valid_wave_rows["__wave_key"].drop_duplicates().tolist():
        scopes.append(
            (
                "wave",
                wave,
                valid_wave_rows.loc[valid_wave_rows["__wave_key"] == wave],
            )
        )

    for scope, wave, scope_frame in scopes:
        for variable in ENVIRONMENT_COLUMNS:
            numeric, missing, invalid = _numeric_values(
                scope_frame[variable]
            )
            valid_values = numeric.dropna()
            positive_pairs = valid_values.index.intersection(
                scope_frame.index[
                    scope_frame["__positive_rate_per_hour"].notna()
                ]
            )
            event_pairs = valid_values.index.intersection(
                scope_frame.index[scope_frame["__event_rate_per_hour"].notna()]
            )
            row: Dict[str, object] = {
                "scope": scope,
                "wave": "" if wave is None else wave,
                "environmental_variable": variable,
                "survey_count": len(scope_frame),
                "valid_environment_value_survey_count": len(valid_values),
                "missing_environment_value_survey_count": int(missing.sum()),
                "invalid_environment_value_survey_count": int(invalid.sum()),
                "surveys_without_detector_output_rows": int(
                    (~scope_frame["__has_detector_rows"]).sum()
                ),
                "mean_environment_value": (
                    float(valid_values.mean()) if not valid_values.empty else np.nan
                ),
                "min_environment_value": (
                    float(valid_values.min()) if not valid_values.empty else np.nan
                ),
                "max_environment_value": (
                    float(valid_values.max()) if not valid_values.empty else np.nan
                ),
                "positive_flag_rate_pair_count": len(positive_pairs),
                "pearson_r_environment_vs_positive_flag_rate_per_active_hour": (
                    _correlation(
                        numeric.loc[positive_pairs],
                        scope_frame.loc[
                            positive_pairs, "__positive_rate_per_hour"
                        ],
                    )
                ),
                "event_count_rate_pair_count": len(event_pairs),
                "pearson_r_environment_vs_event_count_rate_per_active_hour": (
                    _correlation(
                        numeric.loc[event_pairs],
                        scope_frame.loc[
                            event_pairs, "__event_rate_per_hour"
                        ],
                    )
                ),
            }
            rows.append(row)

    return pd.DataFrame(rows)


def analyze_frames(
    survey_frame: pd.DataFrame, detector_frame: pd.DataFrame
) -> SamplingAnalysis:
    """Analyze provided frames with exact keys and return output tables in memory."""
    surveys = _coerce_frame(survey_frame, "surveys.csv")
    detectors = _coerce_frame(detector_frame, "detector_outputs.csv")
    _validate_columns(surveys, SURVEY_COLUMNS, "surveys.csv")
    _validate_columns(detectors, DETECTOR_COLUMNS, "detector_outputs.csv")

    survey_types = _infer_column_types(surveys)
    detector_types = _infer_column_types(detectors)
    original_wave_counts = surveys["wave"].value_counts(dropna=False).to_dict()
    wave_label_mapping = [
        {
            "original_label": label,
            "normalized_label": _normalize_wave_label(label),
            "source_row_count": int(count),
        }
        for label, count in sorted(original_wave_counts.items())
    ]
    numeric_type_validation = {
        "surveys.csv": _validate_numeric_columns(
            surveys, SURVEY_NUMERIC_COLUMNS
        ),
        "detector_outputs.csv": _validate_numeric_columns(
            detectors, DETECTOR_NUMERIC_COLUMNS
        ),
    }
    source_survey_ids = {
        value for value in surveys["survey_id"] if not _is_missing(value)
    }
    source_detector_ids = {
        value for value in detectors["survey_id"] if not _is_missing(value)
    }

    survey_metrics, survey_duplicates, conflicting_survey_keys = (
        _deduplicate_by_key(surveys, ("survey_id",))
    )
    detector_metrics, detector_duplicates, _ = _deduplicate_by_key(
        detectors, ("survey_id", "species_id")
    )
    survey_metrics = _effort_fields(survey_metrics)
    survey_metrics["__wave_key"] = survey_metrics["wave"].map(
        _normalize_wave_label
    )
    detector_metrics = _detector_status_fields(detector_metrics)

    survey_ids_with_conflicts = {
        key[0] for key in conflicting_survey_keys if key
    }
    detector_for_conflicting_surveys = detector_metrics.loc[
        detector_metrics["survey_id"].isin(survey_ids_with_conflicts)
    ]
    detector_for_missing_survey = detector_metrics.loc[
        ~detector_metrics["survey_id"].isin(source_survey_ids)
    ]

    survey_join_columns = (
        "survey_id",
        "wave",
        "__wave_key",
        "__active_minutes_numeric",
        "__effort_status",
    ) + ENVIRONMENT_COLUMNS
    matched = detector_metrics.merge(
        survey_metrics[list(survey_join_columns)],
        on="survey_id",
        how="inner",
        validate="many_to_one",
    )
    matched_wave = matched.loc[matched["__wave_key"] != ""]
    eligible_wave_surveys = survey_metrics.loc[
        survey_metrics["__wave_key"] != ""
    ]

    wave_summary = _wave_summary(
        eligible_wave_surveys, matched_wave, source_detector_ids
    )
    species_wave_summary = _species_wave_summary(
        eligible_wave_surveys, matched_wave, source_detector_ids
    )
    environmental_analysis = _environmental_analysis(
        survey_metrics, matched, source_detector_ids
    )
    global_metrics = _group_metrics(
        survey_metrics, matched, source_detector_ids
    )

    raw_detector_key_complete = ~detectors[
        ["survey_id", "species_id"]
    ].apply(lambda column: column.map(_is_missing)).any(axis=1)
    raw_unmatched_mask = raw_detector_key_complete & ~detectors[
        "survey_id"
    ].isin(source_survey_ids)
    no_match_ids = sorted(
        set(
            detectors.loc[raw_unmatched_mask, "survey_id"].tolist()
        )
    )
    linkage: Dict[str, object] = {
        "raw_detector_rows": len(detectors),
        "raw_rows_missing_key": int((~raw_detector_key_complete).sum()),
        "raw_rows_without_matching_survey_record": int(raw_unmatched_mask.sum()),
        "unique_detector_keys_without_matching_survey_record": len(
            detector_for_missing_survey
        ),
        "distinct_unmatched_survey_ids": len(no_match_ids),
        "unmatched_survey_id_examples": no_match_ids[:10],
        "unique_detector_keys_matched_to_valid_survey": len(matched),
        "unique_detector_keys_for_conflicting_survey_ids": len(
            detector_for_conflicting_surveys
        ),
        "unique_detector_keys_matched_to_missing_wave": int(
            matched["wave"].map(_is_missing).sum()
        ),
        "survey_records_missing_wave_after_duplicate_handling": int(
            survey_metrics["wave"].map(_is_missing).sum()
        ),
    }
    key_missingness = {
        "survey_rows_missing_survey_id": int(
            surveys["survey_id"].map(_is_missing).sum()
        ),
        "detector_rows_missing_survey_id": int(
            detectors["survey_id"].map(_is_missing).sum()
        ),
        "detector_rows_missing_species_id": int(
            detectors["species_id"].map(_is_missing).sum()
        ),
        "survey_rows_missing_wave": int(surveys["wave"].map(_is_missing).sum()),
    }
    effort_status_counts = _status_counts(
        survey_metrics["__effort_status"], EFFORT_STATUSES, "active_minutes"
    )
    reported_status_counts = _status_counts(
        matched["__reported_status"],
        REPORTED_STATUSES,
        "reported_detection",
    )
    event_status_counts = _status_counts(
        matched["__event_status"], EVENT_STATUSES, "event_count"
    )
    metadata: Dict[str, object] = {
        "survey_source_rows": len(surveys),
        "detector_source_rows": len(detectors),
        "survey_column_types": survey_types,
        "detector_column_types": detector_types,
        "wave_label_mapping": wave_label_mapping,
        "numeric_type_validation": numeric_type_validation,
        "survey_duplicates": survey_duplicates,
        "detector_duplicates": detector_duplicates,
        "key_missingness": key_missingness,
        "linkage": linkage,
        "active_minutes_status_counts": effort_status_counts,
        "reported_detection_status_counts": reported_status_counts,
        "event_count_status_counts": event_status_counts,
        "global_metrics": global_metrics,
    }
    return SamplingAnalysis(
        wave_summary=wave_summary,
        species_wave_summary=species_wave_summary,
        environmental_analysis=environmental_analysis,
        metadata=metadata,
    )


def _markdown_table(
    frame: pd.DataFrame, columns: Sequence[str]
) -> str:
    """Format selected DataFrame columns as a compact Markdown table."""
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, separator]
    for _, row in frame.loc[:, list(columns)].iterrows():
        cells = []
        for value in row.tolist():
            if pd.isna(value):
                cell = ""
            else:
                cell = str(value).replace("|", "\\|").replace("\n", " ")
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(result: SamplingAnalysis) -> str:
    """Explain analysis rules, source diagnostics, and actual grouped findings."""
    metadata = result.metadata
    survey_duplicates = metadata["survey_duplicates"]
    detector_duplicates = metadata["detector_duplicates"]
    linkage = metadata["linkage"]
    metrics = metadata["global_metrics"]

    wave_columns = (
        "wave",
        "survey_count",
        "qualified_active_monitoring_minutes",
        "qualified_active_monitoring_hours",
        "matched_detector_key_count",
        "positive_reported_detection_keys",
        "negative_reported_detection_keys",
        "missing_reported_detection_keys",
        "invalid_reported_detection_keys",
        "event_count_sum",
        "positive_flag_rate_per_active_hour",
        "event_count_rate_per_active_hour",
    )
    overall_environment = result.environmental_analysis.loc[
        result.environmental_analysis["scope"] == "overall"
    ]
    wave_mapping = pd.DataFrame(
        metadata["wave_label_mapping"],
        columns=("original_label", "normalized_label", "source_row_count"),
    )
    wave_mapping["original_label"] = wave_mapping["original_label"].map(
        lambda value: "`{}`".format(json.dumps(value, ensure_ascii=False))
    )
    wave_mapping = wave_mapping.rename(
        columns={
            "original_label": "original label (JSON-quoted)",
            "normalized_label": "normalized label",
            "source_row_count": "source rows",
        }
    )
    environment_columns = (
        "environmental_variable",
        "valid_environment_value_survey_count",
        "mean_environment_value",
        "pearson_r_environment_vs_positive_flag_rate_per_active_hour",
        "pearson_r_environment_vs_event_count_rate_per_active_hour",
    )

    survey_types = ", ".join(
        "{}: {}".format(column, value)
        for column, value in metadata["survey_column_types"].items()
    )
    detector_types = ", ".join(
        "{}: {}".format(column, value)
        for column, value in metadata["detector_column_types"].items()
    )
    numeric_validation = []
    for dataset_name, fields in metadata["numeric_type_validation"].items():
        invalid_fields = [
            "{}={:,}".format(column, counts["invalid_or_nonfinite_values"])
            for column, counts in fields.items()
            if counts["invalid_or_nonfinite_values"]
        ]
        numeric_validation.append(
            "{}: {}".format(
                dataset_name,
                ", ".join(invalid_fields) if invalid_fields else "no parse failures",
            )
        )
    positive_count = metrics["positive_reported_detection_keys"]
    event_sum = metrics["event_count_sum"]
    event_sum_text = (
        "unavailable"
        if pd.isna(event_sum)
        else "{:g}".format(float(event_sum))
    )
    positive_rate = metrics["positive_flag_rate_per_active_hour"]
    event_rate = metrics["event_count_rate_per_active_hour"]
    positive_rate_text = (
        "unavailable"
        if pd.isna(positive_rate)
        else "{:g}".format(float(positive_rate))
    )
    event_rate_text = (
        "unavailable"
        if pd.isna(event_rate)
        else "{:g}".format(float(event_rate))
    )

    lines = [
        "# Sampling analysis report",
        "",
        "## Scope and interpretation",
        "",
        "- Read only `surveys.csv` and `detector_outputs.csv`; no reference occupancy data was read.",
        "- Required columns were validated. Observed value types are described below; numeric values are parsed for analysis without modifying source files.",
        "- Survey joins use exact `survey_id` text. Identifiers are not trimmed or otherwise normalized.",
        "- Wave categories are grouped by trimming surrounding whitespace and uppercasing only. Unknown labels keep that transformed spelling; no semantic mappings or aliases are applied. Original source `wave` values remain unchanged. Species IDs remain exact.",
        "- Only fully identical duplicate rows are collapsed. Conflicting duplicate-key groups are excluded from metrics and reported; no conflicting values are selected or aggregated.",
        "- `reported_detection` values `1` and `true` count as positive; `0` and `false` count as negative. Other values are classified as missing or invalid.",
        "- `event_count` is kept separate. Only finite nonnegative integer values are summed; negative, missing, and invalid values are excluded and counted.",
        "- Qualified active monitoring minutes are summed from positive finite `active_minutes` and converted to hours by dividing by 60. Each rate is its separate count divided by measure-qualified active hours; surveys need positive finite effort and an observed valid status/value. Zero rates remain zero when valid observations and effort exist; rates are blank when no qualified denominator/measurement exists.",
        "- A survey with no detector output row is counted separately and is not interpreted as a negative detection. Unmatched detector rows are labeled only as having no matching survey record. With no expected-survey schedule, not-conducted occasions cannot be inferred.",
        "- Environmental correlations are descriptive Pearson correlations of survey-level per-hour measures, not causal estimates.",
        "",
        "## Source sizes and observed value types",
        "",
        "- `surveys.csv`: {:,} source rows. {}".format(
            metadata["survey_source_rows"], survey_types
        ),
        "- `detector_outputs.csv`: {:,} source rows. {}".format(
            metadata["detector_source_rows"], detector_types
        ),
        "- Numeric-field parse checks: {}. Percent-suffixed `model_score` values remain text and are not converted.".format(
            "; ".join(numeric_validation)
        ),
        "",
        "## Wave-label normalization",
        "",
        "The map below lists every distinct original `wave` value in `surveys.csv`; original labels are JSON-quoted so whitespace is visible. Counts are raw source-row counts.",
        "",
        _markdown_table(
            wave_mapping,
            (
                "original label (JSON-quoted)",
                "normalized label",
                "source rows",
            ),
        ),
        "",
        "## Duplicate handling",
        "",
        "- Surveys: {source_rows:,} rows; {duplicate_key_groups:,} repeated `survey_id` groups, of which {exact_duplicate_groups:,} exact groups collapsed ({exact_duplicate_rows_removed:,} extra rows); {conflicting_duplicate_groups:,} conflicting groups excluded; {incomplete_key_rows:,} rows had incomplete keys.".format(
            **survey_duplicates
        ),
        "- Detector outputs: {source_rows:,} rows; {duplicate_key_groups:,} repeated `(survey_id, species_id)` groups, of which {exact_duplicate_groups:,} exact groups collapsed ({exact_duplicate_rows_removed:,} extra rows); {conflicting_duplicate_groups:,} conflicting groups excluded; {incomplete_key_rows:,} rows had incomplete keys.".format(
            **detector_duplicates
        ),
        "",
        "## Exact survey matching",
        "",
        "- Detector source rows with no matching survey record by exact ID: {:,}; unique detector keys with no matching survey record after duplicate handling: {:,}; distinct unmatched IDs: {:,}.".format(
            linkage["raw_rows_without_matching_survey_record"],
            linkage["unique_detector_keys_without_matching_survey_record"],
            linkage["distinct_unmatched_survey_ids"],
        ),
        "- Unique detector keys matched to usable survey records: {:,}; keys for conflicting survey IDs excluded: {:,}; matched keys whose survey has no wave: {:,}.".format(
            linkage["unique_detector_keys_matched_to_valid_survey"],
            linkage["unique_detector_keys_for_conflicting_survey_ids"],
            linkage["unique_detector_keys_matched_to_missing_wave"],
        ),
        "- Missing IDs/waves: survey rows missing `survey_id` {:,}; detector rows missing `survey_id` {:,}; detector rows missing `species_id` {:,}; survey rows missing `wave` {:,}.".format(
            metadata["key_missingness"]["survey_rows_missing_survey_id"],
            metadata["key_missingness"]["detector_rows_missing_survey_id"],
            metadata["key_missingness"]["detector_rows_missing_species_id"],
            metadata["key_missingness"]["survey_rows_missing_wave"],
        ),
        "",
        "## Status counts and separate total measures",
        "",
        "- After exact duplicate handling, active-minute statuses: {}.".format(
            ", ".join(
                "{}={:,}".format(key, value)
                for key, value in metadata[
                    "active_minutes_status_counts"
                ].items()
            )
        ),
        "- Matched detector-key reported statuses: {}.".format(
            ", ".join(
                "{}={:,}".format(key, value)
                for key, value in metadata[
                    "reported_detection_status_counts"
                ].items()
            )
        ),
        "- Matched detector-key event-count statuses: {}.".format(
            ", ".join(
                "{}={:,}".format(key, value)
                for key, value in metadata["event_count_status_counts"].items()
            )
        ),
        "- Positive `reported_detection` keys: {:,}. Nonnegative integer `event_count` sum: {} (negative/missing/invalid values excluded). These are separate measures.".format(
            positive_count, event_sum_text
        ),
        "- Qualified active monitoring effort across unique survey records: {:g} minutes ({:g} hours).".format(
            float(metrics["qualified_active_monitoring_minutes"]),
            float(metrics["qualified_active_monitoring_hours"]),
        ),
        "- Positive-flag rate: {} per active hour ({} keys / {} measure-qualified active hours); event-count rate: {} per active hour ({} events / {} measure-qualified active hours).".format(
            positive_rate_text,
            metrics["positive_keys_in_rate_numerator"],
            (
                "unavailable"
                if pd.isna(metrics["positive_flag_rate_effort_hours"])
                else "{:g}".format(
                    float(metrics["positive_flag_rate_effort_hours"])
                )
            ),
            event_rate_text,
            (
                "unavailable"
                if pd.isna(metrics["event_count_in_rate_numerator"])
                else "{:g}".format(
                    float(metrics["event_count_in_rate_numerator"])
                )
            ),
            (
                "unavailable"
                if pd.isna(metrics["event_count_rate_effort_hours"])
                else "{:g}".format(
                    float(metrics["event_count_rate_effort_hours"])
                )
            ),
        ),
        "",
        "## Wave summary",
        "",
        _markdown_table(result.wave_summary, wave_columns),
        "",
        "## Overall environmental summary",
        "",
        _markdown_table(overall_environment, environment_columns),
        "",
        "The CSV output also contains wave-specific environmental summaries and survey counts for the correlation pairs.",
        "",
        "## Output files",
        "",
        "- `wave_summary.csv`",
        "- `species_wave_summary.csv`",
        "- `environmental_analysis.csv`",
        "- `sampling_analysis_report.md`",
        "",
    ]
    return "\n".join(lines)


def run_analysis(
    data_dir: Path, output_dir: Path
) -> SamplingAnalysis:
    """Read the two inputs, analyze them, and write four separate outputs."""
    source_dir = Path(data_dir)
    target_dir = Path(output_dir)
    surveys = _read_csv(source_dir / "surveys.csv", SURVEY_COLUMNS)
    detectors = _read_csv(
        source_dir / "detector_outputs.csv", DETECTOR_COLUMNS
    )
    result = analyze_frames(surveys, detectors)

    target_dir.mkdir(parents=True, exist_ok=True)
    result.wave_summary.to_csv(
        target_dir / "wave_summary.csv", index=False, na_rep=""
    )
    result.species_wave_summary.to_csv(
        target_dir / "species_wave_summary.csv", index=False, na_rep=""
    )
    result.environmental_analysis.to_csv(
        target_dir / "environmental_analysis.csv", index=False, na_rep=""
    )
    (target_dir / "sampling_analysis_report.md").write_text(
        render_report(result), encoding="utf-8"
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the CLI with caller-supplied data and worktree-local output paths."""
    parser = argparse.ArgumentParser(
        description="Summarize ecological survey effort and detector outputs."
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Folder containing surveys.csv and detector_outputs.csv.",
    )
    arguments = parser.parse_args(argv)
    output_dir = Path(__file__).resolve().parent / "outputs" / "sampling_analysis"
    result = run_analysis(arguments.data_dir, output_dir)
    print(
        "Wrote sampling analysis outputs to {} ({} survey rows, {} detector rows).".format(
            output_dir,
            result.metadata["survey_source_rows"],
            result.metadata["detector_source_rows"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
