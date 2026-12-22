"""Run conservative validation over the six ecological challenge CSV files.

The dataset definitions below are based on the CSV headers and observed field
types. They use identifier columns as duplicate keys and parse/finiteness-only
checks for numeric fields; no numeric ranges or categorical vocabularies are
invented. Allowed-category consistency cannot be fully assessed because the
provided repository contains no independent codebook; generic
leading/trailing whitespace anomalies can still be counted safely.

``reference_occupancy.csv`` is kept outside any model or tuning workflow.
Its ``occupied`` values are excluded from type inference and numeric/category
rules. The generic blank-value check and the independent composite key
``(site_id, species_id, wave)`` are the only checks applied to that file.

The existing :mod:`data_quality` validator performs all issue detection. This
integration adds a temporary row identifier so audit entries remain
unambiguous for datasets whose duplicate keys are composite, then removes that
temporary column from cleaned outputs.
"""

import argparse
import csv
import tempfile
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from data_quality import (
    APPLIED,
    AUDIT_COLUMNS,
    DETECTED,
    RECORD_COLUMN,
    AuditEntry,
    DataQualitySchema,
    NumericConstraint,
    validate_csv,
)


AUDIT_ID_COLUMN = "__integration_record_identifier__"
SUMMARY_COLUMNS = (
    "Dataset name",
    "Total records",
    "Missing values",
    "Duplicate records",
    "Invalid numeric values",
    "Inconsistent categories",
)


@dataclass(frozen=True)
class DatasetSpec:
    """Declare documented structure without inventing domain vocabularies."""

    columns: Tuple[str, ...]
    key_columns: Tuple[str, ...]
    numeric_columns: Tuple[str, ...]
    categorical_columns: Tuple[str, ...] = ()
    blind_columns: Tuple[str, ...] = ()
    missing_markers: Mapping[str, FrozenSet[str]] = field(
        default_factory=dict
    )


DATASET_SPECS: Mapping[str, DatasetSpec] = {
    "detector_outputs.csv": DatasetSpec(
        columns=(
            "survey_id",
            "species_id",
            "reported_detection",
            "model_score",
            "event_count",
        ),
        key_columns=("survey_id", "species_id"),
        numeric_columns=("model_score", "event_count"),
        categorical_columns=("reported_detection",),
        missing_markers={
            "reported_detection": frozenset(("NA",)),
            "model_score": frozenset(("NA", "NULL")),
            "event_count": frozenset(("NA",)),
        },
    ),
    "habitat_by_wave.csv": DatasetSpec(
        columns=(
            "site_id",
            "wave",
            "canopy_fraction",
            "fragmentation",
            "disturbance_index",
            "water_availability",
        ),
        key_columns=("site_id", "wave"),
        numeric_columns=(
            "canopy_fraction",
            "fragmentation",
            "disturbance_index",
            "water_availability",
        ),
        missing_markers={
            "canopy_fraction": frozenset(("NA", "NULL")),
            "fragmentation": frozenset(("NA", "NULL")),
            "disturbance_index": frozenset(("NA", "NULL")),
            "water_availability": frozenset(("NA", "NULL")),
        },
    ),
    "reference_occupancy.csv": DatasetSpec(
        columns=("site_id", "species_id", "wave", "occupied"),
        key_columns=("site_id", "species_id", "wave"),
        numeric_columns=(),
        blind_columns=("occupied",),
    ),
    "sites.csv": DatasetSpec(
        columns=(
            "site_id",
            "region",
            "elevation_m",
            "initial_canopy",
            "initial_isolation",
            "audit_cost",
        ),
        key_columns=("site_id",),
        numeric_columns=(
            "elevation_m",
            "initial_canopy",
            "initial_isolation",
            "audit_cost",
        ),
        categorical_columns=("region",),
    ),
    "species.csv": DatasetSpec(
        columns=(
            "species_id",
            "guild",
            "audio_suitability",
            "camera_suitability",
            "conservation_weight",
        ),
        key_columns=("species_id",),
        numeric_columns=(
            "audio_suitability",
            "camera_suitability",
            "conservation_weight",
        ),
        categorical_columns=("guild",),
    ),
    "surveys.csv": DatasetSpec(
        columns=(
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
        ),
        key_columns=("survey_id",),
        numeric_columns=(
            "replicate",
            "scheduled_minutes",
            "active_minutes",
            "noise_index",
            "obstruction_index",
            "rain_index",
        ),
        categorical_columns=("wave", "modality", "firmware", "time_of_day"),
        missing_markers={
            "active_minutes": frozenset(("NA",)),
            "noise_index": frozenset(("NA", "NULL")),
            "obstruction_index": frozenset(("NA", "NULL")),
            "rain_index": frozenset(("NA", "NULL")),
        },
    ),
}


def _read_csv(path: Path) -> Tuple[List[str], List[Dict[str, Optional[str]]]]:
    """Load a CSV while rejecting malformed rows that cannot be audited safely."""
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("{} has no CSV header.".format(path.name))
        fieldnames = list(reader.fieldnames)
        if len(set(fieldnames)) != len(fieldnames):
            raise ValueError("{} has duplicate column names.".format(path.name))
        records: List[Dict[str, Optional[str]]] = []
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    "{} line {} has more cells than its header.".format(
                        path.name, line_number
                    )
                )
            records.append(dict(row))
    return fieldnames, records


def _infer_column_types(
    records: Sequence[Mapping[str, Optional[str]]],
    fieldnames: Sequence[str],
    spec: DatasetSpec,
) -> Dict[str, str]:
    """Describe observed parse types without deriving bounds or allowed labels.

    Blind columns are returned as excluded without reading their values. Type
    descriptions are report metadata only; the fixed ``DATASET_SPECS`` rules
    are not changed based on frequencies or observed category values.
    """
    type_summary: Dict[str, str] = {}
    for column in fieldnames:
        if column in spec.blind_columns:
            type_summary[column] = "BLIND - excluded from value inspection"
            continue
        missing_markers = spec.missing_markers.get(column, frozenset())
        numeric_count = 0
        text_count = 0
        nonfinite_count = 0
        for record in records:
            value = record.get(column)
            if value is None or not value.strip():
                continue
            if value.strip().upper() in missing_markers:
                continue
            try:
                numeric_value = Decimal(value)
            except InvalidOperation:
                text_count += 1
            else:
                if numeric_value.is_finite():
                    numeric_count += 1
                else:
                    nonfinite_count += 1
        if numeric_count + text_count + nonfinite_count == 0:
            inferred = "all values missing"
        elif numeric_count + nonfinite_count == 0:
            inferred = "text"
        elif text_count == 0 and nonfinite_count == 0:
            if all(
                Decimal(record[column]).is_finite()
                and Decimal(record[column])
                == Decimal(record[column]).to_integral_value()
                for record in records
                if record.get(column)
                and record[column].strip()
                and record[column].strip().upper() not in missing_markers
            ):
                inferred = "integer-like numeric"
            else:
                inferred = "numeric"
        else:
            inferred = "mixed numeric/text"
        type_summary[column] = inferred
    return type_summary


def _check_schema(
    dataset_name: str,
    fieldnames: Sequence[str],
    spec: DatasetSpec,
) -> None:
    """Fail on schema drift rather than silently skipping configured checks."""
    if tuple(fieldnames) != spec.columns:
        missing = sorted(set(spec.columns).difference(fieldnames))
        extra = sorted(set(fieldnames).difference(spec.columns))
        raise ValueError(
            "{} columns do not match the inspected schema; missing={}, extra={}"
            .format(dataset_name, missing, extra)
        )


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    records: Sequence[Mapping[str, Optional[str]]],
) -> None:
    """Write rows with explicit ordering, UTF-8 encoding, and CSV-safe quoting."""
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _validate_one_dataset(
    dataset_name: str,
    data_dir: Path,
    cleaned_dir: Path,
    audit_dir: Path,
) -> Tuple[Dict[str, object], Dict[str, str]]:
    """Run the existing validator and save one cleaned file plus its audit.

    A temporary row identifier makes composite-key records identifiable in
    audits without adding a field to the delivered cleaned CSV. Explicit
    missing markers are blanked only in the temporary validator input, then
    restored in the audit and cleaned output so source values remain intact.
    """
    spec = DATASET_SPECS[dataset_name]
    source_path = data_dir / dataset_name
    fieldnames, records = _read_csv(source_path)
    _check_schema(dataset_name, fieldnames, spec)
    type_summary = _infer_column_types(records, fieldnames, spec)

    validation_fieldnames = list(fieldnames) + [AUDIT_ID_COLUMN]
    if AUDIT_ID_COLUMN in fieldnames:
        raise ValueError(
            "{} uses reserved integration column {!r}.".format(
                dataset_name, AUDIT_ID_COLUMN
            )
        )
    validation_records: List[Dict[str, Optional[str]]] = []
    for row_number, record in enumerate(records, start=2):
        validation_record = dict(record)
        validation_record[AUDIT_ID_COLUMN] = "{}:row:{}".format(
            dataset_name, row_number
        )
        for column, markers in spec.missing_markers.items():
            value = record.get(column)
            if value is not None and value.strip().upper() in markers:
                validation_record[column] = ""
        validation_records.append(validation_record)

    schema = DataQualitySchema(
        record_id_column=AUDIT_ID_COLUMN,
        duplicate_key_columns=spec.key_columns,
        missing_columns=tuple(fieldnames),
        numeric_constraints={
            column: NumericConstraint() for column in spec.numeric_columns
        },
    )
    cleaned_path = cleaned_dir / "{}_cleaned.csv".format(
        Path(dataset_name).stem
    )
    audit_path = audit_dir / "{}_audit.csv".format(Path(dataset_name).stem)

    with tempfile.TemporaryDirectory(prefix="eco-dq-") as temporary:
        temporary_dir = Path(temporary)
        validation_input = temporary_dir / dataset_name
        validation_cleaned = temporary_dir / "cleaned.csv"
        validation_audit = temporary_dir / "audit.csv"
        _write_csv(validation_input, validation_fieldnames, validation_records)
        audit_entries = validate_csv(
            validation_input,
            validation_cleaned,
            validation_audit,
            schema,
        )
        index_by_identifier = {
            "{}:row:{}".format(dataset_name, row_number): index
            for index, row_number in enumerate(range(2, len(records) + 2))
        }
        restored_audit: List[AuditEntry] = []
        for entry in audit_entries:
            row_index = index_by_identifier[entry.record_identifier]
            if entry.column_name in fieldnames:
                entry = replace(
                    entry,
                    original_value=records[row_index].get(entry.column_name),
                )
            restored_audit.append(entry)
        text_check_columns = tuple(
            dict.fromkeys(spec.key_columns + spec.categorical_columns)
        )
        for row_index, record in enumerate(records):
            record_identifier = "{}:row:{}".format(
                dataset_name, row_index + 2
            )
            for column in text_check_columns:
                if (
                    column in spec.blind_columns
                    or column in spec.numeric_columns
                ):
                    continue
                value = record.get(column)
                missing_markers = spec.missing_markers.get(
                    column, frozenset()
                )
                if (
                    value is not None
                    and value.strip().upper() not in missing_markers
                    and value != value.strip()
                ):
                    reason = (
                        "categorical value has leading or trailing whitespace"
                        if column in spec.categorical_columns
                        else "key value has leading or trailing whitespace"
                    )
                    restored_audit.append(
                        AuditEntry(
                            record_identifier=record_identifier,
                            column_name=column,
                            original_value=value,
                            proposed_corrected_value=None,
                            reason=reason,
                            correction_status=DETECTED,
                        )
                    )
        _, validated_records = _read_csv(validation_cleaned)
        cleaned_records = [
            {column: record.get(column) for column in fieldnames}
            for record in validated_records
        ]
        for entry in restored_audit:
            if (
                entry.correction_status != APPLIED
                and entry.column_name in fieldnames
            ):
                row_index = index_by_identifier[entry.record_identifier]
                cleaned_records[row_index][entry.column_name] = records[
                    row_index
                ].get(entry.column_name)
        _write_csv(cleaned_path, fieldnames, cleaned_records)
        _write_csv(
            audit_path,
            AUDIT_COLUMNS,
            [entry.to_dict() for entry in restored_audit],
        )

    missing_count = sum(
        entry.reason == "missing value" for entry in restored_audit
    )
    duplicate_count = sum(
        entry.column_name == RECORD_COLUMN for entry in restored_audit
    )
    invalid_numeric_count = sum(
        entry.column_name in spec.numeric_columns
        and entry.reason != "missing value"
        for entry in restored_audit
    )
    summary_row: Dict[str, object] = {
        "Dataset name": dataset_name,
        "Total records": len(records),
        "Missing values": missing_count,
        "Duplicate records": duplicate_count,
        "Invalid numeric values": invalid_numeric_count,
        "Inconsistent categories": sum(
            entry.reason
            == "categorical value has leading or trailing whitespace"
            for entry in restored_audit
        ),
    }
    return summary_row, type_summary


def _write_summary(
    output_dir: Path,
    summary_rows: Sequence[Mapping[str, object]],
    type_summaries: Mapping[str, Mapping[str, str]],
) -> None:
    """Write the requested metric table and evidence/coverage notes."""
    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)

    report_lines = [
        "# Ecological data quality summary",
        "",
        "| Dataset name | Total records | Missing values | Duplicate records | Invalid numeric values | Inconsistent categories |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        report_lines.append(
            "| {Dataset name} | {Total records} | {Missing values} | "
            "{Duplicate records} | {Invalid numeric values} | "
            "{Inconsistent categories} |".format(**row)
        )
    report_lines.extend(
        [
            "",
            "## Rule coverage and limitations",
            "",
            "- Numeric checks test parseability and finiteness only; no domain "
            "bounds were configured because the supplied repository has no "
            "independent codebook or numeric-range documentation.",
            "- Explicit `NA`/`NULL` markers observed in configured fields are "
            "counted as missing; originals are restored in cleaned outputs "
            "and no replacements are imputed.",
            "- No independent allowed vocabularies or alias rules were "
            "available. Observed category distributions were not used to "
            "invent them. `Inconsistent categories` counts only detected "
            "leading/trailing whitespace in configured categorical fields; "
            "key-field whitespace is audited separately and values are not "
            "normalized.",
            "- `reference_occupancy.csv` label values are excluded from type "
            "inference and all numeric/category rules. Only blank-value "
            "detection and the `(site_id, species_id, wave)` key are used; "
            "the label field is never used in model development or tuning.",
            "- Duplicate records are reported, not dropped. No missing-value "
            "replacement or category correction is applied.",
            "",
            "## Dataset schema rules",
            "",
        ]
    )
    for dataset_name, spec in DATASET_SPECS.items():
        report_lines.append("### {}".format(dataset_name))
        report_lines.append("")
        report_lines.append(
            "- Duplicate key: {}".format(", ".join(spec.key_columns))
        )
        report_lines.append(
            "- Numeric parse/finiteness checks: {}".format(
                ", ".join(spec.numeric_columns) or "none"
            )
        )
        report_lines.append(
            "- Categorical fields: {}".format(
                ", ".join(spec.categorical_columns)
                + " (allowed values not checked without documentation)"
                if spec.categorical_columns
                else "none configured"
            )
        )
        text_check_columns = tuple(
            dict.fromkeys(spec.key_columns + spec.categorical_columns)
        )
        report_lines.append(
            "- Leading/trailing whitespace checks: {}".format(
                ", ".join(
                    column
                    for column in text_check_columns
                    if column not in spec.blind_columns
                    and column not in spec.numeric_columns
                )
                or "none"
            )
        )
        if spec.missing_markers:
            marker_text = ", ".join(
                "{}={}".format(column, "/".join(sorted(markers)))
                for column, markers in spec.missing_markers.items()
            )
            report_lines.append(
                "- Explicit missing markers: {}".format(marker_text)
            )
        if spec.blind_columns:
            report_lines.append(
                "- Blind columns excluded from type/domain rules: {}".format(
                    ", ".join(spec.blind_columns)
                )
            )
        report_lines.append("")
    report_lines.extend(
        [
            "## Observed field types",
            "",
        ]
    )
    for dataset_name, types in type_summaries.items():
        report_lines.append("### {}".format(dataset_name))
        report_lines.append("")
        report_lines.append(
            ", ".join(
                "{}: {}".format(column, type_name)
                for column, type_name in types.items()
            )
        )
        report_lines.append("")
    (output_dir / "summary.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def run_validation(
    data_dir: Path,
    output_dir: Path,
) -> List[Dict[str, object]]:
    """Validate all six configured CSVs without changing their source files."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    cleaned_dir = output_dir / "cleaned"
    audit_dir = output_dir / "audit"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    summaries: List[Dict[str, object]] = []
    type_summaries: Dict[str, Dict[str, str]] = {}
    for dataset_name in DATASET_SPECS:
        summary, inferred_types = _validate_one_dataset(
            dataset_name, data_dir, cleaned_dir, audit_dir
        )
        summaries.append(summary)
        type_summaries[dataset_name] = inferred_types
    _write_summary(output_dir, summaries, type_summaries)
    return summaries


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Provide a command-line entry point with overridable data/output paths."""
    parser = argparse.ArgumentParser(
        description="Validate the six ecological challenge CSV datasets."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="directory containing the six source CSV files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
        help="directory for cleaned CSVs, audits, and summary reports",
    )
    arguments = parser.parse_args(argv)
    summaries = run_validation(arguments.data_dir, arguments.output_dir)
    print(
        "Validated {} datasets; summary: {}".format(
            len(summaries), arguments.output_dir / "summary.csv"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
