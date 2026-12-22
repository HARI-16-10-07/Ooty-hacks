"""Schema-driven, conservative data quality checks for CSV datasets.

The module treats CSV values as text and uses only rules explicitly supplied
by the caller. Missing values and invalid numeric/category values are reported
without guessing replacements. Explicit missing-value replacements and
categorical aliases may be applied to a separate cleaned copy. The input file
is never modified, and every detected issue is represented in the audit log.

Typical use::

    schema = DataQualitySchema(
        record_id_column="record_id",
        duplicate_key_columns=("record_id",),
        numeric_constraints={"measurement": NumericConstraint(0, 100)},
        categorical_values={"status": frozenset(("active", "inactive"))},
        categorical_aliases={"status": {"Active": "active"}},
    )
    validate_csv("source.csv", "cleaned.csv", "audit.csv", schema)

The example's names and bounds are illustrative only; callers must use rules
supported by their own data documentation.
"""

import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union


DETECTED = "detected"
APPLIED = "applied"
RECORD_COLUMN = "__record__"
AUDIT_COLUMNS = (
    "record_identifier",
    "column_name",
    "original_value",
    "proposed_corrected_value",
    "reason",
    "correction_status",
)


@dataclass(frozen=True)
class NumericConstraint:
    """Describe an explicit inclusive numeric range for one column."""

    minimum: Optional[float] = None
    maximum: Optional[float] = None

    def __post_init__(self) -> None:
        """Reject impossible bounds so range checks remain meaningful."""
        for bound in (self.minimum, self.maximum):
            if bound is not None and not math.isfinite(bound):
                raise ValueError("Numeric constraint bounds must be finite.")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("Numeric constraint minimum exceeds its maximum.")


@dataclass(frozen=True)
class DataQualitySchema:
    """Declare the columns and domain rules used by the validator.

    ``missing_columns=None`` checks every input column for blanks. A column
    with an explicit missing replacement is checked even if omitted from
    ``missing_columns``. Numeric bounds, allowed category values, and category
    aliases have no defaults; callers must provide evidence-backed rules.
    Out-of-domain categories can be detected only for columns with an explicit
    ``categorical_values`` set; aliases can be normalized independently.
    """

    record_id_column: str
    duplicate_key_columns: Tuple[str, ...] = ()
    missing_columns: Optional[Tuple[str, ...]] = None
    missing_replacements: Mapping[str, str] = field(default_factory=dict)
    numeric_constraints: Mapping[str, NumericConstraint] = field(
        default_factory=dict
    )
    categorical_values: Mapping[str, FrozenSet[str]] = field(default_factory=dict)
    categorical_aliases: Mapping[str, Mapping[str, str]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        """Fail fast on conflicting rules instead of silently skipping checks."""
        if not self.record_id_column:
            raise ValueError("A record identifier column must be configured.")
        if len(set(self.duplicate_key_columns)) != len(
            self.duplicate_key_columns
        ):
            raise ValueError("Duplicate key columns must be unique.")
        overlapping = set(self.numeric_constraints).intersection(
            set(self.categorical_values).union(self.categorical_aliases)
        )
        if overlapping:
            raise ValueError(
                "Columns cannot have both numeric and categorical rules: "
                + ", ".join(sorted(overlapping))
            )
        for column, replacement in self.missing_replacements.items():
            if replacement is None or not replacement.strip():
                raise ValueError(
                    "Missing-value replacements must be non-blank strings "
                    "(zero is allowed only when explicitly configured)."
                )
            allowed = self.categorical_values.get(column)
            if allowed is not None and replacement not in allowed:
                raise ValueError(
                    "Missing-value replacement for {!r} is not an allowed "
                    "category.".format(column)
                )
            constraint = self.numeric_constraints.get(column)
            if constraint is not None and _numeric_problem(
                replacement, constraint
            ):
                raise ValueError(
                    "Missing-value replacement for {!r} violates its numeric "
                    "constraint.".format(column)
                )
        for column, aliases in self.categorical_aliases.items():
            allowed = self.categorical_values.get(column)
            for alias, canonical in aliases.items():
                if not alias.strip() or not canonical.strip():
                    raise ValueError(
                        "Categorical aliases and canonical values must be "
                        "non-blank."
                    )
                if alias == canonical:
                    raise ValueError(
                        "Categorical aliases must differ from canonical values."
                    )
                if allowed is not None and canonical not in allowed:
                    raise ValueError(
                        "Categorical alias target {!r} for {!r} is not in the "
                        "configured allowed values.".format(canonical, column)
                    )


@dataclass(frozen=True)
class AuditEntry:
    """Represent one detected data issue and whether a fix was applied."""

    record_identifier: str
    column_name: str
    original_value: Optional[str]
    proposed_corrected_value: Optional[str]
    reason: str
    correction_status: str

    def to_dict(self) -> Dict[str, Optional[str]]:
        """Return stable audit columns so each finding can be written as CSV."""
        return {
            "record_identifier": self.record_identifier,
            "column_name": self.column_name,
            "original_value": self.original_value,
            "proposed_corrected_value": self.proposed_corrected_value,
            "reason": self.reason,
            "correction_status": self.correction_status,
        }


def _is_missing(value: Optional[str]) -> bool:
    """Treat blank text as missing without confusing valid zeroes with blanks."""
    return value is None or not value.strip()


def _numeric_problem(
    value: str, constraint: NumericConstraint
) -> Optional[str]:
    """Report unparseable, non-finite, or out-of-range values without repairing.

    Non-finite values cannot be meaningfully checked against domain bounds;
    valid numbers remain unchanged because no formatting correction is implied.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "value is not numeric"
    if not math.isfinite(number):
        return "numeric value is not finite"
    if constraint.minimum is not None and number < constraint.minimum:
        return "value is below configured minimum {}".format(
            constraint.minimum
        )
    if constraint.maximum is not None and number > constraint.maximum:
        return "value is above configured maximum {}".format(
            constraint.maximum
        )
    return None


def _validate_columns(
    fieldnames: Sequence[str], schema: DataQualitySchema
) -> None:
    """Reject duplicate headers or unknown rules before producing partial output."""
    if len(set(fieldnames)) != len(fieldnames):
        raise ValueError("CSV column names must be unique.")
    configured = {schema.record_id_column}
    configured.update(schema.duplicate_key_columns)
    configured.update(schema.missing_replacements)
    configured.update(schema.numeric_constraints)
    configured.update(schema.categorical_values)
    configured.update(schema.categorical_aliases)
    if schema.missing_columns is not None:
        configured.update(schema.missing_columns)
    unknown = configured.difference(fieldnames)
    if unknown:
        raise ValueError(
            "Configured columns are missing from the dataset: "
            + ", ".join(sorted(unknown))
        )
    for column, replacement in schema.missing_replacements.items():
        constraint = schema.numeric_constraints.get(column)
        if constraint is not None and _numeric_problem(replacement, constraint):
            raise ValueError(
                "Missing-value replacement for {!r} violates its numeric "
                "constraint.".format(column)
            )


def _record_identifier(
    record: Mapping[str, Optional[str]],
    record_id_column: str,
    row_number: int,
) -> str:
    """Identify a finding by data ID, or by row when the data ID is missing.

    The row fallback keeps audit entries addressable without fabricating a
    value inside the dataset itself.
    """
    value = record.get(record_id_column)
    if not _is_missing(value):
        return value
    return "row:{}".format(row_number)


def validate_records(
    records: Sequence[Mapping[str, Optional[str]]],
    fieldnames: Sequence[str],
    schema: DataQualitySchema,
) -> Tuple[List[Dict[str, Optional[str]]], List[AuditEntry]]:
    """Return a cleaned copy and audit entries without mutating input records.

    Missing values are checked in every column unless ``missing_columns`` is
    configured; explicitly configured replacements are always checked. Only
    caller-specified missing replacements and categorical aliases change output
    values. Numeric/domain violations, unknown categories, and duplicate keys
    are detection-only, because safe repairs cannot be inferred. A category is
    considered out of domain only when its allowed values are configured.
    Duplicate keys containing missing parts are skipped to avoid false matches.
    """
    _validate_columns(fieldnames, schema)
    selected_missing_columns = (
        tuple(fieldnames)
        if schema.missing_columns is None
        else schema.missing_columns
    )
    missing_columns = tuple(
        dict.fromkeys(
            selected_missing_columns + tuple(schema.missing_replacements)
        )
    )
    cleaned = [
        {column: record.get(column) for column in fieldnames}
        for record in records
    ]
    audit: List[AuditEntry] = []

    for index, original in enumerate(records):
        row_number = index + 1
        record_identifier = _record_identifier(
            original, schema.record_id_column, row_number
        )
        output_record = cleaned[index]

        for column in missing_columns:
            original_value = original.get(column)
            if not _is_missing(original_value):
                continue
            replacement = schema.missing_replacements.get(column)
            applied = replacement is not None
            if applied:
                output_record[column] = replacement
            audit.append(
                AuditEntry(
                    record_identifier=record_identifier,
                    column_name=column,
                    original_value=original_value,
                    proposed_corrected_value=replacement,
                    reason="missing value",
                    correction_status=APPLIED if applied else DETECTED,
                )
            )

        for column, constraint in schema.numeric_constraints.items():
            value = original.get(column)
            if _is_missing(value):
                continue
            problem = _numeric_problem(value, constraint)
            if problem is not None:
                audit.append(
                    AuditEntry(
                        record_identifier=record_identifier,
                        column_name=column,
                        original_value=value,
                        proposed_corrected_value=None,
                        reason=problem,
                        correction_status=DETECTED,
                    )
                )

        categorical_columns = set(schema.categorical_values).union(
            schema.categorical_aliases
        )
        for column in fieldnames:
            if column not in categorical_columns:
                continue
            value = original.get(column)
            if _is_missing(value):
                continue
            aliases = schema.categorical_aliases.get(column, {})
            allowed = schema.categorical_values.get(column)
            if value in aliases:
                canonical = aliases[value]
                output_record[column] = canonical
                audit.append(
                    AuditEntry(
                        record_identifier=record_identifier,
                        column_name=column,
                        original_value=value,
                        proposed_corrected_value=canonical,
                        reason="configured categorical alias",
                        correction_status=APPLIED,
                    )
                )
            elif allowed is not None and value not in allowed:
                audit.append(
                    AuditEntry(
                        record_identifier=record_identifier,
                        column_name=column,
                        original_value=value,
                        proposed_corrected_value=None,
                        reason="value is not in configured category values",
                        correction_status=DETECTED,
                    )
                )

    if schema.duplicate_key_columns:
        first_occurrence: Dict[Tuple[str, ...], str] = {}
        for index, output_record in enumerate(cleaned):
            original = records[index]
            key_values = tuple(
                output_record.get(column) or ""
                for column in schema.duplicate_key_columns
            )
            if any(_is_missing(value) for value in key_values):
                continue
            record_identifier = _record_identifier(
                original, schema.record_id_column, index + 1
            )
            first_identifier = first_occurrence.get(key_values)
            if first_identifier is None:
                first_occurrence[key_values] = record_identifier
                continue
            original_key = tuple(
                original.get(column)
                for column in schema.duplicate_key_columns
            )
            audit.append(
                AuditEntry(
                    record_identifier=record_identifier,
                    column_name=RECORD_COLUMN,
                    original_value=json.dumps(original_key, ensure_ascii=False),
                    proposed_corrected_value=None,
                    reason=(
                        "duplicate key matches record {!r}".format(
                            first_identifier
                        )
                    ),
                    correction_status=DETECTED,
                )
            )

    return cleaned, audit


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Optional[str]]],
) -> None:
    """Write a CSV with stable columns and UTF-8 rather than altering its source."""
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_csv(
    input_path: Union[str, Path],
    cleaned_path: Union[str, Path],
    audit_path: Union[str, Path],
    schema: DataQualitySchema,
) -> List[AuditEntry]:
    """Validate a CSV and write distinct cleaned-data and audit CSV files.

    Input and output paths must be different, including hard links. The source
    is opened read-only; output directories must already exist. Returns audit
    entries for callers that also want to inspect findings in memory.
    """
    source = Path(input_path).resolve()
    cleaned_file = Path(cleaned_path).resolve()
    audit_file = Path(audit_path).resolve()
    paths = (source, cleaned_file, audit_file)
    if len({os.path.normcase(str(path)) for path in paths}) != len(paths):
        raise ValueError("Input, cleaned, and audit paths must be distinct.")
    for index, first_path in enumerate(paths):
        for second_path in paths[index + 1 :]:
            if (
                first_path.exists()
                and second_path.exists()
                and os.path.samefile(first_path, second_path)
            ):
                raise ValueError(
                    "Input, cleaned, and audit paths must be distinct files."
                )

    with source.open("r", newline="", encoding="utf-8-sig") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise ValueError("Input CSV must contain a header row.")
        fieldnames = list(reader.fieldnames)
        records: List[Dict[str, Optional[str]]] = []
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(
                    "CSV row {} has more values than the header.".format(
                        row_number
                    )
                )
            records.append(row)

    cleaned_records, audit_entries = validate_records(
        records, fieldnames, schema
    )
    _write_csv(cleaned_file, fieldnames, cleaned_records)
    _write_csv(
        audit_file,
        AUDIT_COLUMNS,
        [entry.to_dict() for entry in audit_entries],
    )
    return audit_entries
