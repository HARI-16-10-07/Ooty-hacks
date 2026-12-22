"""Focused tests for schema-driven CSV validation and safe output handling."""

import csv
import os
import tempfile
import unittest
from pathlib import Path

from data_quality import (
    APPLIED,
    DETECTED,
    DataQualitySchema,
    NumericConstraint,
    RECORD_COLUMN,
    validate_csv,
    validate_records,
)


class ValidateRecordsTests(unittest.TestCase):
    """Verify detection and correction behavior in the pure record API."""

    def test_detects_issues_without_guessing_corrections(self):
        """Report blanks, invalid domains, categories, and duplicate keys."""
        records = [
            {"sample_id": "s1", "value": "", "state": "known"},
            {"sample_id": "s2", "value": "12", "state": "Known"},
            {"sample_id": "s2", "value": "4", "state": "other"},
        ]
        schema = DataQualitySchema(
            record_id_column="sample_id",
            duplicate_key_columns=("sample_id",),
            numeric_constraints={"value": NumericConstraint(0, 10)},
            categorical_values={"state": frozenset(("known", "unknown"))},
        )

        cleaned, audit = validate_records(
            records, ("sample_id", "value", "state"), schema
        )

        self.assertEqual(cleaned, records)
        self.assertEqual(records[0]["value"], "")
        self.assertEqual(
            [(entry.column_name, entry.correction_status) for entry in audit],
            [
                ("value", DETECTED),
                ("value", DETECTED),
                ("state", DETECTED),
                ("state", DETECTED),
                ("__record__", DETECTED),
            ],
        )
        self.assertIsNone(audit[0].proposed_corrected_value)
        self.assertIn("above configured maximum", audit[1].reason)

    def test_applies_only_explicit_replacements_and_aliases(self):
        """Apply configured changes and mark those audit entries as applied."""
        records = [
            {"sample_id": "s1", "quality": "", "group": "A"},
        ]
        schema = DataQualitySchema(
            record_id_column="sample_id",
            missing_replacements={"quality": "unknown"},
            categorical_values={"group": frozenset(("alpha", "beta"))},
            categorical_aliases={"group": {"A": "alpha"}},
        )

        cleaned, audit = validate_records(
            records, ("sample_id", "quality", "group"), schema
        )

        self.assertEqual(
            cleaned,
            [{"sample_id": "s1", "quality": "unknown", "group": "alpha"}],
        )
        self.assertEqual([entry.correction_status for entry in audit], [APPLIED, APPLIED])
        self.assertEqual(
            [entry.proposed_corrected_value for entry in audit],
            ["unknown", "alpha"],
        )
        self.assertEqual(records[0]["quality"], "")
        self.assertEqual(records[0]["group"], "A")

    def test_explicit_replacement_checks_column_outside_missing_selection(self):
        """Ensure an explicit replacement is not silently ignored."""
        records = [{"sample_id": "s1", "optional": ""}]
        schema = DataQualitySchema(
            record_id_column="sample_id",
            missing_columns=("sample_id",),
            missing_replacements={"optional": "provided"},
        )

        cleaned, audit = validate_records(
            records, ("sample_id", "optional"), schema
        )

        self.assertEqual(cleaned[0]["optional"], "provided")
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0].column_name, "optional")
        self.assertEqual(audit[0].correction_status, APPLIED)

    def test_missing_duplicate_key_parts_do_not_create_duplicate_issue(self):
        """Avoid treating incomplete keys as proof that records are duplicates."""
        records = [
            {"sample_id": "s1", "batch": ""},
            {"sample_id": "s2", "batch": ""},
        ]
        schema = DataQualitySchema(
            record_id_column="sample_id",
            duplicate_key_columns=("batch",),
        )

        _, audit = validate_records(
            records, ("sample_id", "batch"), schema
        )

        self.assertEqual(len(audit), 2)
        self.assertTrue(all(entry.column_name == "batch" for entry in audit))

    def test_explicit_missing_replacement_does_not_complete_duplicate_key(self):
        """Check duplicate completeness against missing source key values."""
        records = [
            {"sample_id": "s1", "batch": ""},
            {"sample_id": "s2", "batch": ""},
        ]
        schema = DataQualitySchema(
            record_id_column="sample_id",
            duplicate_key_columns=("batch",),
            missing_replacements={"batch": "unknown"},
        )

        cleaned, audit = validate_records(
            records, ("sample_id", "batch"), schema
        )

        self.assertEqual(
            [row["batch"] for row in cleaned], ["unknown", "unknown"]
        )
        self.assertEqual(
            [entry.correction_status for entry in audit], [APPLIED, APPLIED]
        )
        self.assertFalse(
            any(entry.column_name == RECORD_COLUMN for entry in audit)
        )

    def test_distinct_source_categories_do_not_duplicate_after_normalization(self):
        """Compare raw keys so separate aliases do not become source duplicates."""
        records = [
            {"sample_id": "s1", "category": "A"},
            {"sample_id": "s2", "category": "Alpha"},
        ]
        schema = DataQualitySchema(
            record_id_column="sample_id",
            duplicate_key_columns=("category",),
            categorical_values={"category": frozenset(("alpha",))},
            categorical_aliases={
                "category": {"A": "alpha", "Alpha": "alpha"}
            },
        )

        cleaned, audit = validate_records(
            records, ("sample_id", "category"), schema
        )

        self.assertEqual(
            [row["category"] for row in cleaned], ["alpha", "alpha"]
        )
        self.assertEqual(
            [entry.correction_status for entry in audit], [APPLIED, APPLIED]
        )
        self.assertFalse(
            any(entry.column_name == RECORD_COLUMN for entry in audit)
        )

    def test_rejects_replacement_that_violates_numeric_constraint(self):
        """Prevent explicit configuration from producing an invalid output."""
        with self.assertRaises(ValueError):
            DataQualitySchema(
                record_id_column="sample_id",
                missing_replacements={"value": "20"},
                numeric_constraints={"value": NumericConstraint(0, 10)},
            )


class ValidateCsvTests(unittest.TestCase):
    """Verify CSV outputs are separate and the input remains untouched."""

    def test_writes_separate_cleaned_and_audit_csvs(self):
        """Preserve source bytes while writing configured corrections elsewhere."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            source = directory / "source.csv"
            cleaned = directory / "cleaned.csv"
            audit_path = directory / "audit.csv"
            source.write_text(
                "sample_id,quality,group\ns1,,A\n",
                encoding="utf-8",
                newline="",
            )
            original_bytes = source.read_bytes()
            schema = DataQualitySchema(
                record_id_column="sample_id",
                missing_replacements={"quality": "unknown"},
                categorical_values={"group": frozenset(("alpha", "beta"))},
                categorical_aliases={"group": {"A": "alpha"}},
            )

            entries = validate_csv(source, cleaned, audit_path, schema)

            self.assertEqual(source.read_bytes(), original_bytes)
            with cleaned.open(newline="", encoding="utf-8") as file:
                cleaned_rows = list(csv.DictReader(file))
            with audit_path.open(newline="", encoding="utf-8") as file:
                audit_rows = list(csv.DictReader(file))
            self.assertEqual(
                cleaned_rows,
                [{"sample_id": "s1", "quality": "unknown", "group": "alpha"}],
            )
            self.assertEqual(len(audit_rows), 2)
            self.assertEqual([entry.correction_status for entry in entries], [APPLIED, APPLIED])

    def test_rejects_output_path_that_would_overwrite_input(self):
        """Require distinct paths so source data cannot be overwritten."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "source.csv"
            source.write_text("sample_id\ns1\n", encoding="utf-8")
            schema = DataQualitySchema(record_id_column="sample_id")

            with self.assertRaises(ValueError):
                validate_csv(
                    source,
                    source,
                    Path(temporary_directory) / "audit.csv",
                    schema,
                )

    def test_rejects_hard_link_output_to_input(self):
        """Protect the source even when an output uses another hard-link path."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            source = directory / "source.csv"
            cleaned = directory / "cleaned.csv"
            audit_path = directory / "audit.csv"
            source.write_text("sample_id\ns1\n", encoding="utf-8")
            try:
                os.link(source, cleaned)
            except OSError as error:
                self.skipTest("Hard links are unavailable: {}".format(error))
            schema = DataQualitySchema(record_id_column="sample_id")

            with self.assertRaises(ValueError):
                validate_csv(source, cleaned, audit_path, schema)


if __name__ == "__main__":
    unittest.main()
