"""Integration tests for the six-dataset validation runner."""

import csv
import tempfile
import unittest
from pathlib import Path

from ecological_data_validation import DATASET_SPECS, run_validation


def _sample_record(dataset_name):
    """Create one structurally valid fixture row without ecological assumptions."""
    spec = DATASET_SPECS[dataset_name]
    record = {column: "sample" for column in spec.columns}
    for column in spec.numeric_columns:
        record[column] = "1"
    for index, column in enumerate(spec.key_columns, start=1):
        record[column] = "key{}".format(index)
    for column in spec.blind_columns:
        record[column] = "BLIND_VALUE_MUST_NOT_ENTER_AUDIT"
    return record


def _write_source(path, fieldnames, records):
    """Write a test CSV while preserving its declared header order."""
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


class EcologicalValidationIntegrationTests(unittest.TestCase):
    """Check all six reports and the reference-label separation contract."""

    def test_runs_all_datasets_and_preserves_every_source_file(self):
        """Create separate outputs and accurate aggregate metrics for fixtures."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            output_dir = root / "outputs"
            data_dir.mkdir()
            source_bytes = {}

            for dataset_name, spec in DATASET_SPECS.items():
                records = [_sample_record(dataset_name)]
                if dataset_name == "detector_outputs.csv":
                    invalid = dict(records[0])
                    invalid["model_score"] = "not-a-number"
                    invalid["event_count"] = "NA"
                    duplicate = dict(records[0])
                    duplicate["model_score"] = "0.5"
                    duplicate["event_count"] = "2"
                    records = [invalid, duplicate]
                elif dataset_name == "habitat_by_wave.csv":
                    records[0]["canopy_fraction"] = "NULL"
                elif dataset_name == "reference_occupancy.csv":
                    duplicate = dict(records[0])
                    records[0]["occupied"] = "BLIND_LEFT"
                    duplicate["occupied"] = "BLIND_RIGHT"
                    records.append(duplicate)
                elif dataset_name == "surveys.csv":
                    records[0]["active_minutes"] = ""
                    records[0]["modality"] = " camera "

                source_path = data_dir / dataset_name
                _write_source(source_path, spec.columns, records)
                source_bytes[dataset_name] = source_path.read_bytes()

            summaries = run_validation(data_dir, output_dir)

            self.assertEqual(len(summaries), 6)
            for dataset_name in DATASET_SPECS:
                self.assertEqual(
                    (data_dir / dataset_name).read_bytes(),
                    source_bytes[dataset_name],
                )
                self.assertTrue(
                    (
                        output_dir
                        / "cleaned"
                        / "{}_cleaned.csv".format(Path(dataset_name).stem)
                    ).is_file()
                )
                self.assertTrue(
                    (
                        output_dir
                        / "audit"
                        / "{}_audit.csv".format(Path(dataset_name).stem)
                    ).is_file()
                )

            summary_by_name = {
                row["Dataset name"]: row for row in summaries
            }
            self.assertEqual(
                summary_by_name["detector_outputs.csv"]["Duplicate records"],
                1,
            )
            self.assertEqual(
                summary_by_name["detector_outputs.csv"][
                    "Invalid numeric values"
                ],
                1,
            )
            self.assertEqual(
                summary_by_name["detector_outputs.csv"]["Missing values"],
                1,
            )
            self.assertEqual(
                summary_by_name["habitat_by_wave.csv"][
                    "Invalid numeric values"
                ],
                0,
            )
            self.assertEqual(
                summary_by_name["habitat_by_wave.csv"]["Missing values"],
                1,
            )
            self.assertEqual(
                summary_by_name["surveys.csv"]["Missing values"], 1
            )
            self.assertEqual(
                summary_by_name["reference_occupancy.csv"][
                    "Duplicate records"
                ],
                1,
            )
            self.assertEqual(
                summary_by_name["surveys.csv"]["Inconsistent categories"],
                1,
            )
            self.assertEqual(
                summary_by_name["reference_occupancy.csv"][
                    "Inconsistent categories"
                ],
                0,
            )
            detector_audit_path = (
                output_dir / "audit" / "detector_outputs_audit.csv"
            )
            with detector_audit_path.open(
                "r", newline="", encoding="utf-8"
            ) as audit_file:
                detector_audit = list(csv.DictReader(audit_file))
            self.assertTrue(
                any(
                    entry["original_value"] == "NA"
                    and entry["reason"] == "missing value"
                    and entry["correction_status"] == "detected"
                    for entry in detector_audit
                )
            )
            detector_cleaned_path = (
                output_dir / "cleaned" / "detector_outputs_cleaned.csv"
            )
            with detector_cleaned_path.open(
                "r", newline="", encoding="utf-8"
            ) as cleaned_file:
                cleaned_detector = list(csv.DictReader(cleaned_file))
            self.assertTrue(
                any(entry["event_count"] == "NA" for entry in cleaned_detector)
            )
            survey_audit_path = output_dir / "audit" / "surveys_audit.csv"
            with survey_audit_path.open(
                "r", newline="", encoding="utf-8"
            ) as audit_file:
                survey_audit = list(csv.DictReader(audit_file))
            self.assertTrue(
                any(
                    entry["original_value"] == " camera "
                    and entry["reason"]
                    == "categorical value has leading or trailing whitespace"
                    and entry["correction_status"] == "detected"
                    for entry in survey_audit
                )
            )
            survey_cleaned_path = (
                output_dir / "cleaned" / "surveys_cleaned.csv"
            )
            with survey_cleaned_path.open(
                "r", newline="", encoding="utf-8"
            ) as cleaned_file:
                cleaned_surveys = list(csv.DictReader(cleaned_file))
            self.assertEqual(cleaned_surveys[0]["modality"], " camera ")

    def test_reference_labels_do_not_enter_rules_or_audit_reports(self):
        """Exclude blind labels from type/domain checks and audit contents."""
        spec = DATASET_SPECS["reference_occupancy.csv"]
        self.assertIn("occupied", spec.blind_columns)
        self.assertNotIn("occupied", spec.numeric_columns)
        self.assertNotIn("occupied", spec.categorical_columns)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            output_dir = root / "outputs"
            data_dir.mkdir()
            first = _sample_record("reference_occupancy.csv")
            second = dict(first)
            first["occupied"] = "PRIVATE_REFERENCE_A"
            second["occupied"] = "PRIVATE_REFERENCE_B"
            _write_source(
                data_dir / "reference_occupancy.csv",
                spec.columns,
                [first, second],
            )
            for name, other_spec in DATASET_SPECS.items():
                if name != "reference_occupancy.csv":
                    _write_source(
                        data_dir / name,
                        other_spec.columns,
                        [_sample_record(name)],
                    )

            run_validation(data_dir, output_dir)

            audit_text = (
                output_dir
                / "audit"
                / "reference_occupancy_audit.csv"
            ).read_text(encoding="utf-8")
            summary_text = (output_dir / "summary.md").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("PRIVATE_REFERENCE_A", audit_text)
            self.assertNotIn("PRIVATE_REFERENCE_B", audit_text)
            self.assertNotIn("PRIVATE_REFERENCE_A", summary_text)
            self.assertNotIn("PRIVATE_REFERENCE_B", summary_text)
            self.assertIn(
                "occupied: BLIND - excluded from value inspection",
                summary_text,
            )

    def test_summary_has_required_columns_and_category_limit_disclosure(self):
        """Expose every requested metric and explain unavailable vocabularies."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            output_dir = root / "outputs"
            data_dir.mkdir()
            for dataset_name, spec in DATASET_SPECS.items():
                _write_source(
                    data_dir / dataset_name,
                    spec.columns,
                    [_sample_record(dataset_name)],
                )

            run_validation(data_dir, output_dir)

            with (output_dir / "summary.csv").open(
                "r", newline="", encoding="utf-8"
            ) as source:
                reader = csv.DictReader(source)
                self.assertEqual(
                    reader.fieldnames,
                    [
                        "Dataset name",
                        "Total records",
                        "Missing values",
                        "Duplicate records",
                        "Invalid numeric values",
                        "Inconsistent categories",
                    ],
                )
                self.assertEqual(len(list(reader)), 6)
            report = (output_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("no independent codebook", report)
            self.assertIn("parseability and finiteness only", report)


if __name__ == "__main__":
    unittest.main()
