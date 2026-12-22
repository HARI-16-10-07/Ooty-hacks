"""Tests for safe data loading and descriptive dashboard aggregations."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import app
from sampling_analysis import SURVEY_COLUMNS


def _survey(survey_id, active_minutes, scheduled_minutes=60, wave="W0"):
    """Create one survey row using the inspected source schema."""
    return {
        "survey_id": survey_id,
        "site_id": "SITE-001",
        "wave": wave,
        "replicate": 1,
        "modality": "audio",
        "scheduled_minutes": scheduled_minutes,
        "active_minutes": active_minutes,
        "noise_index": "0.2",
        "obstruction_index": "0.3",
        "rain_index": "0.1",
        "firmware": "F1",
        "time_of_day": "dawn",
    }


class DashboardDataTests(unittest.TestCase):
    """Cover missing-input safety, label isolation, and display calculations."""

    def test_dashboard_paths_never_include_reference_or_label_artifacts(self):
        """Keep the reference source and its cleaned/audit outputs out of loading."""
        paths = tuple(app.TABLE_PATHS.values())

        self.assertFalse(any("reference_occupancy" in path for path in paths))
        self.assertFalse(any("outputs/cleaned" in path for path in paths))
        self.assertFalse(any("outputs/audit/reference" in path for path in paths))

    def test_missing_files_return_empty_tables_and_visible_warnings(self):
        """Allow the app to render partial pages when generated files are absent."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            data = app.load_dashboard_data(Path(temporary_directory))

        self.assertTrue(data.warnings)
        self.assertTrue(data.get("sites").empty)
        self.assertTrue(data.get("wave_summary").empty)
        self.assertEqual(len(data.tables), len(app.TABLE_PATHS))

    def test_quality_summary_filters_reference_aggregate_row(self):
        """Keep the dashboard summary limited to non-reference datasets."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "outputs"
            output_dir.mkdir()
            pd.DataFrame(
                [
                    {
                        "Dataset name": "sites.csv",
                        "Total records": 120,
                        "Missing values": 0,
                        "Duplicate records": 0,
                        "Invalid numeric values": 0,
                        "Inconsistent categories": 0,
                    },
                    {
                        "Dataset name": "reference_occupancy.csv",
                        "Total records": 10,
                        "Missing values": 0,
                        "Duplicate records": 0,
                        "Invalid numeric values": 0,
                        "Inconsistent categories": 0,
                    },
                ]
            ).to_csv(output_dir / "summary.csv", index=False)

            data = app.load_dashboard_data(root)

        self.assertEqual(
            data.get("quality_summary")["Dataset name"].tolist(),
            ["sites.csv"],
        )

    def test_candidate_rows_with_missing_region_remain_filterable(self):
        """Retain unresolved candidate sites instead of dropping them by default."""
        candidates = pd.DataFrame(
            [
                {"site_id": "SITE-001", "region": "NORTH"},
                {"site_id": "SITE-021 ", "region": ""},
                {"site_id": "site-008", "region": pd.NA},
            ]
        )

        labeled = app.candidate_region_labels(candidates)

        self.assertEqual(len(labeled), 3)
        self.assertEqual(
            labeled["__region_label"].tolist(),
            ["NORTH", "Region unavailable", "Region unavailable"],
        )
        self.assertEqual(candidates.loc[1, "region"], "")

    def test_missing_and_invalid_detection_statuses_have_separate_fields(self):
        """Keep missing flags distinguishable from invalid recorded values."""
        self.assertNotEqual(
            app.STATUS_COLUMNS["Missing flags"],
            app.STATUS_COLUMNS["Invalid flags"],
        )
        self.assertEqual(
            app.STATUS_COLUMNS["Invalid flags"],
            "invalid_reported_detection_keys",
        )

    def test_habitat_summary_normalizes_wave_and_keeps_missing_values_out(self):
        """Collapse exact repeats and average only finite observed measurements."""
        rows = [
            {
                "site_id": "SITE-001",
                "wave": " w0 ",
                "canopy_fraction": "0.4",
                "fragmentation": "0.2",
                "disturbance_index": "NA",
                "water_availability": "0.8",
            },
            {
                "site_id": "SITE-001",
                "wave": " w0 ",
                "canopy_fraction": "0.4",
                "fragmentation": "0.2",
                "disturbance_index": "NA",
                "water_availability": "0.8",
            },
            {
                "site_id": "SITE-002",
                "wave": "W0",
                "canopy_fraction": "0.8",
                "fragmentation": "NULL",
                "disturbance_index": "0.6",
                "water_availability": "0.4",
            },
        ]
        source = pd.DataFrame(rows)

        result = app.habitat_wave_summary(source)
        w0 = result.set_index("wave").loc["W0"]

        self.assertEqual(w0["source_records"], 2)
        self.assertAlmostEqual(w0["canopy_fraction_mean"], 0.6)
        self.assertEqual(w0["canopy_fraction_valid_count"], 2)
        self.assertTrue(pd.isna(w0["fragmentation_mean"]) is False)
        self.assertEqual(w0["disturbance_index_valid_count"], 1)
        self.assertEqual(source.loc[0, "wave"], " w0 ")

    def test_completion_ratio_excludes_unqualified_rows_and_keeps_overruns(self):
        """Use only positive schedules and nonnegative effort without clipping."""
        rows = [
            _survey("S1", "30"),
            _survey("S1", "30"),
            _survey("S2", "120"),
            _survey("S3", "20", scheduled_minutes=0),
            _survey("S4", "-5"),
            _survey("S5", "NA"),
        ]
        source = pd.DataFrame(rows, columns=SURVEY_COLUMNS)

        completion, diagnostics = app.survey_completion_data(source)

        self.assertEqual(diagnostics["exact_duplicate_rows_removed"], 1)
        self.assertEqual(diagnostics["qualified_completion_records"], 2)
        self.assertEqual(diagnostics["excluded_completion_records"], 3)
        self.assertEqual(
            sorted(completion["completion_percent"].tolist()),
            [50.0, 200.0],
        )

    def test_audit_summary_never_exposes_original_values(self):
        """Summarize audit counts without including audited cell contents."""
        tables = {
            name: pd.DataFrame(
                columns=("record_identifier", "column_name", "reason", "correction_status")
            )
            for name in app.AUDIT_LABELS
        }
        tables["audit_surveys"] = pd.DataFrame(
            [
                {
                    "record_identifier": "row-1",
                    "column_name": "wave",
                    "reason": "leading or trailing whitespace",
                    "correction_status": "detected",
                    "original_value": " W0 ",
                }
            ]
        )

        result = app.audit_summary(app.DashboardData(tables, []))

        self.assertEqual(
            result.loc[result["Dataset"] == "surveys.csv", "Audit entries"].iloc[0],
            1,
        )
        self.assertNotIn("original_value", result.columns)


if __name__ == "__main__":
    unittest.main()
