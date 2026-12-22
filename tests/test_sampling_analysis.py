"""Focused tests for exact-match ecological sampling summaries."""

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from sampling_analysis import (
    DETECTOR_COLUMNS,
    SURVEY_COLUMNS,
    analyze_frames,
    render_report,
    run_analysis,
)


def _survey(
    survey_id,
    wave="W1",
    active_minutes="10",
    noise_index="0.5",
    obstruction_index="0.2",
    rain_index="0.1",
):
    """Create one complete survey fixture with overrideable effort and covariates."""
    row = {
        "survey_id": survey_id,
        "site_id": "SITE-1",
        "wave": wave,
        "replicate": "1",
        "modality": "audio",
        "scheduled_minutes": "60",
        "active_minutes": active_minutes,
        "noise_index": noise_index,
        "obstruction_index": obstruction_index,
        "rain_index": rain_index,
        "firmware": "v1",
        "time_of_day": "night",
    }
    return row


def _detector(
    survey_id,
    species_id="SP01",
    reported_detection="0",
    event_count="0",
    model_score="0.5",
):
    """Create one detector fixture with explicit reported and counted outcomes."""
    return {
        "survey_id": survey_id,
        "species_id": species_id,
        "reported_detection": reported_detection,
        "model_score": model_score,
        "event_count": event_count,
    }


def _frames(survey_rows, detector_rows):
    """Build DataFrames with the inspected source schemas and column order."""
    return (
        pd.DataFrame(survey_rows, columns=SURVEY_COLUMNS),
        pd.DataFrame(detector_rows, columns=DETECTOR_COLUMNS),
    )


def _wave_row(result, wave):
    """Return one wave summary row for concise metric assertions."""
    rows = result.wave_summary.loc[result.wave_summary["wave"] == wave]
    return rows.iloc[0]


class SamplingAnalysisTests(unittest.TestCase):
    """Verify schemas, duplicate policy, exact joins, rates, and partitions."""

    def test_required_columns_are_validated(self):
        """Reject missing required fields instead of silently omitting analysis."""
        surveys, detectors = _frames(
            [_survey("S1")],
            [_detector("S1")],
        )
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            analyze_frames(surveys.drop(columns=["wave"]), detectors)
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            analyze_frames(surveys, detectors.drop(columns=["event_count"]))

    def test_numeric_fields_are_profiled_without_reformatting_values(self):
        """Report numeric parse failures while retaining the original text input."""
        surveys, detectors = _frames(
            [_survey("S1", active_minutes="not-a-number")],
            [_detector("S1", model_score="95%", event_count="2")],
        )

        result = analyze_frames(surveys, detectors)

        validation = result.metadata["numeric_type_validation"]
        self.assertEqual(
            validation["surveys.csv"]["active_minutes"][
                "invalid_or_nonfinite_values"
            ],
            1,
        )
        self.assertEqual(
            validation["detector_outputs.csv"]["model_score"][
                "invalid_or_nonfinite_values"
            ],
            1,
        )
        self.assertEqual(detectors.loc[0, "model_score"], "95%")

    def test_join_uses_exact_ids_and_reports_unmatched_rows(self):
        """Do not trim IDs; report rows with no exact survey record separately."""
        surveys, detectors = _frames(
            [_survey("S1")],
            [
                _detector("S1", "SP01", "1", "2"),
                _detector(" S1 ", "SP02", "true", "3"),
            ],
        )

        result = analyze_frames(surveys, detectors)

        linkage = result.metadata["linkage"]
        self.assertEqual(
            linkage["raw_rows_without_matching_survey_record"], 1
        )
        self.assertEqual(
            linkage["unique_detector_keys_without_matching_survey_record"], 1
        )
        self.assertEqual(linkage["unmatched_survey_id_examples"], [" S1 "])
        self.assertEqual(
            linkage["unique_detector_keys_matched_to_valid_survey"], 1
        )
        self.assertEqual(
            _wave_row(result, "W1")["positive_reported_detection_keys"], 1
        )
        report = result.metadata
        self.assertEqual(
            report["global_metrics"]["positive_reported_detection_keys"], 1
        )

    def test_exact_duplicates_collapse_and_conflicts_are_excluded(self):
        """Collapse exact repeats but exclude both sides of conflicting keys."""
        surveys, detectors = _frames(
            [
                _survey("S1", "W1"),
                _survey("S1", "W1"),
                _survey("S2", "W1"),
                _survey("S2", "W2"),
            ],
            [
                _detector("S1", "SP01", "true", "2"),
                _detector("S1", "SP01", "true", "2"),
                _detector("S1", "SP02", "0", "0"),
                _detector("S1", "SP02", "1", "4"),
                _detector("S2", "SP01", "1", "5"),
            ],
        )

        result = analyze_frames(surveys, detectors)

        survey_duplicates = result.metadata["survey_duplicates"]
        detector_duplicates = result.metadata["detector_duplicates"]
        self.assertEqual(survey_duplicates["exact_duplicate_groups"], 1)
        self.assertEqual(survey_duplicates["exact_duplicate_rows_removed"], 1)
        self.assertEqual(survey_duplicates["conflicting_duplicate_groups"], 1)
        self.assertEqual(
            survey_duplicates["conflicting_duplicate_rows_excluded"], 2
        )
        self.assertEqual(detector_duplicates["exact_duplicate_groups"], 1)
        self.assertEqual(detector_duplicates["exact_duplicate_rows_removed"], 1)
        self.assertEqual(
            detector_duplicates["conflicting_duplicate_groups"], 1
        )
        self.assertEqual(
            detector_duplicates["conflicting_duplicate_rows_excluded"], 2
        )
        self.assertEqual(
            result.metadata["linkage"][
                "unique_detector_keys_for_conflicting_survey_ids"
            ],
            1,
        )
        self.assertEqual(
            result.metadata["global_metrics"][
                "positive_reported_detection_keys"
            ],
            1,
        )
        self.assertEqual(result.metadata["global_metrics"]["event_count_sum"], 2)

    def test_flag_and_event_statuses_remain_separate_from_effort_rates(self):
        """Keep zero, missing, invalid effort and outcome states distinguishable."""
        surveys, detectors = _frames(
            [
                _survey("S1", "W1", "10"),
                _survey("S2", "W1", "0"),
                _survey("S3", "W2", ""),
                _survey("S4", "W2", "bad"),
                _survey("S5", "W2", "-2"),
                _survey("S6", "W2", "5"),
                _survey("S7", "W3", "0"),
                _survey("S8", "W4", "NA"),
                _survey("S9", "W5", "invalid"),
                _survey("S10", "W6", "-1"),
            ],
            [
                _detector("S1", "SP01", "true", "2"),
                _detector("S1", "SP02", "false", "-1"),
                _detector("S1", "SP03", "NA", "NA"),
                _detector("S2", "SP01", "1", "4"),
                _detector("S3", "SP01", "1", "2"),
                _detector("S4", "SP01", "unknown", "bad"),
                _detector("S4", "SP02", "NA", "1.5"),
                _detector("S5", "SP01", "false", "-1"),
                _detector("S6", "SP01", "0", "0"),
                _detector("S7", "SP01", "1", "1"),
                _detector("S8", "SP01", "true", "2"),
                _detector("S9", "SP01", "true", "3"),
                _detector("S10", "SP01", "true", "4"),
            ],
        )

        result = analyze_frames(surveys, detectors)

        wave_one = _wave_row(result, "W1")
        self.assertEqual(wave_one["positive_reported_detection_keys"], 2)
        self.assertEqual(wave_one["negative_reported_detection_keys"], 1)
        self.assertEqual(wave_one["missing_reported_detection_keys"], 1)
        self.assertEqual(wave_one["valid_event_count_keys"], 2)
        self.assertEqual(wave_one["negative_event_count_keys"], 1)
        self.assertEqual(wave_one["missing_event_count_keys"], 1)
        self.assertEqual(wave_one["event_count_sum"], 6)
        self.assertEqual(wave_one["positive_keys_in_rate_numerator"], 1)
        self.assertEqual(wave_one["positive_flag_rate_effort_minutes"], 10)
        self.assertAlmostEqual(
            wave_one["qualified_active_monitoring_minutes"], 10
        )
        self.assertAlmostEqual(
            wave_one["qualified_active_monitoring_hours"], 10 / 60
        )
        self.assertAlmostEqual(
            wave_one["positive_flag_rate_effort_hours"], 10 / 60
        )
        self.assertAlmostEqual(
            wave_one["positive_flag_rate_per_active_hour"], 6.0
        )
        self.assertAlmostEqual(
            wave_one["event_count_rate_per_active_hour"], 12.0
        )

        wave_two = _wave_row(result, "W2")
        self.assertEqual(wave_two["missing_active_minutes_survey_count"], 1)
        self.assertEqual(wave_two["invalid_active_minutes_survey_count"], 1)
        self.assertEqual(wave_two["negative_active_minutes_survey_count"], 1)
        self.assertEqual(wave_two["positive_reported_detection_keys"], 1)
        self.assertEqual(wave_two["invalid_reported_detection_keys"], 1)
        self.assertEqual(wave_two["negative_event_count_keys"], 1)
        self.assertEqual(wave_two["invalid_event_count_keys"], 2)
        self.assertEqual(wave_two["positive_flag_rate_per_active_hour"], 0)
        self.assertEqual(wave_two["event_count_rate_per_active_hour"], 0)

        for wave in ("W3", "W4", "W5", "W6"):
            row = _wave_row(result, wave)
            self.assertTrue(
                pd.isna(row["positive_flag_rate_per_active_hour"])
            )
            self.assertTrue(pd.isna(row["event_count_rate_per_active_hour"]))
            self.assertEqual(row["positive_reported_detection_keys"], 1)

    def test_no_detector_rows_are_not_treated_as_negative_flags(self):
        """Separate an observed zero rate from surveys with no detector rows."""
        surveys, detectors = _frames(
            [
                _survey("S1", "W1"),
                _survey("S2", "W1"),
                _survey("S3", "W2"),
            ],
            [_detector("S1", "SP01", "false", "0")],
        )

        result = analyze_frames(surveys, detectors)

        wave_one = _wave_row(result, "W1")
        self.assertEqual(wave_one["negative_reported_detection_keys"], 1)
        self.assertEqual(wave_one["surveys_without_detector_output_rows"], 1)
        self.assertEqual(wave_one["positive_flag_rate_per_active_hour"], 0)
        wave_two = _wave_row(result, "W2")
        self.assertEqual(wave_two["matched_detector_key_count"], 0)
        self.assertEqual(wave_two["surveys_without_detector_output_rows"], 1)
        self.assertTrue(
            pd.isna(wave_two["positive_flag_rate_per_active_hour"])
        )

    def test_wave_labels_normalize_case_and_whitespace_without_mutation(self):
        """Group equivalent wave spellings while preserving source and unknown labels."""
        original_labels = ["w0", " W0 ", "W0 ", "W0", "unknown-label "]
        surveys, detectors = _frames(
            [
                _survey("S1", original_labels[0]),
                _survey("S2", original_labels[1]),
                _survey("S3", original_labels[2]),
                _survey("S4", original_labels[3]),
                _survey("S5", original_labels[4]),
            ],
            [
                _detector("S1", "SP01", "1", "1"),
                _detector("S2", "SP01", "1", "1"),
                _detector("S3", "SP01", "1", "1"),
                _detector("S4", "SP01", "1", "1"),
                _detector("S5", "SP01", "1", "1"),
            ],
        )

        result = analyze_frames(surveys, detectors)

        self.assertEqual(surveys["wave"].tolist(), original_labels)
        expected_waves = {"W0", "UNKNOWN-LABEL"}
        self.assertEqual(set(result.wave_summary["wave"]), expected_waves)
        self.assertEqual(set(result.species_wave_summary["wave"]), expected_waves)
        environmental_waves = result.environmental_analysis.loc[
            result.environmental_analysis["scope"] == "wave", "wave"
        ]
        self.assertEqual(set(environmental_waves), expected_waves)
        self.assertEqual(_wave_row(result, "W0")["survey_count"], 4)

        mapping = {
            entry["original_label"]: (
                entry["normalized_label"],
                entry["source_row_count"],
            )
            for entry in result.metadata["wave_label_mapping"]
        }
        self.assertEqual(
            mapping,
            {
                "w0": ("W0", 1),
                " W0 ": ("W0", 1),
                "W0 ": ("W0", 1),
                "W0": ("W0", 1),
                "unknown-label ": ("UNKNOWN-LABEL", 1),
            },
        )
        report = render_report(result)
        self.assertIn('`" W0 "`', report)
        self.assertIn('`"unknown-label "`', report)

    def test_wave_species_and_environmental_partitions(self):
        """Keep wave/species partitions exact and correlate only qualified rates."""
        surveys, detectors = _frames(
            [
                _survey("S1", "W1", "10", "1"),
                _survey("S2", "W2", "10", "2"),
                _survey("S3", "W2", "10", "3"),
            ],
            [
                _detector("S1", "SP-A", "0", "0"),
                _detector("S2", "SP-A", "1", "2"),
                _detector("S2", "SP-B", "true", "4"),
                _detector("S3", "SP-A", "1", "4"),
            ],
        )

        result = analyze_frames(surveys, detectors)

        wave_one = _wave_row(result, "W1")
        wave_two = _wave_row(result, "W2")
        self.assertEqual(wave_one["negative_reported_detection_keys"], 1)
        self.assertEqual(wave_one["positive_reported_detection_keys"], 0)
        self.assertEqual(wave_two["positive_reported_detection_keys"], 3)
        self.assertEqual(wave_two["event_count_sum"], 10)

        species = result.species_wave_summary.set_index(
            ["species_id", "wave"]
        )
        self.assertEqual(
            species.loc[("SP-A", "W1"), "negative_reported_detection_keys"],
            1,
        )
        self.assertAlmostEqual(
            species.loc[
                ("SP-A", "W1"), "qualified_active_monitoring_minutes"
            ],
            10,
        )
        self.assertAlmostEqual(
            species.loc[
                ("SP-A", "W1"), "qualified_active_monitoring_hours"
            ],
            10 / 60,
        )
        self.assertEqual(
            species.loc[("SP-A", "W2"), "positive_reported_detection_keys"],
            2,
        )
        self.assertEqual(
            species.loc[("SP-B", "W2"), "event_count_sum"], 4
        )

        overall_noise = result.environmental_analysis.loc[
            (result.environmental_analysis["scope"] == "overall")
            & (
                result.environmental_analysis["environmental_variable"]
                == "noise_index"
            )
        ].iloc[0]
        self.assertEqual(
            overall_noise["positive_flag_rate_pair_count"], 3
        )
        self.assertAlmostEqual(
            overall_noise[
                "pearson_r_environment_vs_event_count_rate_per_active_hour"
            ],
            0.6546536707079772,
        )

    def test_run_analysis_writes_only_the_four_requested_outputs(self):
        """Write requested reports separately while leaving both input files intact."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            output_dir = root / "outputs" / "sampling_analysis"
            data_dir.mkdir()
            surveys, detectors = _frames(
                [_survey("S1")],
                [_detector("S1", "SP01", "1", "2")],
            )
            survey_path = data_dir / "surveys.csv"
            detector_path = data_dir / "detector_outputs.csv"
            reference_path = data_dir / "reference_occupancy.csv"
            surveys.to_csv(survey_path, index=False)
            detectors.to_csv(detector_path, index=False)
            reference_path.write_text(
                "occupied\nBLIND_REFERENCE_SENTINEL\n", encoding="utf-8"
            )
            original_bytes = {
                survey_path: survey_path.read_bytes(),
                detector_path: detector_path.read_bytes(),
            }

            result = run_analysis(data_dir, output_dir)

            expected = {
                "wave_summary.csv",
                "species_wave_summary.csv",
                "environmental_analysis.csv",
                "sampling_analysis_report.md",
            }
            self.assertEqual(
                {path.name for path in output_dir.iterdir()}, expected
            )
            for path, content in original_bytes.items():
                self.assertEqual(path.read_bytes(), content)
            report = (output_dir / "sampling_analysis_report.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("not-conducted occasions cannot be inferred", report)
            self.assertIn("no matching survey record", report)
            self.assertIn("per active hour", report)
            self.assertIn("Qualified active monitoring effort", report)
            self.assertNotIn("BLIND_REFERENCE_SENTINEL", report)
            self.assertEqual(
                result.metadata["global_metrics"][
                    "positive_reported_detection_keys"
                ],
                1,
            )
            with (output_dir / "wave_summary.csv").open(
                "r", newline="", encoding="utf-8"
            ) as source:
                written = list(csv.DictReader(source))
            self.assertEqual(len(written), 1)
            self.assertEqual(
                written[0]["positive_reported_detection_keys"], "1"
            )


if __name__ == "__main__":
    unittest.main()
