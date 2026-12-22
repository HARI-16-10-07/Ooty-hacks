"""Tests for a conservative, label-free ecological observation baseline."""

import csv
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from occupancy_model import (
    DETECTOR_COLUMNS,
    HABITAT_COLUMNS,
    SITE_COLUMNS,
    SPECIES_COLUMNS,
    SURVEY_COLUMNS,
    analyze_frames,
    render_report,
    run_analysis,
)


def _survey(
    survey_id,
    site_id="SITE-1",
    wave="W0",
    active_minutes="10",
    noise_index="0.5",
):
    """Create one survey row with explicit effort and environmental values."""
    return {
        "survey_id": survey_id,
        "site_id": site_id,
        "wave": wave,
        "replicate": "1",
        "modality": "audio",
        "scheduled_minutes": "60",
        "active_minutes": active_minutes,
        "noise_index": noise_index,
        "obstruction_index": "0.2",
        "rain_index": "0.1",
        "firmware": "v1",
        "time_of_day": "night",
    }


def _detector(survey_id, species_id="SP-1", reported_detection="0"):
    """Create a detector row without assigning meaning to score or count."""
    return {
        "survey_id": survey_id,
        "species_id": species_id,
        "reported_detection": reported_detection,
        "model_score": "0.5",
        "event_count": "0",
    }


def _habitat(site_id="SITE-1", wave="W0", canopy_fraction="0.7"):
    """Create one site-wave habitat record with no inferred domain limits."""
    return {
        "site_id": site_id,
        "wave": wave,
        "canopy_fraction": canopy_fraction,
        "fragmentation": "0.2",
        "disturbance_index": "0.3",
        "water_availability": "0.4",
    }


def _site(site_id="SITE-1"):
    """Create one site metadata record for exact-key covariate joins."""
    return {
        "site_id": site_id,
        "region": "north",
        "elevation_m": "100",
        "initial_canopy": "0.8",
        "initial_isolation": "0.1",
        "audit_cost": "5",
    }


def _species(species_id="SP-1"):
    """Create one species metadata record using the inspected source schema."""
    return {
        "species_id": species_id,
        "guild": "guild-a",
        "audio_suitability": "0.8",
        "camera_suitability": "0.4",
        "conservation_weight": "2",
    }


def _frames(
    surveys,
    detectors,
    habitats=None,
    sites=None,
    species=None,
):
    """Build DataFrames with the actual dataset column order."""
    return (
        pd.DataFrame(surveys, columns=SURVEY_COLUMNS),
        pd.DataFrame(detectors, columns=DETECTOR_COLUMNS),
        pd.DataFrame(
            habitats if habitats is not None else [_habitat()],
            columns=HABITAT_COLUMNS,
        ),
        pd.DataFrame(sites if sites is not None else [_site()], columns=SITE_COLUMNS),
        pd.DataFrame(
            species if species is not None else [_species()],
            columns=SPECIES_COLUMNS,
        ),
    )


def _group(result, site_id="SITE-1", species_id="SP-1", wave="W0"):
    """Return one site-species-wave row for focused assertions."""
    selected = result.baseline.loc[
        (result.baseline["site_id"] == site_id)
        & (result.baseline["species_id"] == species_id)
        & (result.baseline["wave"] == wave)
    ]
    return selected.iloc[0]


class OccupancyObservationBaselineTests(unittest.TestCase):
    """Verify that missing data stays unknown and no occupancy model is implied."""

    def test_missing_detector_keys_remain_unknown_not_negative(self):
        """Do not convert an absent survey-species row into a zero flag."""
        frames = _frames(
            [_survey("S1"), _survey("S2")],
            [_detector("S1", reported_detection="0")],
        )

        result = analyze_frames(*frames)
        row = _group(result)

        self.assertEqual(row["expected_survey_species_keys"], 2)
        self.assertEqual(row["detector_keys_present"], 1)
        self.assertEqual(row["missing_detector_key_count"], 1)
        self.assertEqual(row["negative_reported_detection_count"], 1)
        self.assertEqual(row["positive_reported_detection_count"], 0)
        self.assertEqual(row["unknown_observation_key_count"], 1)
        self.assertEqual(
            row["observation_signal"],
            "no_positive_in_available_rows_unknowns_remain",
        )
        self.assertTrue(result.candidates.empty)

    def test_complete_explicit_non_detections_are_follow_up_signals_only(self):
        """Require complete keys, explicit negatives, and positive survey effort."""
        frames = _frames(
            [
                _survey("S1", active_minutes="10"),
                _survey("S2", active_minutes="20"),
            ],
            [
                _detector("S1", reported_detection="0"),
                _detector("S2", reported_detection="false"),
            ],
        )

        result = analyze_frames(*frames)
        row = _group(result)

        self.assertTrue(row["complete_observed_non_detection_history"])
        self.assertEqual(row["observation_signal"], "complete_observed_non_detection_history")
        self.assertEqual(row["negative_reported_detection_count"], 2)
        self.assertEqual(row["qualified_effort_minutes"], 30)
        self.assertAlmostEqual(row["positive_flags_per_active_hour"], 0)
        self.assertEqual(len(result.candidates), 1)
        self.assertIn("prior occupancy is unverified", result.candidates.iloc[0]["candidate_interpretation"])
        self.assertNotIn("true_absence", result.candidates.columns)

    def test_single_survey_non_detection_is_not_a_candidate(self):
        """Require repeated visits before a complete negative history is listed."""
        frames = _frames(
            [_survey("S1")],
            [_detector("S1", reported_detection="0")],
        )

        result = analyze_frames(*frames)
        row = _group(result)

        self.assertTrue(row["complete_observed_non_detection_history"])
        self.assertEqual(row["survey_count"], 1)
        self.assertTrue(result.candidates.empty)

    def test_missing_invalid_flags_and_unqualified_effort_are_not_candidates(self):
        """Keep missing flags and zero/missing effort distinct from negatives."""
        frames = _frames(
            [
                _survey("S1", active_minutes="0"),
                _survey("S2", active_minutes="NA"),
                _survey("S3", active_minutes="bad"),
            ],
            [
                _detector("S1", reported_detection="0"),
                _detector("S2", reported_detection="NA"),
                _detector("S3", reported_detection="unknown"),
            ],
        )

        result = analyze_frames(*frames)
        row = _group(result)

        self.assertEqual(row["negative_reported_detection_count"], 1)
        self.assertEqual(row["missing_reported_detection_count"], 1)
        self.assertEqual(row["invalid_reported_detection_count"], 1)
        self.assertEqual(row["unqualified_effort_flag_count"], 1)
        self.assertEqual(row["unknown_observation_key_count"], 3)
        self.assertFalse(row["complete_observed_non_detection_history"])
        self.assertTrue(pd.isna(row["positive_flags_per_active_hour"]))
        self.assertTrue(result.candidates.empty)

    def test_conflicting_detector_duplicates_are_unknown(self):
        """Exclude all conflicting outcome values and retain one unknown key."""
        frames = _frames(
            [_survey("S1")],
            [
                _detector("S1", reported_detection="0"),
                _detector("S1", reported_detection="1"),
            ],
        )

        result = analyze_frames(*frames)
        row = _group(result)

        self.assertEqual(
            result.diagnostics["duplicates"]["detector_outputs.csv"][
                "conflicting_duplicate_groups"
            ],
            1,
        )
        self.assertEqual(row["detector_keys_present"], 1)
        self.assertEqual(row["conflicting_detector_key_count"], 1)
        self.assertEqual(row["positive_reported_detection_count"], 0)
        self.assertEqual(row["negative_reported_detection_count"], 0)
        self.assertEqual(row["unknown_observation_key_count"], 1)
        self.assertTrue(result.candidates.empty)

    def test_exact_duplicates_and_wave_normalization_do_not_mutate_inputs(self):
        """Collapse exact repeats for metrics while preserving source spellings."""
        source_surveys = [
            _survey("S1", wave="w0"),
            _survey("S1", wave="w0"),
            _survey("S2", wave=" W0 "),
        ]
        source_detectors = [
            _detector("S1", reported_detection="false"),
            _detector("S1", reported_detection="false"),
            _detector("S2", reported_detection="0"),
        ]
        frames = _frames(source_surveys, source_detectors)
        original_survey_waves = frames[0]["wave"].tolist()
        original_detector_rows = frames[1].copy(deep=True)

        result = analyze_frames(*frames)
        row = _group(result)

        self.assertEqual(frames[0]["wave"].tolist(), original_survey_waves)
        pd.testing.assert_frame_equal(frames[1], original_detector_rows)
        self.assertEqual(row["survey_count"], 2)
        self.assertEqual(row["detector_keys_present"], 2)
        self.assertEqual(row["wave"], "W0")
        self.assertEqual(
            result.diagnostics["duplicates"]["detector_outputs.csv"][
                "exact_duplicate_rows_removed"
            ],
            1,
        )

    def test_exact_ids_and_species_catalog_limit_detector_matches(self):
        """Leave whitespace-altered IDs and unlisted species unmatched."""
        frames = _frames(
            [_survey("S1")],
            [
                _detector(" S1", species_id="SP-1", reported_detection="1"),
                _detector("S1", species_id="SP-X", reported_detection="1"),
            ],
        )

        result = analyze_frames(*frames)
        row = _group(result)
        coverage = result.diagnostics["detector_coverage"]

        self.assertEqual(row["positive_reported_detection_count"], 0)
        self.assertEqual(row["missing_detector_key_count"], 1)
        self.assertEqual(coverage["unique_keys_without_matching_source_survey"], 1)
        self.assertEqual(coverage["unique_keys_with_unlisted_species"], 1)

    def test_covariates_are_joined_without_imputation(self):
        """Expose documented covariates and leave missing values unavailable."""
        frames = _frames(
            [_survey("S1", noise_index="0.25")],
            [_detector("S1", reported_detection="1")],
            habitats=[_habitat(canopy_fraction="NA")],
        )

        result = analyze_frames(*frames)
        row = _group(result)

        self.assertAlmostEqual(row["mean_noise_index"], 0.25)
        self.assertTrue(pd.isna(row["canopy_fraction"]))
        self.assertEqual(row["missing_noise_index_count"], 0)
        self.assertEqual(row["region"], "north")
        self.assertEqual(row["guild"], "guild-a")
        self.assertFalse(result.diagnostics["occupancy_probability_estimated"])
        self.assertFalse(result.diagnostics["detection_probability_estimated"])

    def test_required_column_order_is_checked(self):
        """Fail visibly on schema drift rather than silently dropping fields."""
        frames = list(_frames([_survey("S1")], [_detector("S1")]))
        frames[0] = frames[0].drop(columns=["wave"])

        with self.assertRaisesRegex(ValueError, "schema mismatch"):
            analyze_frames(*frames)

    def test_run_writes_outputs_without_reference_file_and_preserves_inputs(self):
        """Run with only five inputs and write four separate outputs."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            output_dir = root / "outputs" / "occupancy_analysis"
            data_dir.mkdir()
            frames = _frames(
                [_survey("S1"), _survey("S2")],
                [
                    _detector("S1", reported_detection="0"),
                    _detector("S2", reported_detection="false"),
                ],
            )
            frame_by_name = {
                "surveys.csv": frames[0],
                "detector_outputs.csv": frames[1],
                "habitat_by_wave.csv": frames[2],
                "sites.csv": frames[3],
                "species.csv": frames[4],
            }
            original_bytes = {}
            for name, frame in frame_by_name.items():
                path = data_dir / name
                frame.to_csv(path, index=False)
                original_bytes[path] = path.read_bytes()

            result = run_analysis(data_dir, output_dir)

            expected_outputs = {
                "site_species_wave_baseline.csv",
                "potential_ghost_population_candidates.csv",
                "occupancy_analysis_diagnostics.json",
                "occupancy_analysis_report.md",
            }
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                expected_outputs,
            )
            for path, content in original_bytes.items():
                self.assertEqual(path.read_bytes(), content)
            self.assertFalse(
                (data_dir / "reference_occupancy.csv").exists()
            )
            self.assertFalse(
                result.diagnostics["reference_occupancy_opened_or_used"]
            )
            report = render_report(result)
            self.assertIn("No occupancy model", report)
            self.assertIn("Missing detector keys remain unknown", report)
            self.assertIn("prior occupancy", report)
            with (output_dir / "site_species_wave_baseline.csv").open(
                "r", newline="", encoding="utf-8"
            ) as source:
                written = list(csv.DictReader(source))
            self.assertEqual(len(written), 1)
            self.assertEqual(written[0]["negative_reported_detection_count"], "2")


if __name__ == "__main__":
    unittest.main()
