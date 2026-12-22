"""Tests for budget-constrained selection of candidate-supported field sites."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from field_optimization import (
    CANDIDATE_REQUIRED_COLUMNS,
    RESOURCE_BUDGET,
    REGION_ORDER,
    SELECTED_COLUMNS,
    optimize_sites,
    render_report,
    run_optimization,
)
from occupancy_model import SITE_COLUMNS, SPECIES_COLUMNS


def _candidate(
    site_id,
    species_id="SP01",
    wave="W0",
    survey_count=2,
    negative_count=None,
):
    """Create one complete repeated explicit-negative follow-up signal."""
    negatives = survey_count if negative_count is None else negative_count
    return {
        "site_id": site_id,
        "species_id": species_id,
        "wave": wave,
        "survey_count": survey_count,
        "expected_survey_species_keys": survey_count,
        "detector_keys_present": survey_count,
        "missing_detector_key_count": 0,
        "conflicting_detector_key_count": 0,
        "unknown_observation_key_count": 0,
        "positive_reported_detection_count": 0,
        "negative_reported_detection_count": negatives,
        "missing_reported_detection_count": 0,
        "invalid_reported_detection_count": 0,
        "qualified_effort_flag_count": survey_count,
        "qualified_effort_minutes": survey_count * 30,
        "complete_observed_non_detection_history": True,
    }


def _site(site_id, region, cost):
    """Create a site row with its actual cost field and inspected schema."""
    return {
        "site_id": site_id,
        "region": region,
        "elevation_m": "100",
        "initial_canopy": "0.5",
        "initial_isolation": "0.2",
        "audit_cost": str(cost),
    }


def _species(species_id, weight):
    """Create a species row with a conservation weight for scoring."""
    return {
        "species_id": species_id,
        "guild": "guild-a",
        "audio_suitability": "0.5",
        "camera_suitability": "0.5",
        "conservation_weight": str(weight),
    }


def _frames(candidate_rows, site_rows, species_rows):
    """Build DataFrames that preserve the checked source column order."""
    return (
        pd.DataFrame(candidate_rows, columns=CANDIDATE_REQUIRED_COLUMNS),
        pd.DataFrame(site_rows, columns=SITE_COLUMNS),
        pd.DataFrame(species_rows, columns=SPECIES_COLUMNS),
    )


def _regional_fixture(cost=5):
    """Create three candidates per region so the budget binds at six sites."""
    sites = []
    candidates = []
    for region, prefix in zip(REGION_ORDER, ("N", "C", "S")):
        for letter in ("A", "B", "C"):
            site_id = "{}-{}".format(prefix, letter)
            sites.append(_site(site_id, region, cost))
            candidates.append(_candidate(site_id))
    species = [
        _species("SP01", 4),
        _species("SP02", 1),
        _species("SP03", 2),
    ]
    return _frames(candidates, sites, species)


class FieldOptimizationTests(unittest.TestCase):
    """Check actual-cost selection, regional quotas, score transparency, and safety."""

    def test_selects_two_per_region_under_actual_cost_budget(self):
        """Enforce six regional minimums without exceeding the resource cap."""
        candidates, sites, species = _regional_fixture(cost=5)

        result = optimize_sites(candidates, sites, species)
        selected = result.selected_sites

        self.assertTrue(result.diagnostics["feasible"])
        self.assertEqual(len(selected), 6)
        self.assertEqual(selected["audit_cost"].sum(), RESOURCE_BUDGET)
        self.assertEqual(
            selected["region"].value_counts().to_dict(),
            {"NORTH": 2, "CENTRAL": 2, "SOUTH": 2},
        )
        self.assertTrue(selected["selection_reason"].str.contains("Follow-up signal only").all())
        self.assertTrue(selected["prioritization_score"].between(0, 100).all())

    def test_score_rewards_evidence_coverage_and_conservation_weight(self):
        """Use site evidence volume, distinct species, and source weights."""
        candidates, sites, species = _regional_fixture(cost=5)
        extra_rows = [
            _candidate("N-A", "SP02", wave="W1", survey_count=4),
            _candidate("N-A", "SP03", wave="W2", survey_count=4),
        ]
        candidates = pd.concat(
            [
                candidates,
                pd.DataFrame(extra_rows, columns=CANDIDATE_REQUIRED_COLUMNS),
            ],
            ignore_index=True,
        )

        result = optimize_sites(candidates, sites, species)
        scored = result.scored_sites.set_index("site_id")

        self.assertGreater(
            scored.loc["N-A", "candidate_signal_count"],
            scored.loc["N-B", "candidate_signal_count"],
        )
        self.assertEqual(scored.loc["N-A", "distinct_candidate_species_count"], 3)
        self.assertEqual(scored.loc["N-A", "conservation_weight_sum"], 7)
        self.assertGreater(
            scored.loc["N-A", "prioritization_score"],
            scored.loc["N-B", "prioritization_score"],
        )
        self.assertIn("candidate_signal_count", result.selected_sites.columns)

    def test_actual_site_cost_overrides_any_candidate_cost(self):
        """Use audit_cost from sites.csv rather than any candidate column."""
        candidates, sites, species = _regional_fixture(cost=5)
        candidates["audit_cost"] = 1
        candidates["region"] = "NOT-A-SOURCE-REGION"
        sites.loc[sites["site_id"] == "N-A", "audit_cost"] = "2"

        result = optimize_sites(candidates, sites, species)
        selected_site = result.selected_sites.set_index("site_id").loc["N-A"]

        self.assertEqual(selected_site["audit_cost"], 2)
        self.assertEqual(selected_site["region"], "NORTH")
        self.assertLessEqual(
            result.diagnostics["selected_total_audit_cost"],
            RESOURCE_BUDGET,
        )

    def test_sites_without_candidate_evidence_are_not_selected(self):
        """Keep cost-only sites out of the eligible candidate pool."""
        candidates, sites, species = _regional_fixture(cost=1)
        sites = pd.concat(
            [
                sites,
                pd.DataFrame(
                    [_site("NO-EVIDENCE", "NORTH", 1)],
                    columns=SITE_COLUMNS,
                ),
            ],
            ignore_index=True,
        )

        result = optimize_sites(candidates, sites, species)

        self.assertNotIn("NO-EVIDENCE", set(result.selected_sites["site_id"]))
        self.assertIn(
            "NO-EVIDENCE",
            result.diagnostics["site_ids_without_eligible_candidate_evidence"],
        )

    def test_infeasible_regional_minimum_returns_no_selection(self):
        """Report infeasibility rather than filling a region without evidence."""
        sites = [
            _site("N1", "NORTH", 1),
            _site("N2", "NORTH", 1),
            _site("C1", "CENTRAL", 1),
            _site("C2", "CENTRAL", 1),
            _site("S1", "SOUTH", 1),
        ]
        candidates = [
            _candidate(site["site_id"]) for site in sites
        ]
        candidate_frame, site_frame, species_frame = _frames(
            candidates, sites, [_species("SP01", 1)]
        )

        result = optimize_sites(candidate_frame, site_frame, species_frame)
        report = render_report(result)

        self.assertFalse(result.diagnostics["feasible"])
        self.assertTrue(result.selected_sites.empty)
        self.assertEqual(
            result.diagnostics["regions_below_minimum"], ["SOUTH"]
        )
        self.assertIn("Infeasible", report)

    def test_infeasible_minimum_cost_over_budget_returns_no_selection(self):
        """Check feasibility against actual costs before running selection."""
        sites = [
            _site("{}{}".format(prefix, index), region, 6)
            for region, prefix in zip(REGION_ORDER, ("N", "C", "S"))
            for index in (1, 2)
        ]
        candidates = [
            _candidate(site["site_id"]) for site in sites
        ]
        candidate_frame, site_frame, species_frame = _frames(
            candidates, sites, [_species("SP01", 1)]
        )

        result = optimize_sites(candidate_frame, site_frame, species_frame)

        self.assertFalse(result.diagnostics["feasible"])
        self.assertTrue(result.selected_sites.empty)
        self.assertEqual(result.diagnostics["minimum_quota_cost_total"], 36)

    def test_invalid_candidate_signal_is_excluded_and_reported(self):
        """Do not prioritize a candidate row that has unknown detector keys."""
        candidates, sites, species = _regional_fixture(cost=1)
        candidates.loc[0, "unknown_observation_key_count"] = 1

        result = optimize_sites(candidates, sites, species)

        self.assertEqual(
            result.diagnostics[
                "candidate_rows_rejected_for_evidence_or_key_criteria"
            ],
            1,
        )
        self.assertNotIn("N-A", set(result.scored_sites["site_id"]))

    def test_exact_signal_duplicates_collapse_and_conflicts_are_excluded(self):
        """Count exact repeats once and exclude conflicting site-species-wave keys."""
        candidates, sites, species = _regional_fixture(cost=1)
        exact_repeat = candidates.loc[
            (candidates["site_id"] == "N-A")
            & (candidates["species_id"] == "SP01")
        ].iloc[0].copy()
        conflict = candidates.loc[
            (candidates["site_id"] == "N-B")
            & (candidates["species_id"] == "SP01")
        ].iloc[0].copy()
        conflict["qualified_effort_minutes"] += 1
        candidates = pd.concat(
            [
                candidates,
                pd.DataFrame(
                    [exact_repeat, conflict],
                    columns=CANDIDATE_REQUIRED_COLUMNS,
                ),
            ],
            ignore_index=True,
        )

        result = optimize_sites(candidates, sites, species)

        self.assertEqual(
            result.diagnostics["exact_duplicate_candidate_rows_removed"], 1
        )
        self.assertEqual(
            result.diagnostics["conflicting_candidate_key_groups_excluded"], 1
        )
        self.assertEqual(
            result.scored_sites.set_index("site_id").loc[
                "N-A", "candidate_signal_count"
            ],
            1,
        )
        self.assertNotIn("N-B", set(result.scored_sites["site_id"]))

    def test_empty_eligible_evidence_is_reported_as_infeasible(self):
        """Keep all catalog sites unselected when no candidate evidence qualifies."""
        _, sites, species = _regional_fixture(cost=1)
        candidates = pd.DataFrame(columns=CANDIDATE_REQUIRED_COLUMNS)

        result = optimize_sites(candidates, sites, species)
        report = render_report(result)

        self.assertFalse(result.diagnostics["feasible"])
        self.assertTrue(result.selected_sites.empty)
        self.assertEqual(
            result.diagnostics["site_catalog_records_without_eligible_candidate_evidence"],
            len(sites),
        )
        self.assertIn("infeasible", report.lower())

    def test_ties_resolve_lexicographically_after_coverage_and_cost(self):
        """Choose stable IDs when all scores, coverage, and costs are equal."""
        candidates, sites, species = _regional_fixture(cost=5)

        result = optimize_sites(candidates, sites, species)

        selected_ids = set(result.selected_sites["site_id"])
        self.assertEqual(
            selected_ids,
            {"N-A", "N-B", "C-A", "C-B", "S-A", "S-B"},
        )

    def test_run_writes_outputs_and_preserves_input_files(self):
        """Write only the requested outputs and preserve candidate and catalogs."""
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_dir = root / "data"
            data_dir.mkdir()
            candidate_path = root / "candidates.csv"
            output_dir = root / "outputs" / "field_optimization"
            candidates, sites, species = _regional_fixture(cost=5)
            candidates = pd.concat(
                [
                    candidates,
                    pd.DataFrame(
                        [_candidate("UNKNOWN-SITE")],
                        columns=CANDIDATE_REQUIRED_COLUMNS,
                    ),
                ],
                ignore_index=True,
            )
            sites = pd.concat(
                [
                    sites,
                    pd.DataFrame(
                        [_site("NO-EVIDENCE", "NORTH", 1)],
                        columns=SITE_COLUMNS,
                    ),
                ],
                ignore_index=True,
            )
            input_frames = {
                candidate_path: candidates,
                data_dir / "sites.csv": sites,
                data_dir / "species.csv": species,
            }
            original_bytes = {}
            for path, frame in input_frames.items():
                frame.to_csv(path, index=False)
                original_bytes[path] = path.read_bytes()

            result = run_optimization(data_dir, candidate_path, output_dir)

            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {"selected_sites.csv", "optimization_report.md"},
            )
            for path, content in original_bytes.items():
                self.assertEqual(path.read_bytes(), content)
            report = (output_dir / "optimization_report.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("30 resource units", report)
            self.assertIn("equal-weight", report)
            self.assertIn("not confirmed occupancy", report)
            self.assertIn("NO-EVIDENCE", report)
            self.assertIn("UNKNOWN-SITE", report)
            self.assertEqual(list(result.selected_sites.columns), list(SELECTED_COLUMNS))
            self.assertFalse((data_dir / "reference_occupancy.csv").exists())


if __name__ == "__main__":
    unittest.main()
