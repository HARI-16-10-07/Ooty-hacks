"""Optimize field follow-up sites under a regional and resource budget.

Only complete, repeated non-detection follow-up signals from
``occupancy_analysis`` are eligible. Candidate signals are not interpreted as
confirmed occupancy or extinction. Site costs and regions come from
``sites.csv``; conservation weights come from ``species.csv``. No reference
occupancy data is accessed.
"""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from occupancy_model import SITE_COLUMNS, SPECIES_COLUMNS


RESOURCE_BUDGET = 30
REGION_ORDER = ("NORTH", "CENTRAL", "SOUTH")
MINIMUM_SITES_PER_REGION = 2
CANDIDATE_REQUIRED_COLUMNS = (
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
    "qualified_effort_flag_count",
    "qualified_effort_minutes",
    "complete_observed_non_detection_history",
)
SELECTED_COLUMNS = (
    "selection_rank",
    "site_id",
    "region",
    "audit_cost",
    "prioritization_score",
    "evidence_strength_score",
    "species_coverage_score",
    "conservation_priority_score",
    "candidate_signal_count",
    "distinct_candidate_species_count",
    "candidate_wave_count",
    "candidate_negative_observation_count",
    "conservation_weight_sum",
    "species_with_known_conservation_weight",
    "candidate_species_ids",
    "selection_reason",
)


@dataclass(frozen=True)
class _Selection:
    """Keep the optimization state needed for exact dynamic programming."""

    score: float
    site_ids: Tuple[str, ...]
    species_ids: FrozenSet[str]
    signal_count: int


@dataclass
class FieldOptimization:
    """Contain selected sites, scored eligible sites, and feasibility evidence."""

    selected_sites: pd.DataFrame
    scored_sites: pd.DataFrame
    diagnostics: Dict[str, object]


def _is_missing(value: object) -> bool:
    """Recognize blank and common null-like tokens without changing source text."""
    return value is None or str(value).strip().upper() in {
        "",
        "NA",
        "N/A",
        "NULL",
        "NAN",
        "NONE",
    }


def _read_csv(path: Path, expected_columns: Sequence[str]) -> pd.DataFrame:
    """Read an input as text and validate its documented CSV schema."""
    if not path.is_file():
        raise FileNotFoundError("Required input file does not exist: {}".format(path))
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        header = next(csv.reader(source), None)
    if header is None:
        raise ValueError("{} has no header row.".format(path.name))
    if len(set(header)) != len(header):
        raise ValueError("{} has duplicate column names.".format(path.name))
    missing = sorted(set(expected_columns).difference(header))
    if missing:
        raise ValueError(
            "{} is missing required columns: {}".format(
                path.name, ", ".join(missing)
            )
        )
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        encoding="utf-8-sig",
    )


def _numeric_series(values: pd.Series) -> pd.Series:
    """Parse finite numeric values and leave malformed or null-like cells missing."""
    missing = values.map(_is_missing)
    parsed = pd.to_numeric(values.mask(missing), errors="coerce").astype(float)
    return parsed.where(np.isfinite(parsed))


def _candidate_truth(value: object) -> bool:
    """Interpret the baseline's explicit true/false serialization conservatively."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0"):
        return False
    return False


def _validate_candidate_evidence(
    candidates: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Keep only complete repeated negative histories with qualified effort."""
    evidence = candidates.copy(deep=True)
    numeric_columns = (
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
        "qualified_effort_flag_count",
        "qualified_effort_minutes",
    )
    for column in numeric_columns:
        evidence[column] = _numeric_series(evidence[column])
    complete = evidence["complete_observed_non_detection_history"].map(
        _candidate_truth
    )
    expected = evidence["expected_survey_species_keys"].gt(0)
    checks = (
        complete
        & expected
        & evidence["survey_count"].ge(MINIMUM_SITES_PER_REGION)
        & evidence["survey_count"].eq(
            evidence["expected_survey_species_keys"]
        )
        & evidence["detector_keys_present"].eq(
            evidence["expected_survey_species_keys"]
        )
        & evidence["missing_detector_key_count"].eq(0)
        & evidence["conflicting_detector_key_count"].eq(0)
        & evidence["unknown_observation_key_count"].eq(0)
        & evidence["positive_reported_detection_count"].eq(0)
        & evidence["negative_reported_detection_count"].eq(
            evidence["expected_survey_species_keys"]
        )
        & evidence["missing_reported_detection_count"].eq(0)
        & evidence["invalid_reported_detection_count"].eq(0)
        & evidence["qualified_effort_flag_count"].eq(
            evidence["expected_survey_species_keys"]
        )
        & evidence["qualified_effort_minutes"].gt(0)
        & ~evidence["site_id"].map(_is_missing)
        & ~evidence["species_id"].map(_is_missing)
        & ~evidence["wave"].map(_is_missing)
    )
    accepted = evidence.loc[checks].copy()
    stats = {
        "candidate_rows_received": int(len(candidates)),
        "candidate_rows_rejected_for_evidence_or_key_criteria": int(
            len(candidates) - len(accepted)
        ),
    }
    return accepted, stats


def _deduplicate_candidate_signals(
    candidates: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Collapse exact site-species-wave repeats and exclude conflicting signals."""
    key_columns = ("site_id", "species_id", "wave")
    retained: List[pd.Series] = []
    exact_rows_removed = 0
    conflicting_groups = 0
    for _, group in candidates.groupby(
        list(key_columns), sort=False, dropna=False
    ):
        distinct = group.drop_duplicates(subset=list(candidates.columns))
        if len(distinct) == 1:
            retained.append(distinct.iloc[0])
            exact_rows_removed += len(group) - 1
        else:
            conflicting_groups += 1
    result = pd.DataFrame(retained, columns=candidates.columns)
    stats = {
        "exact_duplicate_candidate_rows_removed": int(exact_rows_removed),
        "conflicting_candidate_key_groups_excluded": int(conflicting_groups),
    }
    return result.reset_index(drop=True), stats


def _site_metadata(
    site_frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Validate unique site records and accept only finite whole-unit costs."""
    sites = site_frame.loc[:, list(SITE_COLUMNS)].copy()
    incomplete = sites["site_id"].map(_is_missing)
    sites = sites.loc[~incomplete].copy()
    duplicate_ids = sites.loc[
        sites["site_id"].duplicated(keep=False), "site_id"
    ].unique()
    conflicting_ids: Set[str] = set()
    retained_rows: List[pd.Series] = []
    for site_id, group in sites.groupby("site_id", sort=False, dropna=False):
        distinct = group.drop_duplicates(subset=list(SITE_COLUMNS))
        if len(distinct) == 1:
            retained_rows.append(distinct.iloc[0])
        else:
            conflicting_ids.add(str(site_id))
    unique_sites = pd.DataFrame(retained_rows, columns=SITE_COLUMNS)
    costs = _numeric_series(unique_sites["audit_cost"])
    valid_cost = costs.notna() & costs.ge(0) & costs.mod(1).eq(0)
    unique_sites["__audit_cost"] = costs
    unique_sites["__valid_audit_cost"] = valid_cost
    unique_sites["__audit_cost"] = unique_sites["__audit_cost"].where(
        valid_cost
    )
    diagnostics = {
        "source_site_rows": int(len(site_frame)),
        "unique_site_ids": int(sites["site_id"].nunique()),
        "site_rows_with_missing_id": int(incomplete.sum()),
        "conflicting_site_ids_excluded": sorted(conflicting_ids),
        "invalid_or_noninteger_cost_site_ids": sorted(
            unique_sites.loc[~valid_cost, "site_id"].tolist()
        ),
        "duplicate_site_ids": sorted(str(value) for value in duplicate_ids),
    }
    return unique_sites, diagnostics


def _species_weights(
    species_frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Resolve species weights by exact ID and mark inconsistent weights unknown."""
    species = species_frame.loc[:, list(SPECIES_COLUMNS)].copy()
    species = species.loc[~species["species_id"].map(_is_missing)].copy()
    species["__weight_numeric"] = _numeric_series(
        species["conservation_weight"]
    )
    rows: List[Dict[str, object]] = []
    conflicting: List[str] = []
    for species_id, group in species.groupby(
        "species_id", sort=False, dropna=False
    ):
        weights = group["__weight_numeric"].dropna().unique()
        if len(weights) > 1:
            conflicting.append(str(species_id))
            weight = np.nan
        else:
            weight = float(weights[0]) if len(weights) else np.nan
        rows.append(
            {
                "species_id": species_id,
                "__weight_numeric": weight,
            }
        )
    resolved = pd.DataFrame(rows, columns=("species_id", "__weight_numeric"))
    known_weights = resolved["__weight_numeric"].dropna()
    diagnostics = {
        "catalog_species_count": int(resolved["species_id"].nunique()),
        "known_conservation_weight_species_count": int(
            known_weights.size
        ),
        "catalog_conservation_weight_sum": (
            float(known_weights.sum()) if not known_weights.empty else None
        ),
        "species_with_conflicting_weights": sorted(conflicting),
    }
    return resolved, diagnostics


def _aggregate_site_evidence(
    candidates: pd.DataFrame,
    sites: pd.DataFrame,
    species_weights: pd.DataFrame,
    source_site_ids: Set[str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Aggregate eligible follow-up signals by exact site ID and catalog metadata."""
    site_lookup = sites.loc[
        sites["__valid_audit_cost"],
        ["site_id", "region", "__audit_cost"],
    ].copy()
    site_lookup = site_lookup.loc[
        site_lookup["region"].isin(REGION_ORDER)
    ].rename(columns={"region": "__region"})
    site_matched = candidates.merge(
        site_lookup,
        on="site_id",
        how="inner",
        validate="many_to_one",
    )
    evidence = site_matched.merge(
        species_weights,
        on="species_id",
        how="inner",
        validate="many_to_one",
    )
    rows: List[Dict[str, object]] = []
    for site_id, group in evidence.groupby("site_id", sort=False, dropna=False):
        species = group.drop_duplicates("species_id")
        known_weights = species["__weight_numeric"].dropna()
        rows.append(
            {
                "site_id": site_id,
                "region": group["__region"].iloc[0],
                "audit_cost": int(group["__audit_cost"].iloc[0]),
                "candidate_signal_count": int(len(group)),
                "distinct_candidate_species_count": int(
                    group["species_id"].nunique()
                ),
                "candidate_wave_count": int(group["wave"].nunique()),
                "candidate_negative_observation_count": int(
                    group["negative_reported_detection_count"].sum()
                ),
                "conservation_weight_sum": (
                    float(known_weights.sum())
                    if not known_weights.empty
                    else np.nan
                ),
                "species_with_known_conservation_weight": int(
                    known_weights.size
                ),
                "candidate_species_ids": json.dumps(
                    sorted(str(value) for value in species["species_id"]),
                    ensure_ascii=False,
                ),
                "__species_set": frozenset(
                    str(value) for value in group["species_id"].unique()
                ),
                "__all_candidate_weights_known": bool(
                    species["__weight_numeric"].notna().all()
                ),
            }
        )
    aggregated_columns = (
        "site_id",
        "region",
        "audit_cost",
        "candidate_signal_count",
        "distinct_candidate_species_count",
        "candidate_wave_count",
        "candidate_negative_observation_count",
        "conservation_weight_sum",
        "species_with_known_conservation_weight",
        "candidate_species_ids",
        "__species_set",
        "__all_candidate_weights_known",
    )
    aggregated = pd.DataFrame(rows, columns=aggregated_columns)
    eligible_site_ids = set(site_lookup["site_id"])
    candidate_site_ids = set(candidates["site_id"])
    catalog_species_ids = set(species_weights["species_id"])
    diagnostics = {
        "candidate_evidence_rows_after_validation": int(len(candidates)),
        "candidate_evidence_rows_matched_to_valid_site_cost_and_region": int(
            len(site_matched)
        ),
        "candidate_signal_rows_excluded_for_unknown_site_metadata": int(
            len(candidates) - len(site_matched)
        ),
        "candidate_signal_rows_excluded_for_unlisted_species": int(
            len(site_matched) - len(evidence)
        ),
        "candidate_site_ids_without_site_record": sorted(
            set(candidates["site_id"])
            - source_site_ids
        ),
        "candidate_site_ids_without_valid_site_metadata": sorted(
            candidate_site_ids - eligible_site_ids
        ),
        "candidate_species_ids_without_catalog_record": sorted(
            set(candidates["species_id"]) - catalog_species_ids
        ),
        "site_catalog_records_without_eligible_candidate_evidence": int(
            len(eligible_site_ids - set(aggregated["site_id"]))
        ),
        "site_ids_without_eligible_candidate_evidence": sorted(
            eligible_site_ids - set(aggregated["site_id"])
        ),
        "candidate_sites_by_region": {
            region: int(
                aggregated.loc[aggregated["region"] == region, "site_id"].nunique()
            )
            for region in REGION_ORDER
        },
    }
    return aggregated, diagnostics


def _normalize_components(
    scored: pd.DataFrame,
    total_species_count: int,
) -> pd.DataFrame:
    """Normalize evidence, species coverage, and conservation components."""
    result = scored.copy()
    max_evidence = (
        float(result["candidate_negative_observation_count"].max())
        if not result.empty
        else 0.0
    )
    result["evidence_strength_score"] = (
        result["candidate_negative_observation_count"] / max_evidence
        if max_evidence > 0
        else 0.0
    )
    result["species_coverage_score"] = (
        result["distinct_candidate_species_count"] / total_species_count
        if total_species_count > 0
        else np.nan
    )
    known_weight_rows = result.loc[
        result["__all_candidate_weights_known"]
        & result["conservation_weight_sum"].notna(),
        "conservation_weight_sum",
    ]
    if known_weight_rows.empty:
        result["conservation_priority_score"] = np.nan
    else:
        minimum = float(known_weight_rows.min())
        maximum = float(known_weight_rows.max())
        if maximum == minimum:
            result["conservation_priority_score"] = np.where(
                result["__all_candidate_weights_known"], 1.0, np.nan
            )
        else:
            result["conservation_priority_score"] = (
                (result["conservation_weight_sum"] - minimum)
                / (maximum - minimum)
            ).where(result["__all_candidate_weights_known"])

    component_columns = (
        "evidence_strength_score",
        "species_coverage_score",
        "conservation_priority_score",
    )
    result["score_components_available"] = result[
        list(component_columns)
    ].notna().sum(axis=1)
    result["prioritization_score"] = (
        result[list(component_columns)].mean(axis=1) * 100.0
    )
    return result


def _selection_is_better(
    candidate: _Selection,
    existing: _Selection,
    candidate_cost: int,
    existing_cost: int,
) -> bool:
    """Apply deterministic score, coverage, evidence, cost, and ID tie-breaks."""
    candidate_score = round(candidate.score, 12)
    existing_score = round(existing.score, 12)
    if candidate_score != existing_score:
        return candidate_score > existing_score
    if len(candidate.species_ids) != len(existing.species_ids):
        return len(candidate.species_ids) > len(existing.species_ids)
    if candidate.signal_count != existing.signal_count:
        return candidate.signal_count > existing.signal_count
    if candidate_cost != existing_cost:
        return candidate_cost < existing_cost
    return candidate.site_ids < existing.site_ids


def _select_sites(scored_sites: pd.DataFrame) -> Tuple[List[str], int, float]:
    """Find the exact maximum-score subset under regional and budget constraints."""
    region_index = {region: index for index, region in enumerate(REGION_ORDER)}
    states: Dict[Tuple[int, int, int, int], _Selection] = {
        (0, 0, 0, 0): _Selection(0.0, (), frozenset(), 0)
    }
    ordered = scored_sites.sort_values("site_id", kind="stable")
    for _, site in ordered.iterrows():
        cost = int(site["audit_cost"])
        region_position = region_index[site["region"]]
        next_states = dict(states)
        for state, selection in states.items():
            new_cost = state[0] + cost
            if new_cost > RESOURCE_BUDGET:
                continue
            counts = list(state[1:])
            counts[region_position] = min(
                MINIMUM_SITES_PER_REGION, counts[region_position] + 1
            )
            new_state = (new_cost, counts[0], counts[1], counts[2])
            new_selection = _Selection(
                score=selection.score + float(site["prioritization_score"]),
                site_ids=selection.site_ids + (str(site["site_id"]),),
                species_ids=selection.species_ids
                | site["__species_set"],
                signal_count=selection.signal_count
                + int(site["candidate_signal_count"]),
            )
            incumbent = next_states.get(new_state)
            if incumbent is None or _selection_is_better(
                new_selection, incumbent, new_cost, new_cost
            ):
                next_states[new_state] = new_selection
        states = next_states

    feasible = [
        (state, selection)
        for state, selection in states.items()
        if state[1:] == (
            MINIMUM_SITES_PER_REGION,
            MINIMUM_SITES_PER_REGION,
            MINIMUM_SITES_PER_REGION,
        )
    ]
    if not feasible:
        return [], 0, 0.0
    best_state, best_selection = feasible[0]
    for state, selection in feasible[1:]:
        if _selection_is_better(
            selection, best_selection, state[0], best_state[0]
        ):
            best_state, best_selection = state, selection
    return list(best_selection.site_ids), int(best_state[0]), float(best_selection.score)


def _build_selection_reason(site: Mapping[str, object]) -> str:
    """Explain a selected site using only its measured candidate evidence."""
    known_weight = site["conservation_weight_sum"]
    wave_count = int(site["candidate_wave_count"])
    weight_text = (
        "unavailable"
        if pd.isna(known_weight)
        else "{:g}".format(float(known_weight))
    )
    return (
        "{signals} eligible species-wave signals across {species} species "
        "and {waves}; {observations} explicit negative survey-species "
        "observations; conservation-weight sum {weight}; actual audit cost "
        "{cost}. Selected by the equal-component score under the regional "
        "minimums and 30-unit budget. Follow-up signal only, not confirmed "
        "occupancy or extinction."
    ).format(
        signals=int(site["candidate_signal_count"]),
        species=int(site["distinct_candidate_species_count"]),
        waves="{} {}".format(
            wave_count, "wave" if wave_count == 1 else "waves"
        ),
        observations=int(site["candidate_negative_observation_count"]),
        weight=weight_text,
        cost=int(site["audit_cost"]),
    )


def _feasibility_diagnostics(scored_sites: pd.DataFrame) -> Dict[str, object]:
    """Check regional candidate counts and the cheapest quota-compliant cost."""
    available_counts = {
        region: int(
            scored_sites.loc[scored_sites["region"] == region, "site_id"].nunique()
        )
        for region in REGION_ORDER
    }
    minimum_costs: Dict[str, Optional[int]] = {}
    for region in REGION_ORDER:
        costs = sorted(
            int(value)
            for value in scored_sites.loc[
                scored_sites["region"] == region, "audit_cost"
            ].tolist()
        )
        minimum_costs[region] = (
            sum(costs[:MINIMUM_SITES_PER_REGION])
            if len(costs) >= MINIMUM_SITES_PER_REGION
            else None
        )
    missing_regions = [
        region
        for region, count in available_counts.items()
        if count < MINIMUM_SITES_PER_REGION
    ]
    minimum_total = (
        sum(int(value) for value in minimum_costs.values())
        if not missing_regions
        else None
    )
    feasible = (
        not missing_regions
        and minimum_total is not None
        and minimum_total <= RESOURCE_BUDGET
    )
    return {
        "resource_budget": RESOURCE_BUDGET,
        "minimum_sites_per_region": MINIMUM_SITES_PER_REGION,
        "eligible_candidate_sites_by_region": available_counts,
        "minimum_quota_cost_by_region": minimum_costs,
        "minimum_quota_cost_total": minimum_total,
        "regions_below_minimum": missing_regions,
        "feasible": bool(feasible),
    }


def optimize_sites(
    candidate_frame: pd.DataFrame,
    site_frame: pd.DataFrame,
    species_frame: pd.DataFrame,
) -> FieldOptimization:
    """Score actual candidate-supported sites and solve the hard-constrained selection."""
    candidate_columns_missing = sorted(
        set(CANDIDATE_REQUIRED_COLUMNS).difference(candidate_frame.columns)
    )
    if candidate_columns_missing:
        raise ValueError(
            "Candidate file is missing required columns: {}".format(
                ", ".join(candidate_columns_missing)
            )
        )
    for frame, expected, label in (
        (site_frame, SITE_COLUMNS, "sites.csv"),
        (species_frame, SPECIES_COLUMNS, "species.csv"),
    ):
        if tuple(frame.columns) != tuple(expected):
            raise ValueError(
                "{} columns do not match the inspected schema.".format(label)
            )

    source_candidates = candidate_frame.copy(deep=True)
    accepted, evidence_stats = _validate_candidate_evidence(source_candidates)
    accepted, signal_duplicate_stats = _deduplicate_candidate_signals(accepted)
    sites, site_stats = _site_metadata(site_frame)
    weights, weight_stats = _species_weights(species_frame)
    aggregated, aggregation_stats = _aggregate_site_evidence(
        accepted,
        sites,
        weights,
        set(site_frame["site_id"]).difference({""}),
    )
    valid_sites = sites.loc[
        sites["__valid_audit_cost"] & sites["region"].isin(REGION_ORDER)
    ]
    scored = _normalize_components(
        aggregated,
        int(weights["species_id"].nunique()),
    )
    feasibility = _feasibility_diagnostics(scored)
    if feasibility["feasible"]:
        selected_ids, selected_cost, selected_score = _select_sites(scored)
        if len(selected_ids) == 0:
            feasibility["feasible"] = False
            feasibility["solver_failure"] = (
                "No subset satisfied the validated regional and budget constraints."
            )
    else:
        selected_ids, selected_cost, selected_score = [], 0, 0.0

    selection = scored.loc[scored["site_id"].isin(selected_ids)].copy()
    selection = selection.sort_values(
        ["prioritization_score", "site_id"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)
    selection.insert(0, "selection_rank", range(1, len(selection) + 1))
    if selection.empty:
        selection["selection_reason"] = pd.Series(dtype=str)
    else:
        selection["selection_reason"] = selection.apply(
            _build_selection_reason, axis=1
        )
    selected_columns = [
        column for column in SELECTED_COLUMNS if column in selection.columns
    ]
    selected = selection.loc[:, selected_columns].copy()
    if selected.empty:
        selected = pd.DataFrame(columns=SELECTED_COLUMNS)
    diagnostics: Dict[str, object] = {
        **evidence_stats,
        **signal_duplicate_stats,
        **site_stats,
        **weight_stats,
        **aggregation_stats,
        **feasibility,
        "selected_site_count": int(len(selected)),
        "selected_total_audit_cost": int(selected_cost),
        "selected_priority_score_sum": float(selected_score),
        "regional_selected_site_counts": {
            region: int((selected["region"] == region).sum())
            if not selected.empty
            else 0
            for region in REGION_ORDER
        },
        "catalog_sites_with_valid_cost_and_supported_region": int(
            len(valid_sites)
        ),
        "unmatched_candidate_site_ids": aggregation_stats[
            "candidate_site_ids_without_site_record"
        ],
    }
    return FieldOptimization(
        selected_sites=selected,
        scored_sites=scored.reset_index(drop=True),
        diagnostics=diagnostics,
    )


def render_report(result: FieldOptimization) -> str:
    """Document feasibility, score construction, selections, and exclusions."""
    diagnostics = result.diagnostics
    no_evidence_ids = ", ".join(
        "`{}`".format(value)
        for value in diagnostics["site_ids_without_eligible_candidate_evidence"]
    ) or "none"
    unmatched_site_ids = ", ".join(
        repr(value)
        for value in diagnostics["candidate_site_ids_without_site_record"]
    ) or "none"
    invalid_metadata_ids = ", ".join(
        repr(value)
        for value in diagnostics["candidate_site_ids_without_valid_site_metadata"]
    ) or "none"
    rows = [
        "# Field verification site optimization",
        "",
        "## Decision",
        "",
    ]
    if diagnostics["feasible"]:
        rows.extend(
            [
                "A feasible selection was found using only sites with eligible "
                "candidate evidence and valid source costs. Selected sites: "
                "{:,}; total audit cost: {:,} of {:,} resource units; "
                "prioritization score sum: {:.3f}.".format(
                    diagnostics["selected_site_count"],
                    diagnostics["selected_total_audit_cost"],
                    RESOURCE_BUDGET,
                    diagnostics["selected_priority_score_sum"],
                ),
                "",
                "| Site | Region | Audit cost | Score | Candidate signals | Species | Waves | Explicit negative observations |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, site in result.selected_sites.iterrows():
            rows.append(
                "| {site_id} | {region} | {audit_cost} | "
                "{prioritization_score:.3f} | {candidate_signal_count} | "
                "{distinct_candidate_species_count} | {candidate_wave_count} | "
                "{candidate_negative_observation_count} |".format(**site)
            )
    else:
        rows.extend(
            [
                "**Infeasible:** no eligible-candidate subset satisfies both "
                "the 30-unit cap and the minimum of two distinct sites in "
                "each required region. No sites are selected.",
                "",
            ]
        )
    rows.extend(
        [
            "",
            "## Constraints and feasibility evidence",
            "",
            "- Hard constraints: total actual `audit_cost` at most "
            "{:,} resource units; at least {} distinct sites each from "
            "NORTH, CENTRAL, and SOUTH.".format(
                RESOURCE_BUDGET, MINIMUM_SITES_PER_REGION
            ),
            "- Eligible sites by region: {}.".format(
                ", ".join(
                    "{}={}".format(
                        region,
                        diagnostics["eligible_candidate_sites_by_region"][region],
                    )
                    for region in REGION_ORDER
                )
            ),
            "- Minimum cost to meet the regional quotas: {}.".format(
                (
                    "{:,} units".format(
                        diagnostics["minimum_quota_cost_total"]
                    )
                    if diagnostics["minimum_quota_cost_total"] is not None
                    else "unavailable because one or more regions lack two eligible sites"
                )
            ),
            "",
            "## Candidate evidence and site coverage",
            "",
            "- Candidate source: the existing `potential_ghost_population_candidates.csv`. A row is eligible only when it represents at least two surveys, a complete observed survey-by-species key set, explicit negative flags, and positive finite effort. This is a follow-up opportunity, not confirmed occupancy, extinction, or true absence.",
            "- Site IDs are joined exactly; they are not trimmed or case-normalized. Region and `audit_cost` are taken from `sites.csv`, not from a candidate row. Candidate site IDs without a matching source site record or valid cost/region are excluded and listed below.",
            "- The site catalog contains {:,} sites with valid costs and supported regions. {:,} sites have no eligible candidate evidence (IDs: {}).".format(
                diagnostics["catalog_sites_with_valid_cost_and_supported_region"],
                diagnostics[
                    "site_catalog_records_without_eligible_candidate_evidence"
                ],
                no_evidence_ids,
            ),
            "- {:,} candidate signal rows were excluded for missing or invalid site metadata. Candidate site IDs absent from `sites.csv`: {}; candidate site IDs without valid source cost and supported region: {}.".format(
                diagnostics[
                    "candidate_signal_rows_excluded_for_unknown_site_metadata"
                ],
                unmatched_site_ids,
                invalid_metadata_ids,
            ),
            "- Species coverage counts distinct candidate species at each site. Conservation weight is summed once per distinct candidate species, never once per wave. Missing or conflicting species weights are not imputed.",
            "- No reference occupancy file or labels are accessed. Candidate signals are not treated as occupancy or extinction findings.",
            "",
            "## Prioritization and deterministic optimization",
            "",
            "- Evidence strength is the site's qualifying explicit-negative survey-species observation count divided by the maximum such count among eligible candidate-supported sites.",
            "- Species coverage is the number of distinct candidate species divided by the species-catalog size.",
            "- Conservation priority is the min-max normalized sum of `conservation_weight` across distinct candidate species. If every eligible site has the same known sum, the component is 1.0 for those sites; if a site's species weights are incomplete, that component is unavailable for that site.",
            "- The prioritization score is the equal-weight arithmetic mean of available normalized components, scaled to 0–100. The exact dynamic program maximizes the sum of site scores while enforcing the hard budget and regional minima.",
            "- Ties are resolved by more distinct species across the selected portfolio, then more eligible candidate signal groups, then lower total cost, then lexicographically smaller sorted site IDs. Site-level output rows are ordered by score descending and site ID ascending.",
            "- Resource cost is a constraint, not a score component. No unsupported ecological range or occupancy threshold is introduced.",
            "",
            "## Selected-site reasons",
            "",
        ]
    )
    if result.selected_sites.empty:
        rows.append("No site was selected because the constraints are infeasible.")
    else:
        for _, site in result.selected_sites.iterrows():
            rows.append(
                "- **{}** ({}; cost {}): {}".format(
                    site["site_id"],
                    site["region"],
                    site["audit_cost"],
                    site["selection_reason"],
                )
            )
    rows.extend(
        [
            "",
            "## Output",
            "",
            "- `selected_sites.csv` contains the selection, actual region and "
            "cost, score components, evidence counts, species list, and reason.",
            "- `optimization_report.md` contains feasibility, scoring, tie-break, "
            "and interpretation details.",
            "",
        ]
    )
    return "\n".join(rows)


def run_optimization(
    data_dir: Path,
    candidate_path: Path,
    output_dir: Path,
) -> FieldOptimization:
    """Read candidate/site/species data and write the requested optimization outputs."""
    data_dir = Path(data_dir)
    candidate_path = Path(candidate_path)
    output_dir = Path(output_dir)
    candidates = _read_csv(candidate_path, CANDIDATE_REQUIRED_COLUMNS)
    sites = _read_csv(data_dir / "sites.csv", SITE_COLUMNS)
    species = _read_csv(data_dir / "species.csv", SPECIES_COLUMNS)
    result = optimize_sites(candidates, sites, species)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.selected_sites.to_csv(
        output_dir / "selected_sites.csv", index=False, na_rep=""
    )
    (output_dir / "optimization_report.md").write_text(
        render_report(result), encoding="utf-8"
    )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Provide a command-line entry point for real data and output locations."""
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Optimize candidate-supported field verification sites."
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Folder containing sites.csv and species.csv.",
    )
    parser.add_argument(
        "--candidate-path",
        type=Path,
        default=project_dir
        / "outputs"
        / "occupancy_analysis"
        / "potential_ghost_population_candidates.csv",
        help="Existing occupancy baseline candidate CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "outputs" / "field_optimization",
        help="Separate folder for selected sites and optimization report.",
    )
    arguments = parser.parse_args(argv)
    result = run_optimization(
        arguments.data_dir,
        arguments.candidate_path,
        arguments.output_dir,
    )
    if result.diagnostics["feasible"]:
        print(
            "Selected {} sites at cost {} / {}; report: {}".format(
                result.diagnostics["selected_site_count"],
                result.diagnostics["selected_total_audit_cost"],
                RESOURCE_BUDGET,
                arguments.output_dir / "optimization_report.md",
            )
        )
    else:
        print(
            "Constraints infeasible; no sites selected. Report: {}".format(
                arguments.output_dir / "optimization_report.md"
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
