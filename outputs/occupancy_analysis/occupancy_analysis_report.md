# Occupancy analysis: provisional observation baseline

## Model status

This run is descriptive only. No occupancy model, detection model, occupancy probability, detection probability, training, validation, feature selection, tuning, or threshold selection was performed.

`reference_occupancy.csv` is not opened or used by the module. The available project metadata does not identify CAL versus BLIND rows independently, so occupancy labels are excluded until a documented partition mapping is supplied. No occupancy label values are read.

## Observation completeness

- Unique usable survey IDs: 5,760; species in the catalog: 10; Cartesian survey-by-species key count: 57,600.
- Unique detector keys matching both source lists: 55,282 (95.976%); expected keys with no detector row: 2,318.
- Missing detector keys remain unknown. They are never converted to negative detections, and no complete survey-by-species observation matrix is assumed.
- Detector keys without a matching source survey: 1,623; keys tied to excluded conflicting survey IDs: 0; keys with species not in the catalog: 715.

## Observation and candidate interpretation

- Only explicit `reported_detection` values `1`/`true` are positive and `0`/`false` are negative, following the existing sampling analysis convention. Blank/null-like values are missing; all other values are invalid. `model_score` and `event_count` do not define occupancy or candidate status.
- The reported positive-flag rate is a descriptive count per qualified active hour, not a detection probability. It is calculated only from explicit binary flags with positive finite active effort.
- Deduplicated survey effort statuses (qualified/zero/negative/missing/invalid): qualified=5,241, zero=443, negative=19, missing=57, invalid=0.
- Candidate rows require at least two distinct surveys in a group, every key in the observed site-wave survey records crossed with the species catalog to have a detector row, an explicit negative flag, and positive finite active effort. This is a conservative follow-up screen relative to that observed Cartesian set, not evidence that every combination was scheduled.
- The candidate file identifies repeated complete observed non-detection histories for follow-up only. The two-survey minimum means repeated observations, not a biological cutoff. It cannot establish prior occupancy, extinction, or true absence; those interpretations require independent occupancy evidence.
- Other groups are labeled either `no_positive_in_available_rows_unknowns_remain` or `unknown_no_valid_detection_status` so missing keys, invalid flags, and missing flags remain distinct from explicit non-detections.
- Survey and detector IDs are exact-match text. Wave labels are grouped by trimming whitespace and uppercasing only; source values are not changed and no unknown wave aliases are invented.
- Exact duplicate rows are collapsed for counting. Conflicting duplicate keys are excluded from outcomes and counted as unknown. Environmental, habitat, site, and species values are summarized without imputation.
- There is no train/test split in this baseline, so repeated surveys cannot leak across evaluation partitions. A future model must split by site (or a stricter site/species grouping) before evaluating repeated surveys.

## Source and duplicate diagnostics

| Dataset | Source rows | Exact duplicate groups | Extra exact rows removed | Conflicting groups excluded |
| --- | ---: | ---: | ---: | ---: |
| surveys.csv | 5864 | 104 | 104 | 0 |
| detector_outputs.csv | 58637 | 1037 | 1037 | 0 |
| habitat_by_wave.csv | 492 | 12 | 12 | 0 |
| sites.csv | 120 | 0 | 0 | 0 |
| species.csv | 10 | 0 | 0 | 0 |

## Observed column types

- `surveys.csv`: survey_id: text; site_id: text; wave: text; replicate: integer-like numeric; modality: text; scheduled_minutes: integer-like numeric; active_minutes: integer-like numeric; noise_index: numeric; obstruction_index: numeric; rain_index: numeric; firmware: text; time_of_day: text
- `detector_outputs.csv`: survey_id: text; species_id: text; reported_detection: text; model_score: mixed numeric/text; event_count: integer-like numeric
- `habitat_by_wave.csv`: site_id: text; wave: text; canopy_fraction: numeric; fragmentation: numeric; disturbance_index: numeric; water_availability: numeric
- `sites.csv`: site_id: text; region: text; elevation_m: integer-like numeric; initial_canopy: numeric; initial_isolation: numeric; audit_cost: integer-like numeric
- `species.csv`: species_id: text; guild: text; audio_suitability: numeric; camera_suitability: numeric; conservation_weight: integer-like numeric

## Covariates

The site-species-wave table carries survey effort and means for scheduled/active minutes, noise, obstruction, rain, site elevation/canopy/isolation, habitat canopy/fragmentation/disturbance/water availability, and documented species suitability/conservation fields. Categorical region, guild, and observed modality values are retained. Missing or invalid covariates remain blank in summaries; no values are imputed.

## Outputs

- `site_species_wave_baseline.csv`: one row for each observed site-wave group crossed with the species catalog, including positive/negative/missing/invalid counts, missing-key counts, effort, covariates, and an interpretation status.
- `potential_ghost_population_candidates.csv`: complete explicit non-detection histories that meet the conservative follow-up screen. These are not confirmed ghost populations.
- `occupancy_analysis_diagnostics.json`: machine-readable schemas, key coverage, duplicate handling, and model-status flags.
- `occupancy_analysis_report.md`: this explanation of scope and limitations.

Potential follow-up signals in this run: 342.
