# Sampling analysis report

## Scope and interpretation

- Read only `surveys.csv` and `detector_outputs.csv`; no reference occupancy data was read.
- Required columns were validated. Observed value types are described below; numeric values are parsed for analysis without modifying source files.
- Survey joins use exact `survey_id` text. Identifiers are not trimmed or otherwise normalized.
- Wave categories are grouped by trimming surrounding whitespace and uppercasing only. Unknown labels keep that transformed spelling; no semantic mappings or aliases are applied. Original source `wave` values remain unchanged. Species IDs remain exact.
- Only fully identical duplicate rows are collapsed. Conflicting duplicate-key groups are excluded from metrics and reported; no conflicting values are selected or aggregated.
- `reported_detection` values `1` and `true` count as positive; `0` and `false` count as negative. Other values are classified as missing or invalid.
- `event_count` is kept separate. Only finite nonnegative integer values are summed; negative, missing, and invalid values are excluded and counted.
- Qualified active monitoring minutes are summed from positive finite `active_minutes` and converted to hours by dividing by 60. Each rate is its separate count divided by measure-qualified active hours; surveys need positive finite effort and an observed valid status/value. Zero rates remain zero when valid observations and effort exist; rates are blank when no qualified denominator/measurement exists.
- A survey with no detector output row is counted separately and is not interpreted as a negative detection. Unmatched detector rows are labeled only as having no matching survey record. With no expected-survey schedule, not-conducted occasions cannot be inferred.
- Environmental correlations are descriptive Pearson correlations of survey-level per-hour measures, not causal estimates.

## Source sizes and observed value types

- `surveys.csv`: 5,864 source rows. survey_id: text, site_id: text, wave: text, replicate: integer-like numeric, modality: text, scheduled_minutes: integer-like numeric, active_minutes: integer-like numeric, noise_index: numeric, obstruction_index: numeric, rain_index: numeric, firmware: text, time_of_day: text
- `detector_outputs.csv`: 58,637 source rows. survey_id: text, species_id: text, reported_detection: mixed numeric/text, model_score: mixed numeric/text, event_count: integer-like numeric
- Numeric-field parse checks: surveys.csv: no parse failures; detector_outputs.csv: model_score=263. Percent-suffixed `model_score` values remain text and are not converted.

## Wave-label normalization

The map below lists every distinct original `wave` value in `surveys.csv`; original labels are JSON-quoted so whitespace is visible. Counts are raw source-row counts.

| original label (JSON-quoted) | normalized label | source rows |
| --- | --- | --- |
| `" W0 "` | W0 | 3 |
| `" W1 "` | W1 | 4 |
| `" W2 "` | W2 | 6 |
| `" W3 "` | W3 | 12 |
| `"W0"` | W0 | 1443 |
| `"W0 "` | W0 | 9 |
| `"W1"` | W1 | 1448 |
| `"W1 "` | W1 | 9 |
| `"W2"` | W2 | 1450 |
| `"W2 "` | W2 | 8 |
| `"W3"` | W3 | 1435 |
| `"W3 "` | W3 | 9 |
| `"w0"` | W0 | 9 |
| `"w1"` | W1 | 7 |
| `"w2"` | W2 | 5 |
| `"w3"` | W3 | 7 |

## Duplicate handling

- Surveys: 5,864 rows; 104 repeated `survey_id` groups, of which 104 exact groups collapsed (104 extra rows); 0 conflicting groups excluded; 0 rows had incomplete keys.
- Detector outputs: 58,637 rows; 1,037 repeated `(survey_id, species_id)` groups, of which 1,037 exact groups collapsed (1,037 extra rows); 0 conflicting groups excluded; 0 rows had incomplete keys.

## Exact survey matching

- Detector source rows with no matching survey record by exact ID: 1,652; unique detector keys with no matching survey record after duplicate handling: 1,623; distinct unmatched IDs: 743.
- Unique detector keys matched to usable survey records: 55,977; keys for conflicting survey IDs excluded: 0; matched keys whose survey has no wave: 0.
- Missing IDs/waves: survey rows missing `survey_id` 0; detector rows missing `survey_id` 0; detector rows missing `species_id` 0; survey rows missing `wave` 0.

## Status counts and separate total measures

- After exact duplicate handling, active-minute statuses: active_minutes_qualified_count=5,241, active_minutes_zero_count=443, active_minutes_negative_count=19, active_minutes_missing_count=57, active_minutes_invalid_count=0.
- Matched detector-key reported statuses: reported_detection_positive_count=8,053, reported_detection_negative_count=43,361, reported_detection_missing_count=4,563, reported_detection_invalid_count=0.
- Matched detector-key event-count statuses: event_count_valid_count=51,292, event_count_negative_count=133, event_count_missing_count=4,552, event_count_invalid_count=0.
- Positive `reported_detection` keys: 8,053. Nonnegative integer `event_count` sum: 30668 (negative/missing/invalid values excluded). These are separate measures.
- Qualified active monitoring effort across unique survey records: 519708 minutes (8661.8 hours).
- Positive-flag rate: 0.929731 per active hour (7926 keys / 8525.05 measure-qualified active hours); event-count rate: 3.54262 per active hour (30201 events / 8525.05 measure-qualified active hours).

## Wave summary

| wave | survey_count | qualified_active_monitoring_minutes | qualified_active_monitoring_hours | matched_detector_key_count | positive_reported_detection_keys | negative_reported_detection_keys | missing_reported_detection_keys | invalid_reported_detection_keys | event_count_sum | positive_flag_rate_per_active_hour | event_count_rate_per_active_hour |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W3 | 1440 | 105479.0 | 1757.9833333333333 | 14015 | 1722 | 10569 | 1724 | 0 | 6260.0 | 0.977656581562599 | 3.5488300191076076 |
| W2 | 1440 | 106814.0 | 1780.2333333333333 | 13956 | 2026 | 10382 | 1548 | 0 | 7444.0 | 1.143899109282366 | 4.213581295884369 |
| W0 | 1440 | 152964.0 | 2549.4 | 13990 | 2275 | 11093 | 622 | 0 | 8964.0 | 0.8898381205213678 | 3.505858400367273 |
| W1 | 1440 | 154451.0 | 2574.1833333333334 | 14016 | 2030 | 11317 | 669 | 0 | 8000.0 | 0.7890382898261463 | 3.1132149797783497 |

## Overall environmental summary

| environmental_variable | valid_environment_value_survey_count | mean_environment_value | pearson_r_environment_vs_positive_flag_rate_per_active_hour | pearson_r_environment_vs_event_count_rate_per_active_hour |
| --- | --- | --- | --- | --- |
| noise_index | 5631 | 0.3730165157165689 | -0.05898656238608487 | -0.0889725321574947 |
| obstruction_index | 5607 | 0.411187265917603 | -0.05384611979210458 | -0.05479059069394181 |
| rain_index | 5621 | 0.40401476605586206 | -0.10512828422013687 | -0.09922061447590977 |

The CSV output also contains wave-specific environmental summaries and survey counts for the correlation pairs.

## Output files

- `wave_summary.csv`
- `species_wave_summary.csv`
- `environmental_analysis.csv`
- `sampling_analysis_report.md`
