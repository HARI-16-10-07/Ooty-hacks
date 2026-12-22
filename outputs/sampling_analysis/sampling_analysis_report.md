# Sampling analysis report

## Scope and interpretation

- Read only `surveys.csv` and `detector_outputs.csv`; no reference occupancy data was read.
- Required columns were validated. Observed value types are described below; numeric values are parsed for analysis without modifying source files.
- Survey joins use exact `survey_id` text. Identifiers are not trimmed or otherwise normalized.
- Wave and species categories are also grouped exactly as stored; no case or whitespace normalization is applied.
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
| W3 | 1413 | 102479.0 | 1707.9833333333333 | 13747 | 1690 | 10334 | 1723 | 0 | 6124.0 | 0.9876714089394644 | 3.5734129534242243 |
| W2 | 1421 | 105514.0 | 1758.5666666666666 | 13766 | 1996 | 10244 | 1526 | 0 | 7331.0 | 1.1408740707802063 | 4.200991812232351 |
| W0 | 1419 | 150563.0 | 2509.383333333333 | 13803 | 2246 | 10956 | 601 | 0 | 8859.0 | 0.8920441496332121 | 3.5187311708839384 |
| W1 | 1420 | 152464.0 | 2541.0666666666666 | 13827 | 2001 | 11159 | 667 | 0 | 7885.0 | 0.7876152096716275 | 3.107369429038822 |
|  W0  | 3 | 188.0 | 3.1333333333333333 | 30 | 1 | 8 | 21 | 0 | 2.0 | 0.3191489361702128 | 0.6382978723404256 |
| W0  | 9 | 1013.0 | 16.883333333333333 | 89 | 13 | 76 | 0 | 0 | 44.0 | 0.7107601184600197 | 2.309970384995064 |
| W3  | 9 | 1097.0 | 18.283333333333335 | 89 | 18 | 71 | 0 | 0 | 67.0 | 0.9845031905195988 | 3.664539653600729 |
| w1 | 7 | 585.0 | 9.75 | 70 | 16 | 53 | 1 | 0 | 68.0 | 1.641025641025641 | 6.9743589743589745 |
| W1  | 9 | 942.0 | 15.7 | 80 | 8 | 72 | 0 | 0 | 29.0 | 0.5399325084364455 | 1.9572553430821147 |
| W2  | 8 | 412.0 | 6.866666666666666 | 80 | 9 | 51 | 20 | 0 | 32.0 | 1.3106796116504855 | 4.660194174757282 |
|  W3  | 12 | 1194.0 | 19.9 | 119 | 10 | 108 | 1 | 0 | 51.0 | 0.5025125628140704 | 2.562814070351759 |
| w2 | 5 | 465.0 | 7.75 | 50 | 7 | 43 | 0 | 0 | 24.0 | 0.9032258064516129 | 3.096774193548387 |
| w0 | 9 | 1200.0 | 20.0 | 68 | 15 | 53 | 0 | 0 | 59.0 | 0.8538899430740038 | 3.358633776091082 |
| w3 | 6 | 709.0 | 11.816666666666666 | 60 | 4 | 56 | 0 | 0 | 18.0 | 0.33850493653032443 | 1.5232722143864599 |
|  W1  | 4 | 460.0 | 7.666666666666667 | 39 | 5 | 33 | 1 | 0 | 18.0 | 0.6521739130434783 | 2.3478260869565215 |
|  W2  | 6 | 423.0 | 7.05 | 60 | 14 | 44 | 2 | 0 | 57.0 | 1.9858156028368794 | 8.085106382978724 |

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
