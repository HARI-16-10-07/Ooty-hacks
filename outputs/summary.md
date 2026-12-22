# Ecological data quality summary

| Dataset name | Total records | Missing values | Duplicate records | Invalid numeric values | Inconsistent categories |
| --- | ---: | ---: | ---: | ---: | ---: |
| detector_outputs.csv | 58637 | 14771 | 1037 | 263 | 0 |
| habitat_by_wave.csv | 492 | 45 | 12 | 0 | 0 |
| reference_occupancy.csv | 2400 | 0 | 0 | 0 | 0 |
| sites.csv | 120 | 0 | 0 | 0 | 0 |
| species.csv | 10 | 0 | 0 | 0 | 0 |
| surveys.csv | 5864 | 485 | 104 | 0 | 276 |

## Rule coverage and limitations

- Numeric checks test parseability and finiteness only; no domain bounds were configured because the supplied repository has no independent codebook or numeric-range documentation.
- Explicit `NA`/`NULL` markers observed in configured fields are counted as missing; originals are restored in cleaned outputs and no replacements are imputed.
- No independent allowed vocabularies or alias rules were available. Observed category distributions were not used to invent them. `Inconsistent categories` counts only detected leading/trailing whitespace in configured categorical fields; key-field whitespace is audited separately and values are not normalized.
- `reference_occupancy.csv` label values are excluded from type inference and all numeric/category rules. Only blank-value detection and the `(site_id, species_id, wave)` key are used; the label field is never used in model development or tuning.
- Duplicate records are reported, not dropped. No missing-value replacement or category correction is applied.

## Dataset schema rules

### detector_outputs.csv

- Duplicate key: survey_id, species_id
- Numeric parse/finiteness checks: model_score, event_count
- Categorical fields: reported_detection (allowed values not checked without documentation)
- Leading/trailing whitespace checks: survey_id, species_id, reported_detection
- Explicit missing markers: reported_detection=NA, model_score=NA/NULL, event_count=NA

### habitat_by_wave.csv

- Duplicate key: site_id, wave
- Numeric parse/finiteness checks: canopy_fraction, fragmentation, disturbance_index, water_availability
- Categorical fields: none configured
- Leading/trailing whitespace checks: site_id, wave
- Explicit missing markers: canopy_fraction=NA/NULL, fragmentation=NA/NULL, disturbance_index=NA/NULL, water_availability=NA/NULL

### reference_occupancy.csv

- Duplicate key: site_id, species_id, wave
- Numeric parse/finiteness checks: none
- Categorical fields: none configured
- Leading/trailing whitespace checks: site_id, species_id, wave
- Blind columns excluded from type/domain rules: occupied

### sites.csv

- Duplicate key: site_id
- Numeric parse/finiteness checks: elevation_m, initial_canopy, initial_isolation, audit_cost
- Categorical fields: region (allowed values not checked without documentation)
- Leading/trailing whitespace checks: site_id, region

### species.csv

- Duplicate key: species_id
- Numeric parse/finiteness checks: audio_suitability, camera_suitability, conservation_weight
- Categorical fields: guild (allowed values not checked without documentation)
- Leading/trailing whitespace checks: species_id, guild

### surveys.csv

- Duplicate key: survey_id
- Numeric parse/finiteness checks: replicate, scheduled_minutes, active_minutes, noise_index, obstruction_index, rain_index
- Categorical fields: wave, modality, firmware, time_of_day (allowed values not checked without documentation)
- Leading/trailing whitespace checks: survey_id, wave, modality, firmware, time_of_day
- Explicit missing markers: active_minutes=NA, noise_index=NA/NULL, obstruction_index=NA/NULL, rain_index=NA/NULL

## Observed field types

### detector_outputs.csv

survey_id: text, species_id: text, reported_detection: mixed numeric/text, model_score: mixed numeric/text, event_count: integer-like numeric

### habitat_by_wave.csv

site_id: text, wave: text, canopy_fraction: numeric, fragmentation: numeric, disturbance_index: numeric, water_availability: numeric

### reference_occupancy.csv

site_id: text, species_id: text, wave: text, occupied: BLIND - excluded from value inspection

### sites.csv

site_id: text, region: text, elevation_m: integer-like numeric, initial_canopy: numeric, initial_isolation: numeric, audit_cost: integer-like numeric

### species.csv

species_id: text, guild: text, audio_suitability: numeric, camera_suitability: numeric, conservation_weight: integer-like numeric

### surveys.csv

survey_id: text, site_id: text, wave: text, replicate: integer-like numeric, modality: text, scheduled_minutes: integer-like numeric, active_minutes: integer-like numeric, noise_index: numeric, obstruction_index: numeric, rain_index: numeric, firmware: text, time_of_day: text
