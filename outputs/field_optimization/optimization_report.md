# Field verification site optimization

## Decision

A feasible selection was found using only sites with eligible candidate evidence and valid source costs. Selected sites: 19; total audit cost: 30 of 30 resource units; prioritization score sum: 919.933.

| Site | Region | Audit cost | Score | Candidate signals | Species | Waves | Explicit negative observations |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SITE-076 | NORTH | 3 | 76.111 | 7 | 7 | 1 | 77 |
| SITE-018 | CENTRAL | 1 | 74.125 | 9 | 6 | 3 | 97 |
| SITE-057 | NORTH | 4 | 73.788 | 9 | 6 | 3 | 103 |
| SITE-004 | NORTH | 1 | 71.010 | 8 | 6 | 3 | 92 |
| SITE-094 | CENTRAL | 3 | 62.593 | 6 | 6 | 1 | 66 |
| SITE-026 | NORTH | 1 | 56.397 | 7 | 5 | 2 | 84 |
| SITE-038 | CENTRAL | 3 | 54.040 | 5 | 5 | 2 | 60 |
| SITE-051 | SOUTH | 2 | 54.040 | 5 | 5 | 3 | 60 |
| SITE-081 | SOUTH | 1 | 47.172 | 6 | 4 | 2 | 68 |
| SITE-080 | CENTRAL | 1 | 43.300 | 5 | 4 | 3 | 60 |
| SITE-002 | NORTH | 1 | 42.121 | 4 | 4 | 1 | 48 |
| SITE-047 | NORTH | 2 | 42.121 | 4 | 4 | 1 | 48 |
| SITE-009 | SOUTH | 1 | 33.906 | 3 | 3 | 1 | 36 |
| SITE-084 | CENTRAL | 1 | 33.906 | 3 | 3 | 2 | 36 |
| SITE-083 | SOUTH | 1 | 33.148 | 3 | 3 | 1 | 33 |
| SITE-040 | CENTRAL | 1 | 32.054 | 3 | 3 | 1 | 36 |
| SITE-077 | NORTH | 1 | 32.054 | 3 | 3 | 1 | 36 |
| SITE-074 | CENTRAL | 1 | 30.202 | 3 | 3 | 1 | 36 |
| SITE-041 | CENTRAL | 1 | 27.845 | 3 | 3 | 2 | 34 |

## Constraints and feasibility evidence

- Hard constraints: total actual `audit_cost` at most 30 resource units; at least 2 distinct sites each from NORTH, CENTRAL, and SOUTH.
- Eligible sites by region: NORTH=27, CENTRAL=32, SOUTH=33.
- Minimum cost to meet the regional quotas: 6 units.

## Candidate evidence and site coverage

- Candidate source: the existing `potential_ghost_population_candidates.csv`. A row is eligible only when it represents at least two surveys, a complete observed survey-by-species key set, explicit negative flags, and positive finite effort. This is a follow-up opportunity, not confirmed occupancy, extinction, or true absence.
- Site IDs are joined exactly; they are not trimmed or case-normalized. Region and `audit_cost` are taken from `sites.csv`, not from a candidate row. Candidate site IDs without a matching source site record or valid cost/region are excluded and listed below.
- The site catalog contains 120 sites with valid costs and supported regions. 28 sites have no eligible candidate evidence (IDs: `SITE-006`, `SITE-015`, `SITE-022`, `SITE-023`, `SITE-028`, `SITE-037`, `SITE-042`, `SITE-049`, `SITE-055`, `SITE-061`, `SITE-062`, `SITE-064`, `SITE-066`, `SITE-067`, `SITE-073`, `SITE-079`, `SITE-087`, `SITE-095`, `SITE-099`, `SITE-101`, `SITE-103`, `SITE-104`, `SITE-105`, `SITE-107`, `SITE-108`, `SITE-111`, `SITE-113`, `SITE-115`).
- 25 candidate signal rows were excluded for missing or invalid site metadata. Candidate site IDs absent from `sites.csv`: 'SITE-021 ', 'site-008', 'site-081', 'site-113'; candidate site IDs without valid source cost and supported region: 'SITE-021 ', 'site-008', 'site-081', 'site-113'.
- Species coverage counts distinct candidate species at each site. Conservation weight is summed once per distinct candidate species, never once per wave. Missing or conflicting species weights are not imputed.
- No reference occupancy file or labels are accessed. Candidate signals are not treated as occupancy or extinction findings.

## Prioritization and deterministic optimization

- Evidence strength is the site's qualifying explicit-negative survey-species observation count divided by the maximum such count among eligible candidate-supported sites.
- Species coverage is the number of distinct candidate species divided by the species-catalog size.
- Conservation priority is the min-max normalized sum of `conservation_weight` across distinct candidate species. If every eligible site has the same known sum, the component is 1.0 for those sites; if a site's species weights are incomplete, that component is unavailable for that site.
- The prioritization score is the equal-weight arithmetic mean of available normalized components, scaled to 0–100. The exact dynamic program maximizes the sum of site scores while enforcing the hard budget and regional minima.
- Ties are resolved by more distinct species across the selected portfolio, then more eligible candidate signal groups, then lower total cost, then lexicographically smaller sorted site IDs. Site-level output rows are ordered by score descending and site ID ascending.
- Resource cost is a constraint, not a score component. No unsupported ecological range or occupancy threshold is introduced.

## Selected-site reasons

- **SITE-076** (NORTH; cost 3): 7 eligible species-wave signals across 7 species and 1 wave; 77 explicit negative survey-species observations; conservation-weight sum 19; actual audit cost 3. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-018** (CENTRAL; cost 1): 9 eligible species-wave signals across 6 species and 3 waves; 97 explicit negative survey-species observations; conservation-weight sum 17; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-057** (NORTH; cost 4): 9 eligible species-wave signals across 6 species and 3 waves; 103 explicit negative survey-species observations; conservation-weight sum 16; actual audit cost 4. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-004** (NORTH; cost 1): 8 eligible species-wave signals across 6 species and 3 waves; 92 explicit negative survey-species observations; conservation-weight sum 16; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-094** (CENTRAL; cost 3): 6 eligible species-wave signals across 6 species and 1 wave; 66 explicit negative survey-species observations; conservation-weight sum 15; actual audit cost 3. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-026** (NORTH; cost 1): 7 eligible species-wave signals across 5 species and 2 waves; 84 explicit negative survey-species observations; conservation-weight sum 11; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-038** (CENTRAL; cost 3): 5 eligible species-wave signals across 5 species and 2 waves; 60 explicit negative survey-species observations; conservation-weight sum 13; actual audit cost 3. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-051** (SOUTH; cost 2): 5 eligible species-wave signals across 5 species and 3 waves; 60 explicit negative survey-species observations; conservation-weight sum 13; actual audit cost 2. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-081** (SOUTH; cost 1): 6 eligible species-wave signals across 4 species and 2 waves; 68 explicit negative survey-species observations; conservation-weight sum 10; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-080** (CENTRAL; cost 1): 5 eligible species-wave signals across 4 species and 3 waves; 60 explicit negative survey-species observations; conservation-weight sum 9; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-002** (NORTH; cost 1): 4 eligible species-wave signals across 4 species and 1 wave; 48 explicit negative survey-species observations; conservation-weight sum 10; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-047** (NORTH; cost 2): 4 eligible species-wave signals across 4 species and 1 wave; 48 explicit negative survey-species observations; conservation-weight sum 10; actual audit cost 2. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-009** (SOUTH; cost 1): 3 eligible species-wave signals across 3 species and 1 wave; 36 explicit negative survey-species observations; conservation-weight sum 9; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-084** (CENTRAL; cost 1): 3 eligible species-wave signals across 3 species and 2 waves; 36 explicit negative survey-species observations; conservation-weight sum 9; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-083** (SOUTH; cost 1): 3 eligible species-wave signals across 3 species and 1 wave; 33 explicit negative survey-species observations; conservation-weight sum 9; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-040** (CENTRAL; cost 1): 3 eligible species-wave signals across 3 species and 1 wave; 36 explicit negative survey-species observations; conservation-weight sum 8; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-077** (NORTH; cost 1): 3 eligible species-wave signals across 3 species and 1 wave; 36 explicit negative survey-species observations; conservation-weight sum 8; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-074** (CENTRAL; cost 1): 3 eligible species-wave signals across 3 species and 1 wave; 36 explicit negative survey-species observations; conservation-weight sum 7; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.
- **SITE-041** (CENTRAL; cost 1): 3 eligible species-wave signals across 3 species and 2 waves; 34 explicit negative survey-species observations; conservation-weight sum 6; actual audit cost 1. Selected by the equal-component score under the regional minimums and 30-unit budget. Follow-up signal only, not confirmed occupancy or extinction.

## Output

- `selected_sites.csv` contains the selection, actual region and cost, score components, evidence counts, species list, and reason.
- `optimization_report.md` contains feasibility, scoring, tie-break, and interpretation details.
