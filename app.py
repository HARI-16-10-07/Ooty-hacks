"""Streamlit dashboard for the Ghost Population ecological monitoring project.

The app reads only the five observation/covariate source tables and existing
non-reference analysis outputs. It never opens the reference occupancy source
or its cleaned/audit outputs. Existing sampling and field-optimization
summaries are reused; the only additional summaries are clearly descriptive
views of survey completion and habitat measurements.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from field_optimization import REGION_ORDER, RESOURCE_BUDGET
from sampling_analysis import SURVEY_COLUMNS, _deduplicate_by_key


APP_ROOT = Path(__file__).resolve().parent
TABLE_PATHS: Mapping[str, str] = {
    "sites": "data/sites.csv",
    "species": "data/species.csv",
    "surveys": "data/surveys.csv",
    "habitat": "data/habitat_by_wave.csv",
    "quality_summary": "outputs/summary.csv",
    "wave_summary": "outputs/sampling_analysis/wave_summary.csv",
    "species_wave_summary": "outputs/sampling_analysis/species_wave_summary.csv",
    "environmental_analysis": "outputs/sampling_analysis/environmental_analysis.csv",
    "candidates": "outputs/occupancy_analysis/potential_ghost_population_candidates.csv",
    "selected_sites": "outputs/field_optimization/selected_sites.csv",
    "audit_detector": "outputs/audit/detector_outputs_audit.csv",
    "audit_habitat": "outputs/audit/habitat_by_wave_audit.csv",
    "audit_sites": "outputs/audit/sites_audit.csv",
    "audit_species": "outputs/audit/species_audit.csv",
    "audit_surveys": "outputs/audit/surveys_audit.csv",
}

REQUIRED_COLUMNS: Mapping[str, Tuple[str, ...]] = {
    "sites": ("site_id", "region"),
    "species": ("species_id",),
    "surveys": SURVEY_COLUMNS,
    "habitat": (
        "site_id",
        "wave",
        "canopy_fraction",
        "fragmentation",
        "disturbance_index",
        "water_availability",
    ),
    "quality_summary": (
        "Dataset name",
        "Total records",
        "Missing values",
        "Duplicate records",
        "Invalid numeric values",
        "Inconsistent categories",
    ),
    "wave_summary": (
        "wave",
        "survey_count",
        "qualified_active_monitoring_minutes",
        "positive_reported_detection_keys",
        "negative_reported_detection_keys",
        "missing_reported_detection_keys",
        "invalid_reported_detection_keys",
        "surveys_without_detector_output_rows",
        "positive_flag_rate_per_active_hour",
        "event_count_rate_per_active_hour",
    ),
    "species_wave_summary": ("species_id", "wave"),
    "environmental_analysis": (
        "scope",
        "wave",
        "environmental_variable",
        "valid_environment_value_survey_count",
        "pearson_r_environment_vs_positive_flag_rate_per_active_hour",
        "pearson_r_environment_vs_event_count_rate_per_active_hour",
    ),
    "candidates": (
        "site_id",
        "species_id",
        "wave",
        "survey_count",
        "negative_reported_detection_count",
        "qualified_effort_minutes",
        "candidate_interpretation",
    ),
    "selected_sites": (
        "site_id",
        "region",
        "audit_cost",
        "prioritization_score",
        "selection_reason",
    ),
    "audit_detector": (
        "record_identifier",
        "column_name",
        "reason",
        "correction_status",
    ),
    "audit_habitat": (
        "record_identifier",
        "column_name",
        "reason",
        "correction_status",
    ),
    "audit_sites": (
        "record_identifier",
        "column_name",
        "reason",
        "correction_status",
    ),
    "audit_species": (
        "record_identifier",
        "column_name",
        "reason",
        "correction_status",
    ),
    "audit_surveys": (
        "record_identifier",
        "column_name",
        "reason",
        "correction_status",
    ),
}

AUDIT_LABELS: Mapping[str, str] = {
    "audit_detector": "detector_outputs.csv",
    "audit_habitat": "habitat_by_wave.csv",
    "audit_sites": "sites.csv",
    "audit_species": "species.csv",
    "audit_surveys": "surveys.csv",
}

HABITAT_FIELDS: Mapping[str, str] = {
    "canopy_fraction": "Canopy fraction",
    "fragmentation": "Fragmentation",
    "disturbance_index": "Disturbance index",
    "water_availability": "Water availability",
}

DETECTION_RATE_COLUMNS: Mapping[str, str] = {
    "Positive flags per active hour": "positive_flag_rate_per_active_hour",
    "Event counts per active hour": "event_count_rate_per_active_hour",
}

STATUS_COLUMNS: Mapping[str, str] = {
    "Positive flags": "positive_reported_detection_keys",
    "Negative flags": "negative_reported_detection_keys",
    "Missing flags": "missing_reported_detection_keys",
    "Invalid flags": "invalid_reported_detection_keys",
}


@dataclass
class DashboardData:
    """Hold only safe dashboard tables and explicit read/schema warnings."""

    tables: Dict[str, pd.DataFrame]
    warnings: List[str]

    def get(self, name: str) -> pd.DataFrame:
        """Return a named table or an empty frame when it is unavailable."""
        return self.tables.get(name, pd.DataFrame())


def _empty_table(name: str) -> pd.DataFrame:
    """Create a stable empty frame using the table's required schema."""
    return pd.DataFrame(columns=REQUIRED_COLUMNS.get(name, ()))


def _read_optional_csv(
    root: Path,
    name: str,
    relative_path: str,
    warnings: List[str],
) -> pd.DataFrame:
    """Read one explicitly approved CSV and surface missing or malformed inputs."""
    path = root / relative_path
    if not path.is_file():
        warnings.append("Missing dashboard input: {}.".format(relative_path))
        return _empty_table(name)

    try:
        frame = pd.read_csv(path, low_memory=False)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        warnings.append(
            "Could not read {}: {}.".format(relative_path, exc)
        )
        return _empty_table(name)

    required = REQUIRED_COLUMNS.get(name, ())
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        warnings.append(
            "{} is missing required columns: {}.".format(
                relative_path, ", ".join(missing)
            )
        )
        return _empty_table(name)
    return frame


def load_dashboard_data(root: Path = APP_ROOT) -> DashboardData:
    """Load fixed safe inputs, excluding reference labels and their artifacts."""
    root = Path(root)
    warnings: List[str] = []
    tables = {
        name: _read_optional_csv(root, name, relative_path, warnings)
        for name, relative_path in TABLE_PATHS.items()
    }

    summary = tables["quality_summary"]
    if not summary.empty and "Dataset name" in summary.columns:
        tables["quality_summary"] = summary.loc[
            summary["Dataset name"].astype(str).str.casefold()
            != "reference_occupancy.csv"
        ].copy()

    return DashboardData(tables=tables, warnings=warnings)


def _numeric(series: pd.Series) -> pd.Series:
    """Parse finite numeric cells and leave missing or invalid values unavailable."""
    values = pd.to_numeric(series, errors="coerce")
    return values.where(np.isfinite(values))


def _normalize_wave(value: object) -> str:
    """Trim and uppercase observed wave labels without mapping unknown categories."""
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return text.upper() if text else ""


def _wave_order(values: Sequence[str]) -> List[str]:
    """Sort observed wave labels naturally while retaining unknown labels."""
    unique = {str(value) for value in values if str(value)}

    def key(value: str) -> Tuple[int, object]:
        if value.startswith("W") and value[1:].isdigit():
            return (0, int(value[1:]))
        return (1, value.casefold())

    return sorted(unique, key=key)


def habitat_wave_summary(habitat: pd.DataFrame) -> pd.DataFrame:
    """Aggregate observed habitat fields by normalized wave with valid counts."""
    columns = ["wave", "source_records"]
    for field in HABITAT_FIELDS:
        columns.extend(
            ("{}_mean".format(field), "{}_valid_count".format(field))
        )
    if habitat.empty or not {"wave", *HABITAT_FIELDS}.issubset(habitat.columns):
        return pd.DataFrame(columns=columns)

    work = habitat.drop_duplicates().copy()
    work["wave"] = work["wave"].map(_normalize_wave)
    work = work.loc[work["wave"].ne("")].copy()
    rows: List[Dict[str, object]] = []
    for wave in _wave_order(work["wave"].tolist()):
        group = work.loc[work["wave"] == wave]
        row: Dict[str, object] = {
            "wave": wave,
            "source_records": int(len(group)),
        }
        for field in HABITAT_FIELDS:
            values = _numeric(group[field]).dropna()
            row["{}_mean".format(field)] = (
                float(values.mean()) if not values.empty else np.nan
            )
            row["{}_valid_count".format(field)] = int(len(values))
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def survey_completion_data(
    surveys: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Calculate active/scheduled completion percentages on qualified surveys."""
    output_columns = ("survey_id", "wave", "completion_percent")
    if surveys.empty or not set(SURVEY_COLUMNS).issubset(surveys.columns):
        return pd.DataFrame(columns=output_columns), {
            "source_rows": int(len(surveys)),
            "records_retained_after_duplicate_handling": 0,
            "qualified_completion_records": 0,
            "excluded_completion_records": 0,
        }

    retained, duplicate_stats, _ = _deduplicate_by_key(
        surveys.loc[:, list(SURVEY_COLUMNS)].copy(), ("survey_id",)
    )
    scheduled = _numeric(retained["scheduled_minutes"])
    active = _numeric(retained["active_minutes"])
    qualified = (
        scheduled.notna()
        & active.notna()
        & scheduled.gt(0)
        & active.ge(0)
    )
    completion = retained.loc[
        qualified, ["survey_id", "wave"]
    ].copy()
    completion["wave"] = completion["wave"].map(_normalize_wave)
    completion["completion_percent"] = (
        100.0
        * active.loc[qualified].astype(float)
        / scheduled.loc[qualified].astype(float)
    )
    diagnostics = {
        "source_rows": int(len(surveys)),
        "records_retained_after_duplicate_handling": int(len(retained)),
        "exact_duplicate_rows_removed": int(
            duplicate_stats["exact_duplicate_rows_removed"]
        ),
        "conflicting_duplicate_rows_excluded": int(
            duplicate_stats["conflicting_duplicate_rows_excluded"]
        ),
        "qualified_completion_records": int(qualified.sum()),
        "excluded_completion_records": int(len(retained) - qualified.sum()),
    }
    return completion.reset_index(drop=True), diagnostics


def audit_summary(data: DashboardData) -> pd.DataFrame:
    """Summarize safe audit files without exposing original cell values."""
    rows: List[Dict[str, object]] = []
    for table_name, label in AUDIT_LABELS.items():
        audit = data.get(table_name)
        status = (
            audit["correction_status"].astype(str)
            if "correction_status" in audit.columns
            else pd.Series(dtype=str)
        )
        columns = (
            int(audit["column_name"].nunique())
            if "column_name" in audit.columns
            else 0
        )
        rows.append(
            {
                "Dataset": label,
                "Audit entries": int(len(audit)),
                "Affected columns": columns,
                "Detected": int(status.eq("detected").sum()),
                "Applied": int(status.eq("applied").sum()),
            }
        )
    return pd.DataFrame(rows)


def candidate_region_labels(candidates: pd.DataFrame) -> pd.DataFrame:
    """Keep candidate rows with missing region visible under an explicit label."""
    result = candidates.copy()
    if "region" not in result.columns:
        result["__region_label"] = "Region unavailable"
        return result
    labels = result["region"].astype("string")
    missing = labels.isna() | labels.str.strip().eq("")
    result["__region_label"] = labels.fillna("Region unavailable")
    result.loc[missing, "__region_label"] = "Region unavailable"
    return result


def _valid_values(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return one numeric column with non-finite and malformed values omitted."""
    if column not in frame.columns:
        return pd.Series(dtype=float)
    return _numeric(frame[column]).dropna()


def _distinct_count(frame: pd.DataFrame, column: str) -> int:
    """Count observed nonblank identifiers or categories in a source table."""
    if frame.empty or column not in frame.columns:
        return 0
    values = frame[column].dropna().astype(str).str.strip()
    return int(values.loc[values.ne("")].nunique())


def _observed_waves(frame: pd.DataFrame, column: str = "wave") -> List[str]:
    """Return distinct nonmissing wave keys using the documented safe transform."""
    if frame.empty or column not in frame.columns:
        return []
    return _wave_order(frame[column].map(_normalize_wave).tolist())


def _show_empty(message: str) -> None:
    """Render a consistent non-error state when a section has no usable rows."""
    st.info(message)


def _show_warnings(data: DashboardData) -> None:
    """Display every missing-file or schema warning instead of hiding failures."""
    for warning in data.warnings:
        st.warning(warning)


def _render_overview(data: DashboardData) -> None:
    """Render project scale, sample findings, and methodological caveats."""
    sites = data.get("sites")
    species = data.get("species")
    surveys = data.get("surveys")
    wave_summary = data.get("wave_summary")
    habitat_summary = habitat_wave_summary(data.get("habitat"))
    waves = _observed_waves(surveys)

    st.title("THE GHOST POPULATION")
    st.caption("Sampling-Bias Correction & Ecological Intelligence | Ooty Hacks 2026")
    st.write(
        "Explore survey effort, detector outputs, habitat measurements, "
        "conservative follow-up signals, and a budget-constrained field plan."
    )

    cols = st.columns(4)
    metrics = (
        ("Sites", _distinct_count(sites, "site_id")),
        ("Species", _distinct_count(species, "species_id")),
        ("Survey records", len(surveys)),
        ("Observed waves", len(waves)),
    )
    for column, (label, value) in zip(cols, metrics):
        column.metric(label, "{:,}".format(value))

    st.subheader("At a glance")
    left, right = st.columns(2)
    with left:
        if not wave_summary.empty and {
            "wave",
            "positive_flag_rate_per_active_hour",
        }.issubset(wave_summary.columns):
            rates = wave_summary.loc[
                :, ["wave", "positive_flag_rate_per_active_hour"]
            ].copy()
            rates["positive_flag_rate_per_active_hour"] = _numeric(
                rates["positive_flag_rate_per_active_hour"]
            )
            fig = px.bar(
                rates,
                x="wave",
                y="positive_flag_rate_per_active_hour",
                color="wave",
                labels={
                    "wave": "Wave",
                    "positive_flag_rate_per_active_hour": "Positive flags / active hour",
                },
                title="Observed positive-flag rate by wave",
            )
            st.plotly_chart(fig, width="stretch", key="overview_flag_rate")
        else:
            _show_empty("Wave-level detection-rate output is unavailable.")
    with right:
        if not habitat_summary.empty:
            field = "canopy_fraction_mean"
            fig = px.bar(
                habitat_summary,
                x="wave",
                y=field,
                color="wave",
                labels={"wave": "Wave", field: "Mean canopy fraction"},
                title="Observed mean canopy fraction by wave",
            )
            st.plotly_chart(fig, width="stretch", key="overview_canopy")
        else:
            _show_empty("Habitat-by-wave measurements are unavailable.")

    if not wave_summary.empty and "positive_flag_rate_per_active_hour" in wave_summary:
        rates = wave_summary.copy()
        rates["positive_flag_rate_per_active_hour"] = _numeric(
            rates["positive_flag_rate_per_active_hour"]
        )
        rates = rates.dropna(subset=["positive_flag_rate_per_active_hour"])
        if not rates.empty:
            highest = rates.loc[rates["positive_flag_rate_per_active_hour"].idxmax()]
            lowest = rates.loc[rates["positive_flag_rate_per_active_hour"].idxmin()]
            st.info(
                "Among the available wave summaries, the highest positive-flag "
                "rate is {rate_high:.3f}/active hour in {wave_high}; the lowest "
                "is {rate_low:.3f}/active hour in {wave_low}. These are "
                "descriptive rates, not detection probabilities.".format(
                    rate_high=highest["positive_flag_rate_per_active_hour"],
                    wave_high=highest["wave"],
                    rate_low=lowest["positive_flag_rate_per_active_hour"],
                    wave_low=lowest["wave"],
                )
            )
    if not habitat_summary.empty:
        canopy = habitat_summary.dropna(subset=["canopy_fraction_mean"])
        if not canopy.empty:
            high_canopy = canopy.loc[canopy["canopy_fraction_mean"].idxmax()]
            low_canopy = canopy.loc[canopy["canopy_fraction_mean"].idxmin()]
            st.caption(
                "Descriptive habitat summary: mean canopy fraction ranges from "
                "{:.3f} ({}) to {:.3f} ({}); valid rows are counted separately "
                "for each measure.".format(
                    low_canopy["canopy_fraction_mean"],
                    low_canopy["wave"],
                    high_canopy["canopy_fraction_mean"],
                    high_canopy["wave"],
                )
            )

    st.subheader("Methods and limitations")
    st.markdown(
        "- Detection flags and event counts are separate measures. Rates use "
        "qualified active monitoring effort; a survey with no detector-output "
        "row or a missing key is unknown, not a negative detection.\n"
        "- Occupancy analysis is a provisional descriptive observation "
        "baseline. No occupancy or detection probability is estimated, and "
        "follow-up candidates are not confirmed extinctions or absences.\n"
        "- The dashboard does not load reference occupancy data or its "
        "cleaned/audit outputs. Habitat and environmental comparisons are "
        "descriptive and do not establish causality."
    )


def _render_data_quality(data: DashboardData) -> None:
    """Render non-reference validation counts and audit summaries."""
    st.title("Data quality")
    st.write(
        "Validation findings are loaded from the generated summary and audit "
        "files. Original cell values are not shown."
    )
    summary = data.get("quality_summary")
    if summary.empty:
        _show_empty("The generated data-quality summary is unavailable.")
    else:
        numeric_columns = [
            "Total records",
            "Missing values",
            "Duplicate records",
            "Invalid numeric values",
            "Inconsistent categories",
        ]
        display = summary.copy()
        for column in numeric_columns:
            if column in display.columns:
                display[column] = _numeric(display[column])
        total_issues = sum(
            int(_valid_values(display, column).sum())
            for column in numeric_columns[1:]
        )
        col1, col2 = st.columns(2)
        col1.metric("Datasets included", "{:,}".format(len(display)))
        col2.metric("Reported issue counts", "{:,}".format(total_issues))
        st.dataframe(display, width="stretch", hide_index=True)

    st.caption(
        "Reference-occupancy records and all label-bearing audit/cleaned files "
        "are excluded. No category vocabulary is inferred from observed values."
    )

    audits = audit_summary(data)
    st.subheader("Audit coverage")
    st.dataframe(audits, width="stretch", hide_index=True)
    audit_key = st.selectbox(
        "Inspect audit counts",
        options=list(AUDIT_LABELS),
        format_func=lambda key: AUDIT_LABELS[key],
    )
    audit = data.get(audit_key)
    if audit.empty:
        _show_empty("No audit entries are available for this dataset.")
    elif {"column_name", "reason"}.issubset(audit.columns):
        breakdown = (
            audit.groupby(["column_name", "reason"], dropna=False)
            .size()
            .rename("Issue count")
            .reset_index()
            .sort_values("Issue count", ascending=False)
        )
        st.dataframe(breakdown, width="stretch", hide_index=True)

    st.warning(
        "Categorical consistency checks are limited to configured whitespace "
        "issues; no independent ecological codebook was available to validate "
        "allowed vocabularies."
    )


def _render_sampling(data: DashboardData) -> None:
    """Render generated detection rates, completion effort, and correlations."""
    st.title("Sampling bias")
    st.caption(
        "Rates reuse the existing sampling-analysis outputs and are expressed "
        "per active hour. The two outcome measures are not interchangeable."
    )
    wave_summary = data.get("wave_summary")
    if wave_summary.empty:
        _show_empty("Sampling wave summaries are unavailable.")
        return

    waves = _wave_order(wave_summary["wave"].dropna().astype(str).tolist())
    selected_waves = st.multiselect(
        "Wave filter",
        options=waves,
        default=waves,
        key="sampling_wave_filter",
    )
    filtered = wave_summary.loc[
        wave_summary["wave"].astype(str).isin(selected_waves)
    ].copy()

    if filtered.empty:
        _show_empty("Choose at least one wave with available summary data.")
    else:
        rate_col1, rate_col2 = st.columns(2)
        for column, (label, field) in zip(
            (rate_col1, rate_col2), DETECTION_RATE_COLUMNS.items()
        ):
            if field in filtered.columns:
                chart = filtered.loc[:, ["wave", field]].copy()
                chart[field] = _numeric(chart[field])
                chart = chart.dropna(subset=[field])
                with column:
                    if chart.empty:
                        _show_empty("{} is unavailable.".format(label))
                    else:
                        fig = px.bar(
                            chart,
                            x="wave",
                            y=field,
                            color="wave",
                            labels={"wave": "Wave", field: label},
                            title=label,
                        )
                        st.plotly_chart(
                            fig,
                            width="stretch",
                            key="sampling_{}".format(field),
                        )

        st.subheader("Observed detector-key statuses")
        status_columns = {
            key: field
            for key, field in STATUS_COLUMNS.items()
            if field in filtered.columns
        }
        if status_columns:
            status_data = filtered.loc[
                :, ["wave"] + list(status_columns.values())
            ].melt(
                id_vars="wave",
                var_name="status",
                value_name="detector_keys",
            )
            reverse_labels = {
                value: key for key, value in status_columns.items()
            }
            status_data["status"] = status_data["status"].map(reverse_labels)
            status_data["detector_keys"] = _numeric(status_data["detector_keys"])
            fig = px.bar(
                status_data,
                x="wave",
                y="detector_keys",
                color="status",
                barmode="stack",
                labels={
                    "wave": "Wave",
                    "detector_keys": "Matched detector keys",
                    "status": "Reported flag status",
                },
                title="Positive, negative, and missing reported flags",
            )
            st.plotly_chart(fig, width="stretch", key="sampling_statuses")
        no_rows = _valid_values(filtered, "surveys_without_detector_output_rows")
        st.metric(
            "Surveys without detector-output rows",
            "{:,}".format(int(no_rows.sum())) if not no_rows.empty else "Unavailable",
        )
        st.info(
            "Missing flags and absent detector-output rows remain separate from "
            "explicit negative detections. No missing row is interpreted as a "
            "non-detection."
        )

    st.subheader("Survey completion distribution")
    completion, completion_diagnostics = survey_completion_data(data.get("surveys"))
    if completion.empty:
        _show_empty("No surveys have valid positive scheduled duration and nonnegative active effort.")
    else:
        st.caption(
            "Completion is active minutes divided by scheduled minutes. Exact "
            "duplicate survey rows are collapsed; conflicting IDs and invalid "
            "or nonpositive scheduled effort are excluded. Values above 100% "
            "are shown as recorded, not clipped."
        )
        st.caption(
            "{:,} valid completion records from {:,} source survey rows "
            "({:,} excluded after duplicate handling or effort checks).".format(
                completion_diagnostics["qualified_completion_records"],
                completion_diagnostics["source_rows"],
                completion_diagnostics["source_rows"]
                - completion_diagnostics["qualified_completion_records"],
            )
        )
        left, right = st.columns(2)
        with left:
            fig = px.histogram(
                completion,
                x="completion_percent",
                nbins=30,
                labels={"completion_percent": "Active / scheduled (%)"},
                title="Distribution across qualified surveys",
            )
            st.plotly_chart(fig, width="stretch", key="completion_hist")
        with right:
            box_data = completion.loc[completion["wave"].ne("")]
            if not box_data.empty:
                fig = px.box(
                    box_data,
                    x="wave",
                    y="completion_percent",
                    points="outliers",
                    labels={
                        "wave": "Wave",
                        "completion_percent": "Active / scheduled (%)",
                    },
                    title="Completion by wave",
                )
                st.plotly_chart(fig, width="stretch", key="completion_box")
            else:
                _show_empty("No qualified surveys have a usable wave label.")

    st.subheader("Environmental relationships")
    environment = data.get("environmental_analysis")
    if environment.empty:
        _show_empty("Generated environmental correlation summaries are unavailable.")
        return
    scope_options = ["overall"] + _wave_order(
        environment.loc[environment["scope"] == "wave", "wave"]
        .dropna()
        .astype(str)
        .tolist()
    )
    scope = st.selectbox(
        "Correlation scope",
        options=scope_options,
        key="environment_scope",
    )
    scoped = environment.loc[environment["scope"].astype(str) == scope].copy()
    correlation_fields = [
        "pearson_r_environment_vs_positive_flag_rate_per_active_hour",
        "pearson_r_environment_vs_event_count_rate_per_active_hour",
    ]
    available = [field for field in correlation_fields if field in scoped.columns]
    if available:
        for field in available:
            scoped[field] = _numeric(scoped[field])
        chart = scoped.melt(
            id_vars=["environmental_variable", "valid_environment_value_survey_count"],
            value_vars=available,
            var_name="measure",
            value_name="Pearson r",
        ).dropna(subset=["Pearson r"])
        if chart.empty:
            _show_empty("Correlation estimates are unavailable for this scope.")
        else:
            chart["measure"] = chart["measure"].map(
                {
                    correlation_fields[0]: "Positive flags / active hour",
                    correlation_fields[1]: "Event counts / active hour",
                }
            )
            fig = px.bar(
                chart,
                x="environmental_variable",
                y="Pearson r",
                color="measure",
                barmode="group",
                hover_data=["valid_environment_value_survey_count"],
                labels={
                    "environmental_variable": "Environmental measure",
                    "Pearson r": "Descriptive Pearson correlation",
                },
                title="Environment and observed rates (descriptive)",
            )
            fig.add_hline(y=0, line_dash="dash", line_color="#64748b")
            st.plotly_chart(fig, width="stretch", key="environment_corr")
            st.caption(
                "Correlations are descriptive, not causal. Pair counts and "
                "valid environment counts are shown in the table."
            )
            st.dataframe(scoped, width="stretch", hide_index=True)


def _render_habitat(data: DashboardData) -> None:
    """Compare measured habitat fields across observed normalized waves."""
    st.title("Habitat analysis")
    st.caption(
        "Means are descriptive summaries of the source measurements. "
        "Invalid and missing numeric values are excluded from each mean, "
        "with valid counts shown alongside."
    )
    summary = habitat_wave_summary(data.get("habitat"))
    if summary.empty:
        _show_empty("Habitat-by-wave source data is missing or has no usable wave labels.")
        return

    metric = st.selectbox(
        "Habitat measure",
        options=list(HABITAT_FIELDS),
        format_func=lambda field: HABITAT_FIELDS[field],
        key="habitat_metric",
    )
    mean_column = "{}_mean".format(metric)
    count_column = "{}_valid_count".format(metric)
    chart = summary.loc[:, ["wave", "source_records", mean_column, count_column]].copy()
    chart = chart.dropna(subset=[mean_column])
    if chart.empty:
        _show_empty("No valid values are available for this habitat measure.")
    else:
        fig = px.bar(
            chart,
            x="wave",
            y=mean_column,
            color="wave",
            hover_data=["source_records", count_column],
            labels={
                "wave": "Wave",
                mean_column: "Mean {}".format(HABITAT_FIELDS[metric].lower()),
                "source_records": "Source records",
                count_column: "Valid values",
            },
            title="{} by wave".format(HABITAT_FIELDS[metric]),
        )
        st.plotly_chart(fig, width="stretch", key="habitat_chart")
    st.dataframe(summary, width="stretch", hide_index=True)


def _render_candidates(data: DashboardData) -> None:
    """Show existing conservative follow-up signals without extinction claims."""
    st.title("Ghost population follow-up signals")
    st.warning(
        "These rows are follow-up candidates from a provisional observation "
        "baseline, not confirmed ghost populations, extinctions, or absences. "
        "No occupancy-probability model was fitted."
    )
    candidates = data.get("candidates")
    if candidates.empty:
        _show_empty("The generated candidate output is unavailable.")
        return

    work = candidate_region_labels(candidates)
    work["__wave_key"] = work["wave"].map(_normalize_wave)
    regions = sorted(work["__region_label"].astype(str).unique())
    waves = _wave_order(work["__wave_key"].tolist())
    species = sorted(work["species_id"].dropna().astype(str).unique())
    region_filter = st.multiselect(
        "Region",
        options=regions,
        default=regions,
        key="candidate_region_filter",
    )
    wave_filter = st.multiselect(
        "Wave",
        options=waves,
        default=waves,
        key="candidate_wave_filter",
    )
    species_filter = st.multiselect(
        "Species",
        options=species,
        default=species,
        key="candidate_species_filter",
    )
    filtered = work.loc[
        work["__wave_key"].isin(wave_filter)
        & work["species_id"].astype(str).isin(species_filter)
    ].copy()
    filtered = filtered.loc[
        filtered["__region_label"].astype(str).isin(region_filter)
    ]

    cols = st.columns(3)
    cols[0].metric("Candidate signal rows", "{:,}".format(len(filtered)))
    cols[1].metric("Sites represented", "{:,}".format(_distinct_count(filtered, "site_id")))
    cols[2].metric("Species represented", "{:,}".format(_distinct_count(filtered, "species_id")))
    if filtered.empty:
        _show_empty("No candidate signals match the selected filters.")
        return

    left, right = st.columns(2)
    with left:
        counts = filtered.groupby("__wave_key").size().rename("Candidate rows").reset_index()
        fig = px.bar(
            counts,
            x="__wave_key",
            y="Candidate rows",
            color="__wave_key",
            labels={"__wave_key": "Wave"},
            title="Follow-up signals by wave",
        )
        st.plotly_chart(fig, width="stretch", key="candidate_wave_chart")
    with right:
        counts = (
            filtered.groupby("species_id")
            .size()
            .rename("Candidate rows")
            .reset_index()
            .sort_values("Candidate rows", ascending=False)
        )
        fig = px.bar(
            counts,
            x="species_id",
            y="Candidate rows",
            labels={"species_id": "Species"},
            title="Follow-up signals by species",
        )
        st.plotly_chart(fig, width="stretch", key="candidate_species_chart")

    display_columns = [
        "site_id",
        "__region_label",
        "species_id",
        "__wave_key",
        "survey_count",
        "negative_reported_detection_count",
        "missing_detector_key_count",
        "qualified_effort_minutes",
        "candidate_interpretation",
    ]
    display = filtered.loc[
        :, [column for column in display_columns if column in filtered.columns]
    ].rename(
        columns={
            "__wave_key": "wave",
            "__region_label": "region",
        }
    )
    st.dataframe(display, width="stretch", hide_index=True)
    st.caption(
        "Candidate signals require repeated complete observed non-detections "
        "with qualified effort. Missing detector keys remain unknown; they "
        "are not treated as negative detections. Rows without a source region "
        "remain visible under `Region unavailable`."
    )


def _render_optimization(data: DashboardData) -> None:
    """Show the generated field plan, actual costs, scores, and reasons."""
    st.title("Field optimization")
    st.caption(
        "This view reuses the generated site selection. It does not rerun or "
        "change the optimization."
    )
    selected = data.get("selected_sites")
    if selected.empty:
        _show_empty("The generated field-optimization output is unavailable.")
        return

    costs = _numeric(selected["audit_cost"])
    total_cost = float(costs.sum()) if not costs.empty else np.nan
    remaining = (
        RESOURCE_BUDGET - total_cost if np.isfinite(total_cost) else np.nan
    )
    cols = st.columns(3)
    cols[0].metric("Selected sites", "{:,}".format(len(selected)))
    cols[1].metric(
        "Selected audit cost",
        "{:g} / {}".format(total_cost, RESOURCE_BUDGET)
        if np.isfinite(total_cost)
        else "Unavailable",
    )
    cols[2].metric(
        "Budget remaining",
        "{:g}".format(remaining) if np.isfinite(remaining) else "Unavailable",
    )

    regions = _wave_order(
        selected["region"].dropna().astype(str).tolist()
    ) if "region" in selected.columns else []
    region_filter = st.multiselect(
        "Region filter",
        options=regions,
        default=regions,
        key="optimization_region_filter",
    )
    display = selected.loc[
        selected["region"].astype(str).isin(region_filter)
    ].copy()
    left, right = st.columns(2)
    with left:
        region_counts = (
            selected.groupby("region").size().rename("Selected sites").reset_index()
        )
        fig = px.bar(
            region_counts,
            x="region",
            y="Selected sites",
            color="region",
            title="Selected sites by region",
        )
        st.plotly_chart(fig, width="stretch", key="optimization_regions")
    with right:
        chart = selected.loc[:, ["site_id", "audit_cost", "prioritization_score"]].copy()
        chart["audit_cost"] = _numeric(chart["audit_cost"])
        chart["prioritization_score"] = _numeric(chart["prioritization_score"])
        chart = chart.sort_values(
            "prioritization_score", ascending=False
        ).reset_index(drop=True)
        chart["cumulative_cost"] = chart["audit_cost"].cumsum()
        fig = px.bar(
            chart,
            x="site_id",
            y="audit_cost",
            color="prioritization_score",
            hover_data=["prioritization_score", "cumulative_cost"],
            title="Actual site costs (total budget: {})".format(RESOURCE_BUDGET),
            labels={"site_id": "Selected site", "audit_cost": "Audit cost"},
        )
        st.plotly_chart(fig, width="stretch", key="optimization_costs")

    table_columns = [
        "selection_rank",
        "site_id",
        "region",
        "audit_cost",
        "prioritization_score",
        "candidate_signal_count",
        "distinct_candidate_species_count",
        "candidate_negative_observation_count",
        "selection_reason",
    ]
    st.dataframe(
        display.loc[
            :, [column for column in table_columns if column in display.columns]
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Scores prioritize observed follow-up evidence, species coverage, and "
        "conservation weights; selection signals are not occupancy findings."
    )


def main() -> None:
    """Run the Streamlit dashboard using paths relative to this application."""
    st.set_page_config(
        page_title="The Ghost Population | Ooty Hacks 2026",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        :root { --forest: #173c32; --moss: #6b8f71; --mist: #eef4ef; }
        .stApp { background: linear-gradient(180deg, #f8fbf8 0%, #ffffff 40%); }
        [data-testid="stSidebar"] { background: #edf4ee; }
        [data-testid="stMetric"] {
            background: white; border: 1px solid #dce8dd; padding: 1rem;
            border-radius: 0.8rem; box-shadow: 0 2px 8px rgba(23,60,50,.06);
        }
        h1, h2, h3 { color: var(--forest); }
        </style>
        """,
        unsafe_allow_html=True,
    )

    data = load_dashboard_data()
    st.sidebar.title("Ooty Hacks 2026")
    st.sidebar.caption("THE GHOST POPULATION")
    page = st.sidebar.radio(
        "Dashboard section",
        (
            "Overview",
            "Data quality",
            "Sampling bias",
            "Habitat analysis",
            "Ghost population",
            "Field optimization",
        ),
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Observation-based summaries only. Unknown observations are not "
        "classified as non-detections."
    )
    _show_warnings(data)

    renderers = {
        "Overview": _render_overview,
        "Data quality": _render_data_quality,
        "Sampling bias": _render_sampling,
        "Habitat analysis": _render_habitat,
        "Ghost population": _render_candidates,
        "Field optimization": _render_optimization,
    }
    renderers[page](data)


if __name__ == "__main__":
    main()
