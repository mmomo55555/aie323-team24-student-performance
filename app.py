"""AIE323 Team 24 student performance dashboard."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import dotenv_values
from streamlit.errors import StreamlitSecretNotFoundError

from assistant import DEFAULT_MODEL, SUGGESTED, answer_question
from utils import (FIELDS, HELP, RISKS, RISK_COLORS, SCENARIOS, STUDY_BANDS, cluster_risk,
                   cluster_silhouette, load_model, pipeline_feature_info, predict, pretty_model,
                   profile_for, raw_fields, raw_students, read_csv, read_json, scenario_fields,
                   students)

st.set_page_config(page_title="Student Performance Lab", page_icon="📊", layout="wide")

APP_ROOT = Path(__file__).resolve().parent
VIOLET, SKY, TEXT = "#b197ff", "#6dd9ff", "#f0eff8"
MUTED = "#b7b7cb"
HEATMAP = ["#242039", "#4f397f", "#7353ad"]
DIVERGING = ["#ff8b9a", "#242039", "#6dd9ff"]
PROFILE_COLORS = {"Original": "#8e94b0", "Modified": VIOLET}
SCENARIO_TITLES = [key.title() for key in SCENARIOS]
ANALYTICAL_TYPES = {
    "Nominal": [
        "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian",
        "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic",
    ],
    "Ordinal code": [
        "Medu", "Fedu", "traveltime", "studytime", "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    ],
    "Discrete numeric": ["age", "failures", "absences", "G1", "G2", "G3"],
}
COLUMN_TYPE_MAP = {col: kind for kind, cols in ANALYTICAL_TYPES.items() for col in cols}
COLUMN_MEANINGS = {
    **{k: v[0] for k, v in FIELDS.items()},
    "G3": "Final course grade (target)",
}
FEATURE_LABELS = {
    "parent_edu": "Mean parental education",
    "alcohol_use": "Weighted alcohol-use rating",
    "support_count": "Number of academic support sources",
    "log_absences": "Log-transformed absences",
    "grade_trend": "Change between period grades",
}
FEATURE_DEFINITIONS = {
    "parent_edu": "Average of the two parental education ratings.",
    "alcohol_use": "Average of the weekday and weekend ratings, weighted by five weekdays and two weekend days.",
    "support_count": "Number of Yes responses for school support, family support, and paid classes.",
    "log_absences": "Natural logarithm of one plus recorded absences.",
    "grade_trend": "Second-period grade minus first-period grade.",
}
TEST_METRICS = {
    "classification": {
        "accuracy": "Accuracy", "macro_f1": "Macro F1", "balanced_acc": "Balanced accuracy",
        "high_recall": "High-risk recall",
    },
    "regression": {"MAE": "MAE (grade points)", "RMSE": "RMSE (grade points)", "R2": "R²"},
}
st.html(APP_ROOT / ".streamlit" / "dashboard.css")


def heading(title, text):
    with st.container(key="page_intro", gap="small"):
        st.title(title)
        st.caption(text)


def chart(fig, height=325, top_margin=16):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=12, r=12, t=top_margin, b=12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="", colorway=[VIOLET, SKY, "#fac571"],
        hoverlabel=dict(namelength=-1, bgcolor="#29283d", bordercolor="#60558d", font_color=TEXT),
        font=dict(family="system-ui, sans-serif", color=TEXT), barcornerradius=5,
    )
    fig.update_xaxes(gridcolor="#34344a", zerolinecolor="#50506b", tickfont_color=MUTED)
    fig.update_yaxes(gridcolor="#34344a", zerolinecolor="#50506b", tickfont_color=MUTED)
    fig.update_traces(selector=dict(type="bar"), insidetextfont_color="#101018", outsidetextfont_color=TEXT)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False, "displayModeBar": False})


def table(frame, formats=None):
    if formats:
        frame = frame.style.format(formats)
    st.dataframe(frame, hide_index=True, width="stretch")


def feature_label(field):
    if field in FIELDS:
        return FIELDS[field][0]
    return FEATURE_LABELS.get(field, field)


def scenario_table(scenario):
    with st.expander("Compare Early, Mid, and Late feature availability"):
        rows = []
        for stage, description in SCENARIOS.items():
            fields = scenario_fields(stage)
            grades = ", ".join(key for key in ("G1", "G2") if key in fields) or "None"
            rows.append({"Stage": stage.title(), "When to use it": description,
                         "Previous grades": grades, "Pipeline input fields": len(fields)})
        table(pd.DataFrame(rows))
        st.caption("G1 and G2 are first- and second-period grades. G3 is the final grade. "
                   "The final grade and risk label are prediction targets excluded from all inputs.")
        st.markdown(f"**{scenario.title()} feature definitions**")
        fields = scenario_fields(scenario)
        table(pd.DataFrame([
            {"Feature": feature_label(key), "Source column": key,
             "Definition": FEATURE_DEFINITIONS.get(key, HELP.get(key, "Recorded student attribute"))}
            for key in fields
        ]))
        st.caption("Counts include recorded and derived inputs before encoding and feature selection. "
                   "Source: Phase 2 preprocessing notebook and Phase 5 model manifest.")


def tuned_test_row(kind, scenario):
    frame = read_csv(f"{kind}_test.csv", results=True)
    return frame.loc[frame.scenario.eq(scenario) & frame.version.eq("tuned")].iloc[0]


def model_context(scenario):
    models = read_json("manifest.json", True)["models"][scenario]
    test_size = len(read_json("split.json")["test"])
    scores = {kind: tuned_test_row(kind, scenario) for kind in TEST_METRICS}
    st.markdown(f"**Risk classifier** {pretty_model(models['clf'])}  ·  "
                f"**Grade regressor** {pretty_model(models['reg'])}")
    st.caption(f"{scenario.title()} uses {len(scenario_fields(scenario))} pipeline input fields "
               f"including {len(raw_fields(scenario))} recorded attributes. {SCENARIOS[scenario]}.")
    st.caption(f"Held-out results · Macro F1 {scores['classification'].macro_f1:.3f} · "
               f"Grade RMSE {scores['regression'].RMSE:.3f} points")
    with st.expander(f"Model performance on {test_size} held-out students"):
        table(pd.DataFrame([
            {"Task": kind.title(), "Metric": label, "Held-out result": f"{scores[kind][key]:.3f}"}
            for kind, labels in TEST_METRICS.items() for key, label in labels.items()
        ]))
        st.caption("These metrics describe performance across the held-out group. "
                   "Macro F1 weights the risk classes equally. RMSE gives larger grade errors more weight.")
    scenario_table(scenario)


def findings():
    clf = read_csv("classification_test.csv", results=True).query("version == 'tuned'").set_index("scenario")
    reg = read_csv("regression_test.csv", results=True).query("version == 'tuned'").set_index("scenario")
    errors = read_csv("error_analysis.csv", results=True).set_index("scenario")
    counts, shares = cluster_risk()
    high = shares["High"].idxmax()
    other = shares["High"].idxmin()
    rule = read_csv("association_rules.csv").query("view == 'all'").nlargest(1, "lift").iloc[0]
    with st.expander("Evidence-based findings"):
        st.markdown(
            f"- **Prior grades add predictive information.** Early-to-Late held-out macro F1 moved "
            f"from {clf.loc['early', 'macro_f1']:.3f} to {clf.loc['late', 'macro_f1']:.3f}. "
            f"Grade RMSE went from {reg.loc['early', 'RMSE']:.3f} to {reg.loc['late', 'RMSE']:.3f} points. "
            "Update screening when the next period grade becomes available."
            f"\n- **Allow for missed cases in Early screening.** Early missed {errors.loc['early', 'missed_high']} "
            f"of {errors.loc['early', 'high_total']} High-risk test records. Check attendance and teacher observations as well."
            f"\n- **The behavior groups have different observed risk rates.** Cluster {high} had "
            f"{counts.loc[high, 'High']}/{counts.loc[high].sum()} High-risk students ({shares.loc[high, 'High']:.1%}). "
            f"Cluster {other} had {counts.loc[other, 'High']}/{counts.loc[other].sum()} "
            f"({shares.loc[other, 'High']:.1%}). Use these group rates to guide investigation."
            f"\n- **Association rules can guide follow-up.** The highest-lift exported rule, "
            f"{rule['rule'].replace('_', ' ')} → High risk, had {rule['confidence']:.1%} confidence "
            f"among {rule['students']} matching students and a lift of {rule['lift']:.2f}."
            f"\n- **Zero grades merit separate error review.** In Early, grade MAE was "
            f"{errors.loc['early', 'MAE_zero']:.2f} points for the {errors.loc['early', 'zero_count']} test records "
            f"with a zero grade and {errors.loc['early', 'MAE_nonzero']:.2f} for other records."
        )
        st.caption("Sources: Phase 3 cluster and rule exports, and Phase 5 held-out metrics and error analysis.")
    with st.expander("Limitations and future improvements"):
        summary = (APP_ROOT / "phase5_results" / "summary.md").read_text(encoding="utf-8")
        st.markdown(summary.split("## Limitations and future work", maxsplit=1)[1].strip())


def overview():
    heading("Student Academic Performance & Risk",
            "AIE323 Data Mining · Team 24 · UCI Mathematics cohort")
    df = students()
    with st.container(key="overview_stats"):
        a, b, c, d = st.columns(4)
        a.metric("Mathematics records", f"{len(df):,}")
        b.metric("Schools", df.school.nunique())
        c.metric("Mean final grade", f"{df.G3.mean():.2f} / 20")
        d.metric("Observed High risk", f"{df.risk_level.eq('High').mean():.1%}")
    a, b = st.columns([1.25, 1])
    with a, st.container(key="overview_grades"):
        st.subheader("Final grade distribution")
        grades = df.G3.value_counts().reindex(range(21), fill_value=0).rename_axis("Grade").reset_index(name="Records")
        chart(px.bar(grades, x="Grade", y="Records", color_discrete_sequence=[VIOLET])
              .update_xaxes(dtick=2, showgrid=False), 280)
        st.caption(f"The median is {df.G3.median():.0f}/20. The {df.G3.eq(0).sum()} zero grades were retained for evaluation.")
    with b, st.container(key="overview_risk"):
        st.subheader("Observed risk categories")
        risk = df.risk_level.value_counts().reindex(RISKS).rename_axis("Risk").reset_index(name="Records")
        chart(px.bar(risk, x="Risk", y="Records", color="Risk", color_discrete_map=RISK_COLORS,
                     text_auto=True).update_xaxes(showgrid=False).update_layout(showlegend=False), 280)
        st.caption("High 0–9 · Medium 10–13 · Low 14–20")
    with st.expander("Explore grades by past failures and period marks"):
        a, b = st.columns(2)
        with a:
            st.subheader("Final grades by past failures")
            chart(px.box(df, x="failures", y="G3", points="outliers",
                         labels={"failures": "Past failures", "G3": "Final grade / 20"},
                         color_discrete_sequence=[SKY]))
            medians = df.groupby("failures").G3.median()
            st.caption(f"The median is {medians.loc[0]:.0f} for records with zero past failures and {medians.loc[1]:.0f} with one. "
                       "The groups differ in size and can differ in other characteristics.")
        with b:
            st.subheader("How period grades relate")
            cor = df[["G1", "G2", "G3"]].corr(method="spearman")
            chart(px.imshow(cor, text_auto=".2f", zmin=0, zmax=1, color_continuous_scale=HEATMAP,
                            labels={"color": "Spearman ρ"}, aspect="auto"))
            st.caption(f"G3 is strongly related to G1 ({cor.loc['G3', 'G1']:.2f}) and G2 ({cor.loc['G3', 'G2']:.2f}). "
                       "The scenarios enforce when each period grade can enter the model.")
    with st.expander("Dataset and EDA notes"):
        st.write("The cohort covers secondary-school mathematics in Portugal. The dataset combines school reports and "
                 "questionnaires. G3 denotes the final grade, and 10/20 is the passing boundary.")
        st.markdown(f"Each original record has 33 columns, spanning grades, academic history, family background "
                    f"and behavior. The median absence count is {df.absences.median():.0f} and the observed maximum is "
                    f"{df.absences.max()}. The notebooks include the full data dictionary and ten interpreted EDA figures.")
        st.markdown("[UCI Student Performance data and codebook](https://doi.org/10.24432/C5TG7T)")
    findings()


def eda_group_box(df, column, labels, title, xlabel, note, color=SKY):
    st.subheader(title)
    levels = list(labels) if labels else sorted(df[column].unique())
    summary = df.groupby(column, sort=False)["G3"].agg(["size", "median"]).reindex(levels)
    tick_map = {level: f"{labels.get(level, level)} (n={int(summary.loc[level, 'size'])})" for level in levels}
    plot = df[[column, "G3"]].copy()
    plot["Group"] = plot[column].map(tick_map)
    fig = px.box(
        plot, x="Group", y="G3", points="outliers",
        category_orders={"Group": [tick_map[level] for level in levels]},
        labels={"Group": xlabel, "G3": "Final grade G3 (0–20)"},
        color_discrete_sequence=[color],
    ).update_yaxes(range=[-1, 21]).update_xaxes(showgrid=False)
    chart(fig, 320)
    medians = ", ".join(f"{labels.get(level, level)}: {summary.loc[level, 'median']:g}/20" for level in levels)
    st.caption(f"Group medians: {medians}. {note}")


def eda_page():
    heading("Exploratory Data Analysis",
            "Interactive reproduction of Phase 1 EDA on the UCI Mathematics dataset (395 student records).")
    df = raw_students()
    zero_g3 = int(df["G3"].eq(0).sum())
    missing_total = int(df.isna().sum().sum())
    with st.container(key="eda_stats"):
        a, b, c, d = st.columns(4)
        a.metric("Student records", f"{len(df):,}")
        b.metric("Original attributes", df.shape[1])
        c.metric("Missing values", missing_total)
        d.metric("Zero final grades (G3 = 0)", f"{zero_g3} ({zero_g3 / len(df):.1%})")
    st.caption("All 10 visualizations below reproduce the Phase 1 EDA notebook using the raw semicolon-delimited "
               "dataset (`student-mat.csv`). All zero grades are retained. Group comparisons and correlations are "
               "exploratory associations and do not establish causation.")

    with st.expander("Dataset profile, attribute types, and numerical summary"):
        st.markdown("**Attribute schema (33 columns: 17 nominal, 10 ordinal codes, 6 discrete numeric)**")
        schema_rows = [
            {"Column": col, "Description": COLUMN_MEANINGS.get(col, col),
             "Analytical type": COLUMN_TYPE_MAP.get(col, "Other"),
             "Storage dtype": str(df[col].dtype), "Unique values": int(df[col].nunique())}
            for col in df.columns
        ]
        table(pd.DataFrame(schema_rows))
        st.markdown("**Numerical summary of discrete numeric attributes**")
        desc = df[["age", "failures", "absences", "G1", "G2", "G3"]].describe().T.reset_index()
        desc = desc.rename(columns={"index": "Column", "count": "Count", "mean": "Mean", "std": "SD",
                                    "min": "Min", "25%": "Q1 (25%)", "50%": "Median", "75%": "Q3 (75%)", "max": "Max"})
        table(desc.round(2))

    # --- Section 1: Academic Performance ---
    st.markdown("### Academic Performance")
    a, b = st.columns(2)
    with a:
        st.subheader("1. Final grade distribution (G3)")
        grades = df["G3"].value_counts().reindex(range(21), fill_value=0).rename_axis("G3 (0–20)").reset_index(name="Records")
        chart(px.bar(grades, x="G3 (0–20)", y="Records", color_discrete_sequence=[VIOLET])
              .update_xaxes(dtick=2, showgrid=False), 320)
        st.caption(f"The median final grade is {df['G3'].median():.0f}/20 (mean {df['G3'].mean():.2f}, SD {df['G3'].std():.2f}). "
                   f"{zero_g3} of {len(df)} records ({zero_g3 / len(df):.1%}) have G3 = 0, forming a distinct lower spike "
                   "that is retained rather than dropped because its cause is not recorded in the source file.")
    with b:
        st.subheader("2. Grades across academic periods")
        melted = df[["G1", "G2", "G3"]].melt(var_name="Period", value_name="Grade (0–20)")
        chart(px.box(melted, x="Period", y="Grade (0–20)", points="outliers", color="Period",
                     color_discrete_sequence=[SKY, VIOLET, "#64dfb5"])
              .update_yaxes(range=[-1, 21]).update_xaxes(showgrid=False).update_layout(showlegend=False), 320)
        med = df[["G1", "G2", "G3"]].median()
        st.caption(f"Period medians remain steady at {med['G1']:.0f}, {med['G2']:.0f}, and {med['G3']:.0f}/20, while spread "
                   f"widens in G3. Zero grades increase from {int(df['G1'].eq(0).sum())} in G1 to "
                   f"{int(df['G2'].eq(0).sum())} in G2 and {zero_g3} in G3.")

    a, b = st.columns(2)
    with a:
        eda_group_box(
            df, "failures", {}, "3. Final grade by past class failures", "Recorded past class failures",
            "Students with zero prior failures have a markedly higher median grade than those with one or more. "
            "Group sizes are unequal and other factors may differ across groups.",
            color=SKY,
        )
    with b:
        eda_group_box(
            df, "schoolsup", {"no": "No", "yes": "Yes"}, "4. Final grade by extra school support",
            "Receiving extra school support",
            "Students receiving extra school support show a lower median G3 and smaller group size. "
            "This reflects observational association—extra support is often targeted at struggling students—rather than a causal harm.",
            color=VIOLET,
        )

    # --- Section 2: Behavioral Factors ---
    st.markdown("### Behavioral Factors")
    a, b = st.columns(2)
    with a:
        eda_group_box(
            df, "studytime", {1: "<2 h", 2: "2–5 h", 3: "5–10 h", 4: ">10 h"},
            "5. Final grade by weekly study time", "Self-reported weekly study time",
            "Higher self-reported study bands show modestly higher medians (10–12/20) with substantial overlap across boxes "
            "and a small sample in the >10 h band.",
            color=SKY,
        )
    with b:
        st.subheader("6. Absence distribution")
        max_abs = int(df["absences"].max())
        edges = list(range(0, max_abs + 6, 5))
        labels_bins = [f"{edges[i]}–{edges[i + 1] - 1}" for i in range(len(edges) - 1)]
        binned = pd.cut(df["absences"], bins=[e - 0.5 for e in edges], labels=labels_bins)
        counts = binned.value_counts(sort=False).rename_axis("Absence range (days)").reset_index(name="Records")
        chart(px.bar(counts, x="Absence range (days)", y="Records", color_discrete_sequence=[VIOLET])
              .update_xaxes(showgrid=False, tickangle=-35), 320)
        q75 = df["absences"].quantile(0.75)
        st.caption(f"Absences are strongly right-skewed: median {df['absences'].median():.0f}, 75th percentile {q75:.0f}, "
                   f"mean {df['absences'].mean():.2f}, and maximum {max_abs}. This upper tail motivated evaluating "
                   "a log transformation in Phase 2.")

    st.subheader("7. Absences vs. final grade")
    points = df.groupby(["absences", "G3"]).size().rename("Records").reset_index()
    absence_rho = float(df[["absences", "G3"]].corr(method="spearman").iloc[0, 1])
    chart(px.scatter(
        points, x="absences", y="G3", size="Records", size_max=22, opacity=0.72,
        color_discrete_sequence=[SKY],
        labels={"absences": "Recorded absences", "G3": "Final grade G3 (0–20)", "Records": "Students"},
    ).update_yaxes(range=[-1, 21]), 340)
    st.caption(f"Spearman ρ is {absence_rho:+.2f} (weak overall rank correlation). Larger markers represent repeated "
               f"(absences, G3) pairs; notably, all {zero_g3} records with G3 = 0 appear at 0 absences, creating a non-monotonic "
               "pattern that requires context alongside other predictors.")

    # --- Section 3: Demographic Analysis ---
    st.markdown("### Demographic Analysis")
    a, b = st.columns(2)
    with a:
        eda_group_box(
            df, "sex", {"F": "Female", "M": "Male"}, "8. Final grade by recorded sex", "Recorded sex",
            "Distributions overlap heavily with a one-point difference in medians; observational group comparisons "
            "cannot isolate demographic effects from other covariates.",
            color=VIOLET,
        )
    with b:
        eda_group_box(
            df, "address", {"U": "Urban", "R": "Rural"}, "9. Final grade by residence", "Home area",
            "Urban students represent a larger share of the cohort and have a slightly higher median grade, "
            "though both groups span nearly the full 0–20 range.",
            color=SKY,
        )

    # --- Section 4: Correlation Analysis ---
    st.markdown("### Correlation Analysis")
    st.subheader("10. Spearman rank correlation matrix")
    corr_cols = ["age", "studytime", "failures", "absences", "goout", "Medu", "G1", "G2", "G3"]
    corr = df[corr_cols].corr(method="spearman")
    fig_corr = px.imshow(
        corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=DIVERGING,
        labels={"color": "Spearman ρ"}, aspect="auto",
    ).update_xaxes(tickangle=-30)
    chart(fig_corr, 480)
    st.caption(f"Rank correlations with G3 are strongest for G2 ({corr.loc['G3', 'G2']:+.2f}) and G1 ({corr.loc['G3', 'G1']:+.2f}), "
               f"followed by past failures ({corr.loc['G3', 'failures']:+.2f}), mother's education ({corr.loc['G3', 'Medu']:+.2f}), "
               f"going out ({corr.loc['G3', 'goout']:+.2f}), and age ({corr.loc['G3', 'age']:+.2f}). "
               "These values measure monotonic association, not causation, and whether G1 or G2 can be used depends on the prediction stage.")


PHASE2_SCALER_CV = pd.DataFrame([
    {"Scenario": "Early", "StandardScaler": 0.475, "MinMaxScaler": 0.443, "RobustScaler": 0.468},
    {"Scenario": "Mid", "StandardScaler": 0.752, "MinMaxScaler": 0.663, "RobustScaler": 0.711},
    {"Scenario": "Late", "StandardScaler": 0.847, "MinMaxScaler": 0.728, "RobustScaler": 0.846},
])
PHASE2_SELECTOR_CV = pd.DataFrame([
    {"Method": "All features (passthrough)", "Early F1": 0.475, "Mid F1": 0.752, "Late F1": 0.847,
     "Early High Recall": 0.461, "Mid High Recall": 0.711, "Late High Recall": 0.827},
    {"Method": "Mutual Information (top 10)", "Early F1": 0.454, "Mid F1": 0.746, "Late F1": 0.856,
     "Early High Recall": 0.365, "Mid High Recall": 0.731, "Late High Recall": 0.817},
    {"Method": "Mutual Information (top 20)", "Early F1": 0.496, "Mid F1": 0.739, "Late F1": 0.868,
     "Early High Recall": 0.414, "Mid High Recall": 0.711, "Late High Recall": 0.836},
    {"Method": "Random Forest (SelectFromModel)", "Early F1": 0.527, "Mid F1": 0.760, "Late F1": 0.869,
     "Early High Recall": 0.520, "Mid High Recall": 0.731, "Late High Recall": 0.827},
    {"Method": "PCA (95% variance)", "Early F1": 0.494, "Mid F1": 0.757, "Late F1": 0.864,
     "Early High Recall": 0.462, "Mid High Recall": 0.730, "Late High Recall": 0.855},
])


def preprocessing_page():
    heading("Preprocessing & Feature Engineering",
            "How the Phase 2 pipeline audited, split, engineered, encoded, scaled, and filtered the data.")
    raw = raw_students()
    proc = students()
    split = read_json("split.json")
    features_meta = read_json("features.json")
    train_df = proc.loc[split["train"]]
    test_df = proc.loc[split["test"]]

    text_cols = raw.select_dtypes(exclude="number").columns
    missing_total = int(raw.isna().sum().sum())
    blank_total = int(raw[text_cols].apply(lambda s: s.astype(str).str.strip().eq("").sum()).sum())
    full_dups = int(raw.duplicated().sum())
    profile_dups = int(raw.duplicated(subset=raw.columns.drop(["G1", "G2", "G3"])).sum())

    invalid_num, invalid_cat = 0, 0
    audit_rows = []
    for col in raw.columns:
        if col in FIELDS:
            _, allowed = FIELDS[col]
            if isinstance(allowed[0], str):
                inv = int((~raw[col].isin(allowed)).sum())
                invalid_cat += inv
                spec = ", ".join(allowed)
                observed = ", ".join(sorted(raw[col].astype(str).unique()))
            else:
                low, high = allowed
                if col == "failures":
                    high = 4
                inv = int((~raw[col].between(low, high)).sum())
                invalid_num += inv
                spec = f"{low} to {high}"
                observed = f"{int(raw[col].min())} to {int(raw[col].max())}"
        else:
            inv = int((~raw[col].between(0, 20)).sum())
            invalid_num += inv
            spec = "0 to 20"
            observed = f"{int(raw[col].min())} to {int(raw[col].max())}"
        audit_rows.append({
            "Column": col, "Analytical type": COLUMN_TYPE_MAP.get(col, "Other"),
            "Dtype": str(raw[col].dtype), "Missing": int(raw[col].isna().sum()),
            "Unique": int(raw[col].nunique()), "Documented domain": spec,
            "Observed": observed, "Invalid": inv,
        })

    with st.container(key="prep_stats"):
        a, b, c, d = st.columns(4)
        a.metric("Raw shape", f"{raw.shape[0]} × {raw.shape[1]}")
        b.metric("Processed", f"{proc.shape[0]} × {proc.shape[1]}")
        c.metric("Missing / Dups", f"{missing_total} / {full_dups}")
        d.metric("Train / Test", f"{len(train_df)} / {len(test_df)}")
    st.caption(f"Processed `student_features.csv` keeps all {len(proc)} students with an anonymous `row_id` index, "
               f"adding 5 engineered features and the `risk_level` target to the {raw.shape[1]} raw attributes.")

    # --- Section 1: Data Quality & Feature Types ---
    st.markdown("### 1. Data Quality Audit & Feature Types")
    a, b = st.columns([1.2, 1])
    with a:
        st.subheader("Cleaning audit results")
        table(pd.DataFrame([
            {"Check": "Missing values (NaN)", "Found": missing_total, "Decision": "No imputation needed"},
            {"Check": "Blank text strings", "Found": blank_total, "Decision": "No text cleaning needed"},
            {"Check": "Fully duplicated rows", "Found": full_dups, "Decision": "No rows dropped"},
            {"Check": "Duplicate profiles (excl. G1–G3)", "Found": profile_dups, "Decision": "All 395 distinct"},
            {"Check": "Out-of-range numerics", "Found": invalid_num, "Decision": "All within UCI ranges"},
            {"Check": "Unexpected category labels", "Found": invalid_cat, "Decision": "All labels valid"},
        ]))
        st.caption("No cleaning, imputation, or row deletion was required; all 395 original records were preserved.")
    with b:
        st.subheader("Original attribute breakdown")
        type_df = pd.DataFrame([
            {"Type": kind, "Cols": len(cols),
             "Role": {
                 "Nominal": "One-Hot / binary 0–1",
                 "Ordinal code": "Ordered int, scaled",
                 "Discrete numeric": "Scaled (G3 = target)",
             }[kind]}
            for kind, cols in ANALYTICAL_TYPES.items()
        ])
        chart(px.bar(type_df, x="Type", y="Cols", text_auto=True,
                     color="Type", color_discrete_sequence=[VIOLET, SKY, "#64dfb5"],
                     labels={"Type": "", "Cols": "Columns"})
              .update_xaxes(showgrid=False).update_layout(showlegend=False), 235)
        table(type_df)

    with st.expander("Inspect column-by-column domain & missing-value audit (33 raw columns)"):
        table(pd.DataFrame(audit_rows))

    # --- Section 2: Outliers & Zero Grades ---
    st.markdown("### 2. Outlier Analysis & Zero-Grade Treatment")
    outlier_rows = []
    for col in ["age", "absences", "G1", "G2", "G3"]:
        q1, q3 = raw[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flagged = ~raw[col].between(low, high)
        vals = sorted(raw.loc[flagged, col].unique().tolist())
        val_text = ", ".join(str(v) for v in vals[:6]) + ("…" if len(vals) > 6 else "") if vals else "None"
        outlier_rows.append({
            "Column": col, "Fences": f"{low:.1f} to {high:.1f}",
            "Flagged": f"{int(flagged.sum())} ({flagged.mean() * 100:.1f}%)",
            "Values": val_text,
        })
    a, b = st.columns([1.15, 1])
    with a:
        st.subheader("1.5 × IQR outlier audit")
        table(pd.DataFrame(outlier_rows))
        st.caption("All flagged values lie inside documented valid ranges (age 22, absences 21–75, and 13 G2 = 0 records). "
                   "Phase 2 retained them as real observations and introduced `log_absences = ln(1 + absences)` to reduce skewness.")
    with b:
        st.subheader("Effect of log transform on absences")
        skew_raw = float(proc["absences"].skew())
        skew_log = float(proc["log_absences"].skew())
        view_abs = st.radio("Distribution to inspect", ["Raw absences", "Log-transformed absences"],
                            horizontal=True, key="prep_abs_view")
        if view_abs == "Raw absences":
            chart(px.histogram(proc, x="absences", nbins=20, color_discrete_sequence=[VIOLET],
                               labels={"absences": "Recorded absences", "count": "Records"})
                  .update_yaxes(title_text="Records").update_xaxes(showgrid=False), 255)
        else:
            chart(px.histogram(proc, x="log_absences", nbins=20, color_discrete_sequence=[SKY],
                               labels={"log_absences": "ln(1 + absences)", "count": "Records"})
                  .update_yaxes(title_text="Records").update_xaxes(showgrid=False), 255)
        st.caption(f"Skewness drops from {skew_raw:.2f} for raw absences to {skew_log:.2f} after `log1p`, while preserving zero absences as 0.")

    with st.expander("Zero final grades (G3 = 0) investigation and retention decision"):
        zero_mask = raw["G3"].eq(0)
        z_count = int(zero_mask.sum())
        z_g2 = int(raw.loc[zero_mask, "G2"].eq(0).sum())
        z_abs = int(raw.loc[zero_mask, "absences"].eq(0).sum())
        grp = np.where(zero_mask, "G3 = 0", "G3 > 0")
        comp = raw.groupby(grp)[["G1", "G2", "absences", "failures", "studytime", "age"]].mean().round(2).T.reset_index()
        comp = comp.rename(columns={"index": "Attribute", "G3 = 0": "Mean (G3 = 0)", "G3 > 0": "Mean (G3 > 0)"})
        table(comp, {"Mean (G3 = 0)": "{:.2f}", "Mean (G3 > 0)": "{:.2f}"})
        st.caption(f"{z_count} records ({z_count / len(raw):.1%}) have G3 = 0; all {z_abs} have 0 recorded absences and "
                   f"{z_g2} also have G2 = 0. Because withdrawal/non-attendance is unconfirmed in the source file, "
                   "Phase 2 kept all 38 records, and Phase 4 confirmed that removing them from training worsens validation performance.")

    # --- Section 3: Risk Target & Train/Test Split ---
    st.markdown("### 3. Risk Target Definition & Stratified Split")
    a, b = st.columns([1.1, 1])
    with a:
        st.subheader("Risk categories & split balance")
        split_rows = []
        for risk, band in RISKS.items():
            all_n = int(proc["risk_level"].eq(risk).sum())
            tr_n = int(train_df["risk_level"].eq(risk).sum())
            te_n = int(test_df["risk_level"].eq(risk).sum())
            split_rows.append({
                "Risk category": risk, "G3 range": band,
                "All (395)": f"{all_n} ({all_n / len(proc):.1%})",
                "Train (316)": f"{tr_n} ({tr_n / len(train_df):.1%})",
                "Test (79)": f"{te_n} ({te_n / len(test_df):.1%})",
            })
        table(pd.DataFrame(split_rows))
        st.caption("**Threshold justification:** In the Portuguese 0–20 grading scale, 10/20 is the passing boundary. "
                   "Grades 0–9 represent failing performance (High risk), 10–13 passing with moderate margin (Medium risk), "
                   "and 14–20 strong performance (Low risk). The single 80/20 split (`random_state=42`) is stratified by `risk_level`.")
    with b:
        st.subheader("Train vs. held-out class proportions")
        prop_rows = []
        for label, subset in [("Training (316)", train_df), ("Held-out test (79)", test_df)]:
            for risk in RISKS:
                prop_rows.append({"Split": label, "Risk": risk, "Share": float(subset["risk_level"].eq(risk).mean())})
        chart(px.bar(pd.DataFrame(prop_rows), x="Risk", y="Share", color="Split", barmode="group", text_auto=".1%",
                     color_discrete_map={"Training (316)": VIOLET, "Held-out test (79)": SKY})
              .update_yaxes(tickformat=".0%", range=[0, 0.54]).update_xaxes(showgrid=False)
              .update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)), 305, top_margin=40)

    # --- Section 4: Engineered Features ---
    st.markdown("### 4. Engineered Features & Formulas")
    eng_specs = [
        ("parent_edu", "(Medu + Fedu) / 2", "Early, Mid, Late", "Mean parental education"),
        ("alcohol_use", "(5·Dalc + 2·Walc) / 7", "Early, Mid, Late", "Day-weighted weekly alcohol use"),
        ("support_count", "Yes count (schoolsup, famsup, paid)", "Early, Mid, Late", "Total support sources (0–3)"),
        ("log_absences", "ln(1 + absences)", "Early, Mid, Late", "Compresses absence skewness"),
        ("grade_trend", "G2 − G1", "Late only", "Period 1→2 grade change"),
    ]
    train_corr = train_df[[name for name, *_ in eng_specs] + ["G3"]].corr(method="spearman")["G3"]
    table(pd.DataFrame([
        {"Feature": name, "Formula": formula, "Stages": stages,
         "Train ρ (G3)": round(float(train_corr[name]), 3), "Purpose": purpose}
        for name, formula, stages, purpose in eng_specs
    ]), {"Train ρ (G3)": "{:+.3f}"})
    st.caption("All five engineered features are strictly row-wise (`artifacts/features.py:add_features`), so nothing is learned "
               "across students. Spearman correlations above are computed on the 316 training records only.")

    # --- Section 5: Encoding, Scaling & Feature Selection ---
    st.markdown("### 5. Encoding, Scaling & Feature Selection")
    a, b = st.columns([1.2, 1])
    with a:
        st.subheader("Feature counts through the pipeline")
        stage_counts = []
        for stage in SCENARIOS:
            clf_info = pipeline_feature_info(stage, "clf")
            reg_info = pipeline_feature_info(stage, "reg")
            stage_counts.extend([
                {"Stage": stage.title(), "Step": "Inputs", "Features": clf_info["inputs"]},
                {"Stage": stage.title(), "Step": "Encoded", "Features": clf_info["encoded"]},
                {"Stage": stage.title(), "Step": "Selected (Clf)", "Features": len(clf_info["selected"])},
                {"Stage": stage.title(), "Step": "Selected (Reg)", "Features": len(reg_info["selected"])},
            ])
        chart(px.bar(pd.DataFrame(stage_counts), x="Stage", y="Features", color="Step", barmode="group", text_auto=True,
                     category_orders={"Stage": SCENARIO_TITLES},
                     color_discrete_sequence=["#8e94b0", VIOLET, SKY, "#64dfb5"])
              .update_xaxes(showgrid=False)
              .update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)), 325, top_margin=44)
        st.caption("Counts read directly from the fitted Phase 5 pipelines. Binary categories encode to 1 column (`drop='if_binary'`); "
                   "multi-class nominal fields use One-Hot Encoding (`handle_unknown='ignore'`).")
    with b:
        st.subheader("Encoding, scaling & selection choices")
        st.markdown(
            "- **Encoding:** `OneHotEncoder(drop='if_binary', handle_unknown='ignore')` expands the 17 nominal columns "
            "into 30 binary/one-hot columns while preserving ordered integer codes for ordinal variables.\n"
            "- **Scaling:** `StandardScaler` was chosen over `MinMaxScaler` and `RobustScaler` after achieving the highest "
            "5-fold training-CV macro F1 in all three scenarios.\n"
            "- **Feature selection:** `SelectFromModel` using a 200-tree Random Forest (classifier for risk, regressor for G3) "
            "outperformed all-features, Mutual Information (k=10, k=20), and PCA (95% variance) in macro F1 across all stages.\n"
            "- **Clustering features:** Phase 2 prepared a separate grade-free matrix of "
            f"**{len(features_meta['cluster'])} behavioral features** (`cluster_features.csv`) for Phase 3 clustering."
        )

    c1, c2 = st.columns(2)
    with c1, st.expander("Phase 2 scaler comparison (5-fold training CV)"):
        table(PHASE2_SCALER_CV, {k: "{:.3f}" for k in ["StandardScaler", "MinMaxScaler", "RobustScaler"]})
        st.caption("Recorded Phase 2 training-CV macro F1 using a Logistic Regression diagnostic benchmark.")
    with c2, st.expander("Phase 2 feature selection comparison (5-fold training CV)"):
        table(PHASE2_SELECTOR_CV, {k: "{:.3f}" for k in PHASE2_SELECTOR_CV.columns if k != "Method"})
        st.caption("Recorded Phase 2 training-CV results. PCA had slightly higher Late High-risk recall (0.855 vs 0.827) "
                   "but was not chosen due to reduced interpretability.")

    # --- Section 6: Scenario Availability & Data Leakage Prevention ---
    st.markdown("### 6. Early, Mid & Late Feature Availability and Leakage Prevention")
    avail_rows = []
    for stage, desc in SCENARIOS.items():
        fields = scenario_fields(stage)
        clf_info = pipeline_feature_info(stage, "clf")
        reg_info = pipeline_feature_info(stage, "reg")
        grades = ", ".join(g for g in ("G1", "G2") if g in fields) or "None"
        eng = [f for f in ("parent_edu", "alcohol_use", "support_count", "log_absences", "grade_trend") if f in fields]
        avail_rows.append({
            "Scenario": stage.title(), "Checkpoint": desc, "Base attributes": len(raw_fields(stage)) - (0 if grades == "None" else len(grades.split(", "))),
            "Prior grades": grades, "Engineered features": ", ".join(eng),
            "Pipeline inputs": clf_info["inputs"], "Encoded": clf_info["encoded"],
            "Selected (Clf)": len(clf_info["selected"]), "Selected (Reg)": len(reg_info["selected"]),
        })
    table(pd.DataFrame(avail_rows))

    inspect_stage = st.selectbox("Inspect selected features for stage", list(SCENARIOS),
                                 format_func=str.title, key="prep_inspect_stage")
    clf_sel = pipeline_feature_info(inspect_stage, "clf")["selected"]
    reg_sel = pipeline_feature_info(inspect_stage, "reg")["selected"]
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown(f"**Classification selected ({len(clf_sel)} of {pipeline_feature_info(inspect_stage, 'clf')['encoded']} encoded)**")
        st.caption(", ".join(f"`{f}`" for f in clf_sel))
    with col_r:
        st.markdown(f"**Regression selected ({len(reg_sel)} of {pipeline_feature_info(inspect_stage, 'reg')['encoded']} encoded)**")
        st.caption(", ".join(f"`{f}`" for f in reg_sel))

    st.info(
        "**Data Leakage Prevention:** (1) `G3` and `risk_level` are strictly excluded from all inputs; "
        "(2) the single 80/20 stratified split (`split.json`) was fixed before any fitting, holding out 79 records for final evaluation; "
        "(3) encoding, scaling, and feature selection run inside `sklearn` `Pipeline` objects fitted only on training folds; "
        "(4) all 5 engineered features are row-wise; and (5) Early excludes `G1`, `G2`, and `grade_trend`, while Mid excludes `G2` and `grade_trend`."
    )


CLF_ALGO_INFO = {
    "dummy_majority": ("Baseline", "Always predicts the most frequent training class (Medium) to establish a lower performance floor."),
    "logistic_regression": ("Linear baseline", "Multinomial regularized linear classifier; interpretable and well-suited to small tabular cohorts."),
    "decision_tree": ("Single tree", "Non-linear axis-aligned rule tree; easy to inspect but prone to higher variance across folds."),
    "random_forest": ("Bagged ensemble", "Averages 300 decision trees to reduce variance and capture feature interactions."),
    "gradient_boosting": ("Boosted ensemble", "Builds shallow trees sequentially to correct prior classification errors."),
    "svm_rbf": ("Kernel method", "Support Vector Classifier with RBF kernel to learn smooth non-linear decision boundaries."),
    "knn": ("Instance-based", "Classifies each student using the 11 nearest neighbors in standardized feature space."),
}
REG_ALGO_INFO = {
    "dummy_mean": ("Baseline", "Always predicts the training mean final grade to establish a zero-skill error floor."),
    "linear_regression": ("Linear baseline", "Ordinary least squares linear model estimating G3 directly from selected features."),
    "ridge": ("Regularized linear", "L2-penalized linear regression to stabilize coefficients when predictors are correlated."),
    "random_forest": ("Bagged ensemble", "Averages 300 regression trees to capture non-linear patterns with reduced variance."),
    "gradient_boosting": ("Boosted ensemble", "Fits shallow regression trees sequentially to minimize squared prediction error."),
}
PHASE5_GRIDS = {
    "classification": {
        "logistic_regression": "C ∈ {0.1, 0.5, 2, 10}, class_weight ∈ {None, 'balanced'}",
        "svm_rbf": "C ∈ {0.5, 2, 10}, gamma ∈ {'scale', 0.05}, class_weight ∈ {None, 'balanced'}",
        "random_forest": "n_estimators ∈ {100}, max_depth ∈ {5, None}, min_samples_leaf ∈ {1, 3}, class_weight ∈ {None, 'balanced'}",
        "gradient_boosting": "n_estimators ∈ {100}, learning_rate ∈ {0.03, 0.1}, max_depth ∈ {1, 2}",
    },
    "regression": {
        "ridge": "alpha ∈ {0.1, 0.5, 2, 10, 30}",
        "random_forest": "n_estimators ∈ {100}, max_depth ∈ {5, None}, min_samples_leaf ∈ {1, 3}",
        "gradient_boosting": "n_estimators ∈ {100, 150}, learning_rate ∈ {0.03, 0.1}, max_depth ∈ {1, 2}",
    },
}


def model_development_page():
    heading("Model Development",
            "Candidate algorithms, Phase 4 cross-validation comparisons, development experiments, and Phase 5 selection.")
    split = read_json("split.json")
    shortlist_data = read_json("shortlist.json")
    shortlist = shortlist_data["shortlist"]
    manifest = read_json("manifest.json", True)
    p4_clf = read_csv("phase4_clf_results.csv")
    p4_reg = read_csv("phase4_reg_results.csv")
    p5_clf_cv = read_csv("classification_cv.csv", results=True)
    p5_reg_cv = read_csv("regression_cv.csv", results=True)
    p5_clf_test = read_csv("classification_test.csv", results=True)
    p5_reg_test = read_csv("regression_test.csv", results=True)

    with st.container(key="dev_stats"):
        a, b, c, d = st.columns(4)
        a.metric("Classifiers", int(p4_clf["model"].nunique()))
        b.metric("Regressors", int(p4_reg["model"].nunique()))
        c.metric("Training CV", "5-fold")
        d.metric("Final models", sum(len(v) for v in manifest["models"].values()))

    st.caption(
        f"All candidate algorithms and hyperparameter grids were compared strictly via the same 5 stratified training folds "
        f"({len(split['train'])} records), with preprocessing and `SelectFromModel` refitted inside each fold. "
        f"Primary selection metrics: **Macro F1** (with High-risk recall tracked alongside) for classification, and **RMSE** for regression. "
        f"The {len(split['test'])} held-out test records were untouched during model selection."
    )

    scenario = st.selectbox("Inspect candidate models for prediction scenario", list(SCENARIOS),
                            format_func=str.title, key="dev_scenario")
    st.caption(f"**{scenario.title()} scenario:** {SCENARIOS[scenario]} ({len(scenario_fields(scenario))} pipeline inputs).")

    top_legend = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    short_names = {
        "dummy_majority": "Dummy (majority)",
        "dummy_mean": "Dummy (mean)",
        "knn": "KNN (k=11)",
        "logistic_regression": "Logistic reg.",
        "linear_regression": "Linear reg.",
        "ridge": "Ridge reg.",
        "gradient_boosting": "Gradient boosting",
        "random_forest": "Random forest",
        "decision_tree": "Decision tree",
        "svm_rbf": "RBF SVM",
    }

    # --- Section 1: Classification vs Regression Candidate Comparison (Phase 4 Training CV) ---
    st.markdown("### 1. Phase 4 Algorithm Comparison (5-Fold Training Cross-Validation)")
    tab_clf, tab_reg = st.tabs(["Classification (Risk Level · 7 algorithms)", "Regression (Final Grade G3 · 5 algorithms)"])

    with tab_clf:
        sub_clf = p4_clf.query("scenario == @scenario").copy()
        shortlisted_clf = set(shortlist["clf"][scenario])
        selected_clf = manifest["models"][scenario]["clf"]
        sub_clf["Algorithm"] = sub_clf["model"].map(pretty_model)
        sub_clf["Label"] = sub_clf["model"].map(short_names)
        sub_clf["Role"] = sub_clf["model"].map(
            lambda m: "Selected" if m == selected_clf else (
                "Shortlisted" if m in shortlisted_clf else ("Baseline" if m == "dummy_majority" else "Other")
            )
        )
        role_colors = {"Selected": "#64dfb5", "Shortlisted": VIOLET, "Other": SKY, "Baseline": "#8e94b0"}
        c1, c2 = st.columns(2)
        with c1:
            st.subheader(f"Training CV Macro F1 · {scenario.title()}")
            fig = px.bar(sub_clf.sort_values("macro_f1"), x="macro_f1", y="Label", color="Role", orientation="h",
                         error_x="macro_f1_std", text_auto=".3f", color_discrete_map=role_colors,
                         hover_data={"Algorithm": True, "Label": False},
                         labels={"macro_f1": "5-fold CV Macro F1 (± SD)", "Label": ""})
            fig.update_xaxes(range=[0, 1.12]).update_yaxes(title_text="", automargin=True)
            fig.update_layout(legend=top_legend)
            chart(fig, 355, top_margin=44)
        with c2:
            st.subheader(f"Training CV High-Risk Recall · {scenario.title()}")
            fig = px.bar(sub_clf.sort_values("high_recall"), x="high_recall", y="Label", color="Role", orientation="h",
                         text_auto=".3f", color_discrete_map=role_colors,
                         hover_data={"Algorithm": True, "Label": False},
                         labels={"high_recall": "5-fold CV High-risk recall", "Label": ""})
            fig.update_xaxes(range=[0, 1.12]).update_yaxes(title_text="", automargin=True)
            fig.update_layout(legend=top_legend)
            chart(fig, 355, top_margin=44)

        clf_disp = sub_clf.sort_values("macro_f1", ascending=False)[
            ["Algorithm", "Role", "macro_f1", "macro_f1_std", "high_recall", "balanced_acc", "accuracy"]
        ].rename(columns={
            "macro_f1": "CV F1", "macro_f1_std": "F1 SD",
            "high_recall": "High Recall", "balanced_acc": "Bal. Acc.", "accuracy": "Accuracy",
        })
        table(clf_disp, {k: "{:.3f}" for k in ["CV F1", "F1 SD", "High Recall", "Bal. Acc.", "Accuracy"]})
        st.caption("All scores above are 5-fold training cross-validation averages (default or lightly configured estimators). "
                   "The majority-class dummy always predicts Medium (Macro F1 = 0.196, High-risk recall = 0.000).")

        with st.expander("Classification algorithm reference (7 models evaluated)"):
            table(pd.DataFrame([
                {"Algorithm": pretty_model(k), "Family": fam, "Description": desc}
                for k, (fam, desc) in CLF_ALGO_INFO.items()
            ]))

    with tab_reg:
        sub_reg = p4_reg.query("scenario == @scenario").copy()
        shortlisted_reg = set(shortlist["reg"][scenario])
        selected_reg = manifest["models"][scenario]["reg"]
        sub_reg["Algorithm"] = sub_reg["model"].map(pretty_model)
        sub_reg["Label"] = sub_reg["model"].map(short_names)
        sub_reg["Role"] = sub_reg["model"].map(
            lambda m: "Selected" if m == selected_reg else (
                "Shortlisted" if m in shortlisted_reg else ("Baseline" if m == "dummy_mean" else "Other")
            )
        )
        role_colors = {"Selected": "#64dfb5", "Shortlisted": VIOLET, "Other": SKY, "Baseline": "#8e94b0"}
        max_rmse = float((sub_reg["RMSE"] + sub_reg["RMSE_std"]).max()) * 1.15
        c1, c2 = st.columns(2)
        with c1:
            st.subheader(f"Training CV RMSE (lower is better) · {scenario.title()}")
            fig = px.bar(sub_reg.sort_values("RMSE", ascending=False), x="RMSE", y="Label", color="Role", orientation="h",
                         error_x="RMSE_std", text_auto=".3f", color_discrete_map=role_colors,
                         hover_data={"Algorithm": True, "Label": False},
                         labels={"RMSE": "5-fold CV RMSE (± SD)", "Label": ""})
            fig.update_xaxes(range=[0, max_rmse]).update_yaxes(title_text="", automargin=True)
            fig.update_layout(legend=top_legend)
            chart(fig, 330, top_margin=44)
        with c2:
            st.subheader(f"Training CV R² (higher is better) · {scenario.title()}")
            fig = px.bar(sub_reg.sort_values("R2"), x="R2", y="Label", color="Role", orientation="h",
                         text_auto=".3f", color_discrete_map=role_colors,
                         hover_data={"Algorithm": True, "Label": False},
                         labels={"R2": "5-fold CV R²", "Label": ""})
            fig.update_xaxes(range=[-0.18, 1.12]).update_yaxes(title_text="", automargin=True)
            fig.update_layout(legend=top_legend)
            chart(fig, 330, top_margin=44)

        reg_disp = sub_reg.sort_values("RMSE")[["Algorithm", "Role", "RMSE", "RMSE_std", "MAE", "R2"]].rename(columns={
            "RMSE": "CV RMSE", "RMSE_std": "RMSE SD", "MAE": "CV MAE", "R2": "CV R²",
        })
        table(reg_disp, {k: "{:.3f}" for k in ["CV RMSE", "RMSE SD", "CV MAE", "CV R²"]})
        st.caption("All scores above are 5-fold training cross-validation averages. The mean dummy regressor has CV RMSE 4.618 "
                   "and R² −0.003; Early models remain weak (best Phase 4 CV R² = 0.164) without period grades.")

        with st.expander("Regression algorithm reference (5 models evaluated)"):
            table(pd.DataFrame([
                {"Algorithm": pretty_model(k), "Family": fam, "Description": desc}
                for k, (fam, desc) in REG_ALGO_INFO.items()
            ]))

    # --- Section 2: Phase 4 Development Experiments ---
    st.markdown("### 2. Phase 4 Development Experiments (Training CV)")
    exp_w, exp_z, exp_c = st.tabs([
        "Class Weighting (Imbalance)", "Zero-Grade (G3 = 0) Retention", "Cluster Label Ablation",
    ])
    with exp_w:
        weights = read_csv("phase4_weight_results.csv").query("scenario == @scenario").copy()
        weights["Algorithm"] = weights["model"].map(short_names)
        weights["Weighting"] = weights["weights"].map({"none": "Default", "balanced": "Balanced"})
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(weights, x="Algorithm", y="high_recall", color="Weighting", barmode="group", text_auto=".3f",
                         color_discrete_map={"Default": "#8e94b0", "Balanced": VIOLET},
                         labels={"high_recall": "CV High-risk recall", "Algorithm": ""})
            fig.update_yaxes(range=[0, 1.08]).update_xaxes(showgrid=False)
            fig.update_layout(legend=top_legend)
            chart(fig, 315, top_margin=42)
        with c2:
            fig = px.bar(weights, x="Algorithm", y="macro_f1", color="Weighting", barmode="group", text_auto=".3f",
                         color_discrete_map={"Default": "#8e94b0", "Balanced": SKY},
                         labels={"macro_f1": "CV Macro F1", "Algorithm": ""})
            fig.update_yaxes(range=[0, 1.08]).update_xaxes(showgrid=False)
            fig.update_layout(legend=top_legend)
            chart(fig, 315, top_margin=42)
        st.caption("Across all 12 scenario–model checks in Phase 4, balanced class weights raised High-risk recall in 9 cases "
                   "(while changing Macro F1 by −0.017 to +0.023). Class weight was therefore included in Phase 5 grid search "
                   "instead of oversampling, avoiding synthetic student records.")
    with exp_z:
        zero_df = read_csv("phase4_g3_zero.csv").query("scenario == @scenario").copy()
        zero_df["Algorithm"] = zero_df["model"].map(pretty_model)
        setting_labels = {"all": "Keep all", "train_removed": "Drop G3=0 (train)", "both_removed": "Drop G3=0 (train & val)"}
        zero_df["Setting"] = zero_df["setting"].map(setting_labels)
        st.markdown("**Classification (CV Macro F1 & High-risk recall)**")
        z_clf = zero_df.query("task == 'clf'")[["Algorithm", "Setting", "macro_f1", "high_recall", "balanced_acc"]].rename(
            columns={"macro_f1": "CV Macro F1", "high_recall": "CV High Recall", "balanced_acc": "CV Bal. Acc."}
        )
        table(z_clf, {"CV Macro F1": "{:.3f}", "CV High Recall": "{:.3f}", "CV Bal. Acc.": "{:.3f}"})
        st.markdown("**Regression (CV RMSE, MAE & R²)**")
        z_reg = zero_df.query("task == 'reg'")[["Algorithm", "Setting", "RMSE", "MAE", "R2"]].rename(
            columns={"RMSE": "CV RMSE", "MAE": "CV MAE", "R2": "CV R²"}
        )
        table(z_reg, {"CV RMSE": "{:.3f}", "CV MAE": "{:.3f}", "CV R²": "{:.3f}"})
        st.caption(f"Decision (`keep_g3_zero = {shortlist_data['keep_g3_zero']}`): Removing the 31 training G3 = 0 records "
                   "while validating on all students hurt every model across all scenarios. Lower RMSE under `both_removed` "
                   "reflects evaluating on an easier subset rather than a better model.")
    with exp_c:
        cl_df = read_csv("phase4_cluster_test.csv").query("scenario == @scenario").copy()
        cl_df["Algorithm"] = cl_df["model"].map(pretty_model)
        cl_df["Setting"] = cl_df["setting"].map({"without_cluster": "Without cluster", "with_cluster": "With cluster label"})
        st.markdown("**Classification (CV Macro F1 & High-risk recall)**")
        table(cl_df.query("task == 'clf'")[["Algorithm", "Setting", "macro_f1", "high_recall", "balanced_acc"]].rename(
            columns={"macro_f1": "CV Macro F1", "high_recall": "CV High Recall", "balanced_acc": "CV Bal. Acc."}
        ), {"CV Macro F1": "{:.3f}", "CV High Recall": "{:.3f}", "CV Bal. Acc.": "{:.3f}"})
        st.markdown("**Regression (CV RMSE, MAE & R²)**")
        table(cl_df.query("task == 'reg'")[["Algorithm", "Setting", "RMSE", "MAE", "R2"]].rename(
            columns={"RMSE": "CV RMSE", "MAE": "CV MAE", "R2": "CV R²"}
        ), {"CV RMSE": "{:.3f}", "CV MAE": "{:.3f}", "CV R²": "{:.3f}"})
        st.caption(f"Decision (`use_cluster_label = {shortlist_data['use_cluster_label']}`): Appending a fold-fitted K-Means "
                   "cluster label produced small, inconsistent shifts because supervised models already see the underlying behavioral features.")

    # --- Section 3: Shortlisting & Phase 5 Hyperparameter Tuning ---
    st.markdown(f"### 3. Shortlist & Phase 5 Hyperparameter Tuning · {scenario.title()} (Training CV)")
    s_clf = p5_clf_cv.query("scenario == @scenario").copy()
    s_clf["Algorithm"] = s_clf["model"].map(pretty_model)
    s_clf["Label"] = s_clf["model"].map(short_names)
    s_reg = p5_reg_cv.query("scenario == @scenario").copy()
    s_reg["Algorithm"] = s_reg["model"].map(pretty_model)
    s_reg["Label"] = s_reg["model"].map(short_names)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Classification tuning (CV Macro F1)")
        melt_c = s_clf.melt(id_vars="Label", value_vars=["baseline_macro_f1", "tuned_macro_f1"],
                            var_name="Version", value_name="CV Macro F1")
        melt_c["Version"] = melt_c["Version"].map({"baseline_macro_f1": "Before CV", "tuned_macro_f1": "Tuned CV"})
        fig = px.bar(melt_c, x="Label", y="CV Macro F1", color="Version", barmode="group", text_auto=".3f",
                     color_discrete_map={"Before CV": "#8e94b0", "Tuned CV": VIOLET},
                     labels={"Label": ""})
        fig.update_yaxes(range=[0, 1.08]).update_xaxes(showgrid=False)
        fig.update_layout(legend=top_legend)
        chart(fig, 305, top_margin=42)
    with c2:
        st.subheader("Regression tuning (CV RMSE)")
        melt_r = s_reg.melt(id_vars="Label", value_vars=["baseline_RMSE", "tuned_RMSE"],
                            var_name="Version", value_name="CV RMSE")
        melt_r["Version"] = melt_r["Version"].map({"baseline_RMSE": "Before CV", "tuned_RMSE": "Tuned CV"})
        fig = px.bar(melt_r, x="Label", y="CV RMSE", color="Version", barmode="group", text_auto=".3f",
                     color_discrete_map={"Before CV": "#8e94b0", "Tuned CV": SKY},
                     labels={"Label": ""})
        fig.update_yaxes(range=[0, float(melt_r["CV RMSE"].max()) * 1.18]).update_xaxes(showgrid=False)
        fig.update_layout(legend=top_legend)
        chart(fig, 305, top_margin=42)

    st.markdown(f"**Shortlisted classification candidates · {scenario.title()}**")
    s_clf["Shortlist rationale"] = s_clf["model"].map(shortlist["clf"][scenario])
    s_clf["Grid-search choice"] = s_clf["best_params"].map(grid_parameters)
    table(s_clf[["Algorithm", "candidates", "baseline_macro_f1", "tuned_macro_f1", "F1_gain",
                 "tuned_high_recall", "Grid-search choice", "Shortlist rationale"]].rename(columns={
        "candidates": "Configs", "baseline_macro_f1": "Base CV F1", "tuned_macro_f1": "Tuned CV F1",
        "F1_gain": "CV Gain", "tuned_high_recall": "Tuned Recall",
    }), {"Base CV F1": "{:.3f}", "Tuned CV F1": "{:.3f}", "CV Gain": "{:+.3f}", "Tuned Recall": "{:.3f}"})

    st.markdown(f"**Shortlisted regression candidates · {scenario.title()}**")
    s_reg["Shortlist rationale"] = s_reg["model"].map(shortlist["reg"][scenario])
    s_reg["Grid-search choice"] = s_reg["best_params"].map(grid_parameters)
    table(s_reg[["Algorithm", "candidates", "baseline_RMSE", "tuned_RMSE", "RMSE_reduction",
                 "tuned_R2", "Grid-search choice", "Shortlist rationale"]].rename(columns={
        "candidates": "Configs", "baseline_RMSE": "Base CV RMSE", "tuned_RMSE": "Tuned CV RMSE",
        "RMSE_reduction": "RMSE Drop", "tuned_R2": "Tuned R²",
    }), {"Base CV RMSE": "{:.3f}", "Tuned CV RMSE": "{:.3f}", "RMSE Drop": "{:+.3f}", "Tuned R²": "{:.3f}"})

    with st.expander("Phase 5 hyperparameter search spaces"):
        grid_rows = [
            {"Task": task.title(), "Algorithm": pretty_model(algo), "Grid searched (plus starting config)": grid}
            for task, grids in PHASE5_GRIDS.items() for algo, grid in grids.items()
        ]
        table(pd.DataFrame(grid_rows))

    # --- Section 4: Final Model Selection Summary (CV vs Held-out Separation) ---
    st.markdown("### 4. Final Model Selection Summary (Training CV vs. Held-Out Test)")
    selection_reasons = {
        ("early", "clf"): "Best CV Macro F1 (0.527); kept starting config (no tuning gain).",
        ("early", "reg"): "Tuned CV RMSE 4.057 beat Ridge (4.183) via shallower trees.",
        ("mid", "clf"): "Best CV Macro F1 (0.768) & High recall (0.780); test F1 0.763→0.753.",
        ("mid", "reg"): "Lowest CV RMSE (2.352) & highest R² (0.737) after tuning.",
        ("late", "clf"): "Tuned CV Macro F1 (0.896) & High recall (0.932) beat RF (0.893).",
        ("late", "reg"): "Lowest CV RMSE (1.602) & MAE (0.949), beating RF (1.638).",
    }
    summary_rows = []
    for stage in SCENARIOS:
        for kind, key, metric, label in [
            ("classification", "clf", "macro_f1", "Macro F1"),
            ("regression", "reg", "RMSE", "RMSE"),
        ]:
            model_name = manifest["models"][stage][key]
            cv_df = p5_clf_cv if kind == "classification" else p5_reg_cv
            te_df = p5_clf_test if kind == "classification" else p5_reg_test
            cv_row = cv_df.loc[cv_df.scenario.eq(stage) & cv_df.model.eq(model_name)].iloc[0]
            te_base = te_df.loc[te_df.scenario.eq(stage) & te_df.version.eq("baseline")].iloc[0]
            te_tuned = te_df.loc[te_df.scenario.eq(stage) & te_df.version.eq("tuned")].iloc[0]
            summary_rows.append({
                "Stage": stage.title(), "Task": kind.title(), "Selected model": pretty_model(model_name),
                "CV (tuned)": f"{cv_row[f'tuned_{metric}']:.3f} ± {cv_row['tuned_cv_std']:.3f} ({label})",
                "Test (base → tuned)": f"{te_base[metric]:.3f} → {te_tuned[metric]:.3f}",
                "Selected hyperparameters": grid_parameters(cv_row["best_params"]),
                "Selection basis (training CV)": selection_reasons[(stage, key)],
            })
    table(pd.DataFrame(summary_rows))
    st.caption(
        "**Important distinction:** Model selection relied exclusively on 5-fold training CV. Tuning did **not** improve every model: "
        "Early classification kept its starting configuration (`0.487 → 0.487` held-out), and Mid classification's tuned CV winner "
        "had a slightly lower held-out Macro F1 (`0.763 → 0.753`) despite higher CV Macro F1 and higher held-out balanced accuracy (`0.758 → 0.761`). "
        "See the **Model Evaluation** page for full held-out diagnostics, confusion matrices, and permutation feature importance."
    )


def field_widget(field, default, key, slider=False):
    label, choices = FIELDS[field]
    opts = {"key": key, "help": HELP.get(field)}
    if field == "studytime":
        bands = list(STUDY_BANDS)
        return st.selectbox(label, bands, index=bands.index(int(default)),
                            format_func=STUDY_BANDS.get, **opts)
    if isinstance(choices[0], str):
        return st.selectbox(label, choices, index=choices.index(default), **opts)
    if slider:
        return st.slider(label, *choices, value=int(default), **opts)
    return st.number_input(label, *choices, value=int(default), step=1, **opts)


def display_student_value(field, value):
    if field == "studytime":
        return STUDY_BANDS[value]
    if field == "traveltime":
        return ("Under 15 min", "15–30 min", "30–60 min", "Over 60 min")[value - 1]
    if field in ("G1", "G2"):
        return f"{value}/20"
    if field in ("Medu", "Fedu"):
        return ("None", "Primary school", "Grades 5–9", "Secondary school", "Higher education")[value]
    if field in ("famrel", "freetime", "goout", "Dalc", "Walc", "health"):
        return f"{value}/5"
    labels = {
        "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"},
        "sex": {"F": "Female", "M": "Male"},
        "address": {"U": "Urban", "R": "Rural"},
        "famsize": {"LE3": "Up to 3", "GT3": "More than 3"},
        "Pstatus": {"T": "Together", "A": "Apart"},
    }
    if field in labels:
        return labels[field][value]
    return value.replace("_", " ").capitalize() if isinstance(value, str) else str(value)


def student_summary(profile):
    academic = ("studytime", "absences", "failures", "G1", "G2")
    summary = " · ".join(f"{feature_label(key)} {display_student_value(key, profile[key])}"
                         for key in academic if key in profile)
    st.caption(summary)
    with st.expander("View selected student's inputs"):
        table(pd.DataFrame([
            {"Attribute": feature_label(key), "Recorded value": display_student_value(key, value)}
            for key, value in profile.items()
        ]))


def profile_editor(prefix):
    with st.container(border=True):
        a, b, c = st.columns([1, 1.2, 1.2])
        with a:
            scenario = st.selectbox("Prediction scenario", list(SCENARIOS), format_func=str.title, key=f"{prefix}_scenario")
        with b:
            source = st.radio("Profile source", ["Existing student", "Manual entry"], horizontal=True, key=f"{prefix}_source")
        if source == "Existing student":
            with c:
                row = st.selectbox("Select a student", students().index.tolist(),
                                   format_func=lambda x: f"Student {x}", key=f"{prefix}_row",
                                   help="Student numbers are anonymous identifiers in the mathematics dataset.")
    if source == "Existing student":
        profile = profile_for(row, scenario)
        student_summary(profile)
        return scenario, profile, f"{scenario}_{row}"
    defaults = profile_for(0, scenario)
    values = {}
    st.caption("The form starts with dataset row 0. Review and edit every field that differs for your example.")
    with st.expander("Enter profile details", expanded=True):
        columns = st.columns(3)
        for i, field in enumerate(raw_fields(scenario)):
            with columns[i % 3]:
                values[field] = field_widget(field, defaults[field], f"{prefix}_manual_{field}")
    return scenario, values, f"{scenario}_manual"


def prediction_notice():
    st.info("Risk estimates can support a teacher’s review. They are not definitive judgments about students. "
            "Early estimates are weaker, and historical absence totals may extend beyond the prediction checkpoint.")


def risk_display(risk):
    color = {"High": "red", "Medium": "orange", "Low": "green"}[risk]
    return f":{color}-badge[{risk} risk]"


def predict_page():
    heading("Student Prediction", "Estimate a final mathematics grade and academic risk at the selected checkpoint.")
    scenario, profile, _ = profile_editor("pred")
    model_context(scenario)
    if st.button("Run prediction", type="primary"):
        result = predict(profile, scenario)
        a, b = st.columns(2)
        a.metric("Predicted final grade", f"{result['grade']:.2f} / 20")
        b.metric("Predicted academic risk", result["risk"])
        st.markdown(risk_display(result["risk"]))
        if result["probabilities"]:
            st.subheader("Class probabilities")
            p = pd.DataFrame({"Risk": list(RISKS), "Probability": [result["probabilities"][k] for k in RISKS]})
            chart(px.bar(p, x="Risk", y="Probability", color="Risk", color_discrete_map=RISK_COLORS,
                         text_auto=".0%").update_yaxes(range=[0, 1], tickformat=".0%").update_layout(showlegend=False))
            st.caption("Probabilities are model outputs. Calibration was outside the project evaluation.")
        st.caption("The regressor estimates G3. A separate classifier determines risk, so the two outputs can disagree near thresholds.")
        if result["raw_grade"] != result["grade"]:
            st.caption(f"Raw regression output {result['raw_grade']:.2f} was clipped to the 0–20 display scale.")
    prediction_notice()


def cluster_panel():
    cluster_metadata = read_json("cluster_info.json")
    groups = cluster_metadata["groups"]
    counts, shares = cluster_risk()
    silhouette = cluster_silhouette()
    feature_count = len(read_json("features.json")["cluster"])
    st.write(f"K-means groups the {counts.to_numpy().sum()} students into {cluster_metadata['k']} clusters "
             f"using {feature_count} behavioral features. Grades and risk are excluded from the clustering inputs.")
    a, b = st.columns(2)
    for box, (i, values) in zip((a, b), groups.items()):
        with box:
            st.metric(f"Cluster {i} · {values['name']}", f"{shares.loc[int(i), 'High']:.1%} High risk")
            st.caption(f"{values['size']} students · mean G3 {values['mean_G3']:.2f}/20")
    a, b = st.columns(2)
    with a:
        st.subheader("Risk mix within each cluster")
        plot = shares.rename_axis("Cluster").reset_index().melt("Cluster", var_name="Risk", value_name="Share")
        plot["Cluster"] = "Cluster " + plot.Cluster.astype(str)
        chart(px.bar(plot, x="Cluster", y="Share", color="Risk", text_auto=".0%",
                     color_discrete_map=RISK_COLORS).update_yaxes(tickformat=".0%", range=[0, 1]))
        st.caption("Risk categories were joined after clustering. Each bar uses its own cluster as the denominator.")
    with b:
        st.subheader("Cluster profile comparison")
        profiles = read_csv("cluster_profiles.csv").round(2).rename(
            columns={"feature": "Measure", "group_0": "Cluster 0", "group_1": "Cluster 1", "all_students": "All"})
        profiles["Measure"] = profiles["Measure"].map(feature_label)
        table(profiles, {k: "{:.2f}" for k in ["Cluster 0", "Cluster 1", "All"]})
        st.caption("Ordinal measures use their original codes. Binary means are shares of Yes.")
    st.caption(f"The silhouette score is {silhouette:.3f}, showing substantial overlap between the clusters. "
               "The Phase 3 notebook compares clustering approaches and checks stability.")


def rules_panel():
    st.subheader("Observed patterns associated with High risk")
    view = st.radio("Rules to display", ["All predictors", "Behavior only"], horizontal=True)
    value = "all" if view == "All predictors" else "behavior_only"
    rules = read_csv("association_rules.csv").query("view == @value").drop(columns="view").copy()
    rules["rule"] = rules.rule.str.replace("_", " ") + " → High risk"
    rules = rules.rename(columns={"rule": "Rule", "students": "Matching records", "support": "Support",
                                  "confidence": "Confidence", "lift": "Lift"})
    chart(px.bar(rules.sort_values("Lift"), x="Lift", y="Rule", orientation="h",
                 color_discrete_sequence=[VIOLET]).add_vline(x=1, line_dash="dot", line_color=MUTED), 370)
    table(rules, {"Support": "{:.2%}", "Confidence": "{:.1%}", "Lift": "{:.2f}"})
    st.caption("Support is the share of all records meeting the rule and High risk. Confidence is the share of matching records that are High risk. "
               "Lift divides confidence by the overall High-risk rate. These are exploratory findings.")
    with st.expander("How rule items were defined"):
        st.write("Past failures ≥ 1 · frequent outings ≥ 4/5 · study time code 1 · high absences ≥ 10 · "
                 "high free time ≥ 4/5 · high alcohol use ≥ 2.5. Other items use the recorded yes/no fields.")


def grid_parameters(value):
    parameters = json.loads(value)
    return ", ".join(f"{key.removeprefix('model__')} = {val}" for key, val in parameters.items()) or "Starting configuration"


def evaluation_summary(scenario):
    model_choices = read_json("manifest.json", True)["models"]
    table(pd.DataFrame([
        {"Stage": stage.title(), "Risk classifier": pretty_model(models["clf"]),
         "Grade regressor": pretty_model(models["reg"]), "Input fields": len(scenario_fields(stage))}
        for stage, models in model_choices.items()
    ]))
    with st.expander(f"Selected hyperparameters and validation scores · {scenario.title()}"):
        rows = []
        fitted_parameters = {}
        for kind, key, metric in [("classification", "clf", "macro_f1"), ("regression", "reg", "RMSE")]:
            model = model_choices[scenario][key]
            cv = read_csv(f"{kind}_cv.csv", results=True)
            cv_row = cv.loc[cv.scenario.eq(scenario) & cv.model.eq(model)].iloc[0]
            test_row = tuned_test_row(kind, scenario)
            rows.append({"Task": kind.title(), "Selected model": pretty_model(model),
                         "Metric": TEST_METRICS[kind][metric], "Training CV mean": f"{cv_row[f'tuned_{metric}']:.3f}",
                         "Held-out test": f"{test_row[metric]:.3f}", "Grid-search choice": grid_parameters(cv_row.best_params)})
            fitted_parameters[kind.title()] = load_model(scenario, key).steps[-1][1].get_params(deep=False)
        table(pd.DataFrame(rows))
        st.caption("Grid-search choices show overrides from Phase 5. “Starting configuration” means the search selected the original settings.")
        st.markdown("**Fitted estimator parameters**")
        st.json(fitted_parameters, expanded=False)


def held_out_results(scenario):
    c, r = st.columns(2)
    st.caption("The Phase 5 baseline is the strongest starting configuration from training cross-validation. "
               "The tuned result uses the configuration selected after grid search. The selected algorithm can differ.")
    for box, kind, metric in [(c, "classification", "macro_f1"), (r, "regression", "RMSE")]:
        with box:
            metric_label = TEST_METRICS[kind][metric]
            st.subheader(f"{kind.title()} · {metric_label}")
            frame = read_csv(f"{kind}_test.csv", results=True).copy()
            frame["Stage"] = frame.scenario.str.title()
            frame["Algorithm"] = frame.model.map(pretty_model)
            frame["Version"] = frame.version.map({"baseline": "Baseline", "tuned": "Tuned"})
            fig = px.bar(frame, x="Stage", y=metric, color="Version", barmode="group",
                         color_discrete_map={"Baseline": "#8e94b0", "Tuned": VIOLET},
                         category_orders={"Stage": SCENARIO_TITLES}, hover_data=["Algorithm"],
                         labels={metric: metric_label})
            chart(fig)
            stage = frame.loc[frame.scenario.eq(scenario)].set_index("version")
            st.caption(f"For {scenario.title()}, {metric_label} was {stage.loc['baseline', metric]:.3f} with the "
                       f"baseline and {stage.loc['tuned', metric]:.3f} after model selection. "
                       f"{'Higher' if kind == 'classification' else 'Lower'} values indicate better performance.")
            with st.expander(f"{kind.title()} test metric values"):
                columns = ["Stage", "Version", "Algorithm", *TEST_METRICS[kind]]
                table(frame[columns].rename(columns=TEST_METRICS[kind]).round(3))


def training_cv_results(scenario):
    st.caption(f"Tables show {scenario.title()}. Change the stage above to compare the other input scenarios.")
    with st.expander("All algorithms evaluated · Phase 4", expanded=True):
        st.caption("Phase 4 tested the full set of candidate algorithms and included a dummy benchmark for each task.")
        for kind, code in [("classification", "clf"), ("regression", "reg")]:
            st.subheader(kind.title())
            frame = read_csv(f"phase4_{code}_results.csv").query("scenario == @scenario").drop(columns="scenario")
            frame["model"] = frame.model.map(pretty_model)
            table(frame.rename(columns={"model": "Algorithm", "macro_f1_std": "Macro F1 SD", "RMSE_std": "RMSE SD",
                                        **TEST_METRICS[kind]}).round(3))
    with st.expander("Shortlisted algorithms and tuning · Phase 5", expanded=True):
        st.caption("The grid search compared the starting configuration with candidate settings for each shortlisted algorithm.")
        for kind, metric in [("classification", "macro_f1"), ("regression", "RMSE")]:
            st.subheader(kind.title())
            frame = read_csv(f"{kind}_cv.csv", results=True).query("scenario == @scenario").copy()
            frame["model"] = frame.model.map(pretty_model)
            frame["best_params"] = frame.best_params.map(grid_parameters)
            labels = TEST_METRICS[kind]
            columns = {"model": "Algorithm", "candidates": "Candidates",
                       **{f"{prefix}_{key}": f"{prefix.title()} {name}"
                          for key, name in labels.items() for prefix in ("baseline", "tuned")},
                       "tuned_cv_std": f"Tuned {labels[metric]} SD", "best_params": "Grid-search choice"}
            table(frame[list(columns)].rename(columns=columns).round(3))


def diagnostic_results(scenario):
    predictions = read_csv("test_predictions.csv", results=True).query("scenario == @scenario")
    error = read_csv("error_analysis.csv", results=True).set_index("scenario").loc[scenario]
    st.subheader("Confusion matrices")
    st.caption(f"For {scenario.title()}, the selected classifier missed {int(error.missed_high)} of "
               f"{int(error.high_total)} High-risk cases. It predicted Low risk for {int(error.high_predicted_low)} "
               f"of those missed cases and incorrectly predicted High risk for {int(error.false_high)} other students.")
    a, b = st.columns(2)
    for box, version in [(a, "baseline"), (b, "tuned")]:
        with box:
            st.markdown(f"**{version.title()} classification**")
            matrix = pd.crosstab(predictions.actual_risk, predictions[f"risk_{version}"]).reindex(
                index=RISKS, columns=RISKS, fill_value=0)
            chart(px.imshow(matrix, text_auto=True, color_continuous_scale=HEATMAP, aspect="auto",
                            labels={"x": "Predicted risk", "y": "Observed risk", "color": "Students"}))
    with st.expander("Actual and predicted grades"):
        st.caption(f"Grade MAE was {error.MAE_zero:.2f} for the {int(error.zero_count)} zero grades "
                   f"and {error.MAE_nonzero:.2f} for nonzero grades.")
        chart(px.scatter(predictions, x="actual_grade", y="grade_tuned", opacity=.7, color_discrete_sequence=[SKY],
                         labels={"actual_grade": "Actual G3", "grade_tuned": "Predicted G3"})
              .add_shape(type="line", x0=0, x1=20, y0=0, y1=20, line=dict(dash="dot", color=MUTED)))
    st.subheader("Permutation feature importance")
    task = st.radio("Model task", ["Classification", "Regression"], horizontal=True, key="importance_task")
    code = "clf" if task == "Classification" else "reg"
    importance = read_csv("feature_importance.csv", results=True).query("scenario == @scenario and task == @code").copy()
    importance["Feature"] = importance.feature.map(feature_label)
    axis = "Decrease in macro F1" if code == "clf" else "Increase in RMSE (grade points)"
    top = importance.nlargest(8, "importance")
    chart(px.bar(top.sort_values("importance"), y="Feature", x="importance", orientation="h",
                 color_discrete_sequence=[SKY], hover_data={"feature": True}, labels={"importance": axis}))
    strongest = top.iloc[0]
    st.caption(f"{strongest['Feature']} (column {strongest.feature}) had the largest measured importance "
               f"at {strongest.importance:.3f}. Scores measure the average performance change after shuffling each "
               "feature on held-out data. Correlated features can share predictive signal.")
    with st.expander("All held-out feature importance scores"):
        table(importance.sort_values("importance", ascending=False)[["Feature", "feature", "importance"]]
              .rename(columns={"feature": "Source column", "importance": axis}).round(4))


def model_evaluation():
    heading("Model Evaluation", "Review algorithm comparisons, the selected models, and their errors.")
    split = read_json("split.json")
    st.write(f"Model selection used five-fold cross-validation on {len(split['train'])} training students. "
             f"The same {len(split['test'])} held-out students were used for the final evaluation in each stage.")
    st.caption("The notebooks fit preprocessing and feature selection inside the training folds. "
               "Phase 5 selected classifiers by macro F1 and regressors by RMSE.")
    scenario = st.selectbox("Inspect prediction stage", list(SCENARIOS), format_func=str.title,
                            key="evaluation_scenario")
    evaluation_summary(scenario)
    scopes = {"Held-out test": held_out_results, "Training cross-validation": training_cv_results,
              "Errors & feature importance": diagnostic_results}
    scope = st.radio("Evaluation scope", list(scopes), horizontal=True, key="evaluation_scope")
    scopes[scope](scenario)


def mining():
    heading("Data Mining", "Explore student behavior groups and their association with observed academic risk.")
    a, b = st.tabs(["Student clusters", "Association rules"])
    with a:
        cluster_panel()
    with b:
        rules_panel()


def reset_variation():
    for key in list(st.session_state):
        if key.startswith("variation_"):
            del st.session_state[key]


def what_if():
    heading("What-If Analysis", "Change one or several profile inputs and compare the same fitted models.")
    scenario, profile, identity = profile_editor("what")
    original = predict(profile, scenario)
    summary = st.container()
    with st.container(border=True):
        st.subheader("Modify the profile")
        st.caption("Controls start at the original inputs. Each edit refreshes the comparison.")
        adjustable = ["studytime", "absences", "failures", "schoolsup", "famsup", "paid", "goout", "Dalc", "Walc"]
        adjustable += [key for key in ["G1", "G2"] if key in profile]
        values = profile.copy()
        cols = st.columns(3)
        for i, field in enumerate(adjustable):
            with cols[i % 3]:
                key = f"variation_{identity}_{field}_{profile[field]}"
                values[field] = field_widget(field, profile[field], key, slider=True)
        st.button("Reset changes", on_click=reset_variation)
    modified = predict(values, scenario)
    delta = modified["grade"] - original["grade"]
    with summary:
        a, b, c = st.columns(3)
        a.metric("Original grade", f"{original['grade']:.2f} / 20")
        b.metric("Modified grade", f"{modified['grade']:.2f} / 20")
        c.metric("Grade difference", f"{delta:+.2f} points" if delta else "0.00 points")
        st.markdown(f"**Original** {risk_display(original['risk'])} &nbsp; → &nbsp; **Modified** {risk_display(modified['risk'])}")
        model_context(scenario)
    a, b = st.columns(2)
    with a:
        st.subheader("Grade comparison")
        grades = pd.DataFrame({"Profile": ["Original", "Modified"], "Grade": [original["grade"], modified["grade"]]})
        chart(px.bar(grades, x="Grade", y="Profile", color="Profile", text_auto=".2f", color_discrete_map=PROFILE_COLORS,
                     orientation="h").update_xaxes(range=[0, 20]).update_layout(showlegend=False))
    with b:
        if original["probabilities"] and modified["probabilities"]:
            st.subheader("Risk probability comparison")
            probs = pd.DataFrame([{"Profile": label, "Risk": risk, "Probability": out["probabilities"][risk]}
                                  for label, out in [("Original", original), ("Modified", modified)] for risk in RISKS])
            chart(px.bar(probs, x="Risk", y="Probability", color="Profile", barmode="group", color_discrete_map=PROFILE_COLORS,
                         text_auto=".0%").update_yaxes(range=[0, 1], tickformat=".0%"))
    changed = [FIELDS[k][0] for k in adjustable if values[k] != profile[k]]
    if changed:
        st.write(f"Edited inputs — {', '.join(changed)}. The predicted grade changed by {delta:+.2f} points. "
                 f"The risk category {'stayed ' + original['risk'] if original['risk'] == modified['risk'] else 'changed to ' + modified['risk']}.")
    else:
        st.caption("Modify an input to compare different profiles.")
    st.caption("The grade difference uses the full-precision outputs before display rounding.")
    st.info("These are model-based hypothetical predictions. They do not establish that changing an input causes a different outcome.")


def setting(name, default=""):
    value = os.environ.get(name)
    if value:
        return value
    try:
        secret = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        secret = None
    return secret or dotenv_values(APP_ROOT / ".env", interpolate=False).get(name) or default


def assistant_page():
    heading("Smart Data Mining Assistant", "Ask about dataset statistics, student groups, rule evidence, or model results.")
    api_key = setting("GEMINI_API_KEY")
    if not api_key:
        st.caption("Local evidence mode is active. Set GEMINI_API_KEY in your local .env file or hosting secrets to enable Gemini.")
    else:
        st.caption("Questions are sent to Gemini for evidence selection. Use public dataset row IDs and avoid private details.")
    log = st.session_state.setdefault("assistant_history", [])
    a, b = st.columns([4, 1], vertical_alignment="bottom")
    with a:
        suggestion = st.selectbox("Suggested questions", SUGGESTED)
    with b:
        ask = st.button("Ask suggestion", width="stretch")
    question = st.chat_input("Ask a project question", max_chars=600)
    question = suggestion if ask else question
    if question:
        previous = log[-1][0] if log else ""
        with st.spinner("Checking project evidence…"):
            reply = answer_question(question, api_key, setting("GEMINI_MODEL", DEFAULT_MODEL), previous)
        log.append((question, reply))
    for q, reply in log:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.markdown(reply.text)
            st.caption(f"{reply.mode}. {reply.notice}".strip())


PAGES = {
    "Overview & Data Analysis": ("Overview", overview),
    "Exploratory Data Analysis": ("Exploratory Data Analysis", eda_page),
    "Preprocessing & Feature Engineering": ("Preprocessing & Feature Engineering", preprocessing_page),
    "Student Prediction": ("Student Prediction", predict_page),
    "What-If Analysis": ("What-If Analysis", what_if),
    "Data Mining": ("Data Mining", mining),
    "Model Development": ("Model Development", model_development_page),
    "Model Evaluation": ("Model Evaluation", model_evaluation),
    "Smart Data Mining Assistant": ("Project Assistant", assistant_page),
}

with st.sidebar:
    with st.container(key="lab_brand", gap="small"):
        st.markdown("### Student Performance Lab")
        st.caption("AIE323 Data Mining · Team 24")
    st.divider()
    page = st.radio("Section", list(PAGES), format_func=lambda option: PAGES[option][0], label_visibility="collapsed")
    st.divider()
    st.caption("UCI Student Performance · Mathematics")

try:
    PAGES[page][1]()
except (ValueError, RuntimeError, OSError) as error:
    st.error(f"Could not complete this request. {error}")
