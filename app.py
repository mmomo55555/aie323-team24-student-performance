"""AIE323 Team 24 student performance dashboard."""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import dotenv_values
from streamlit.errors import StreamlitSecretNotFoundError

from assistant import DEFAULT_MODEL, SUGGESTED, answer_question
from utils import (FIELDS, HELP, RISKS, RISK_COLORS, SCENARIOS, STUDY_BANDS, cluster_risk,
                   cluster_silhouette, load_model, predict, pretty_model, profile_for, raw_fields,
                   read_csv, read_json, scenario_fields, students)

st.set_page_config(page_title="Student Performance Lab", page_icon="📊", layout="wide")

APP_ROOT = Path(__file__).resolve().parent
VIOLET, SKY, TEXT = "#b197ff", "#6dd9ff", "#f0eff8"
MUTED = "#b7b7cb"
HEATMAP = ["#242039", "#4f397f", "#7353ad"]
PROFILE_COLORS = {"Original": "#8e94b0", "Modified": VIOLET}
SCENARIO_TITLES = [key.title() for key in SCENARIOS]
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


def chart(fig, height=325):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=12, r=12, t=16, b=12),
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
    "Student Prediction": ("Student Prediction", predict_page),
    "What-If Analysis": ("What-If Analysis", what_if),
    "Data Mining": ("Data Mining", mining),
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
