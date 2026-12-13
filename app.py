"""AIE323 Team 24 student performance dashboard."""

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from assistant import DEFAULT_MODEL, SUGGESTED, answer_question
from utils import (FIELDS, HELP, RISKS, RISK_COLORS, SCENARIOS, STUDY_BANDS, cluster_risk,
                   predict, pretty_model, profile_for, raw_fields, read_csv, read_json, students)

st.set_page_config(page_title="Student Performance Lab", page_icon="📊", layout="wide")

VIOLET, SKY, TEXT = "#b197ff", "#6dd9ff", "#f0eff8"
MUTED = "#b7b7cb"
HEATMAP = ["#242039", "#4f397f", "#7353ad"]
PROFILE_COLORS = {"Original": "#8e94b0", "Modified": VIOLET}
SCENARIO_TITLES = [key.title() for key in SCENARIOS]
PAGES = (
    "Overview & Data Analysis", "Student Prediction", "Data Mining & Model Evaluation",
    "Smart Data Mining Assistant", "What-If Analysis",
)
NAV_LABELS = dict(zip(PAGES, ["Overview", "Student Prediction", "Mining & Evaluation", "Project Assistant", "What-If Analysis"]))
st.html(Path(__file__).resolve().parent / ".streamlit" / "dashboard.css")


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


def profile_editor(prefix):
    with st.container(border=True):
        a, b, c = st.columns([1, 1.2, 1.2])
        with a:
            scenario = st.selectbox("Prediction scenario", list(SCENARIOS), format_func=str.title, key=f"{prefix}_scenario")
        with b:
            source = st.radio("Profile source", ["Existing student", "Manual entry"], horizontal=True, key=f"{prefix}_source")
        if source == "Existing student":
            with c:
                row = st.selectbox("Mathematics dataset row", students().index.tolist(),
                                   format_func=lambda x: f"Student {x}", key=f"{prefix}_row")
        st.caption(f"{SCENARIOS[scenario]}. Student numbers are anonymous dataset row IDs."
                   if source == "Existing student" else SCENARIOS[scenario] + ".")
    if source == "Existing student":
        return scenario, profile_for(row, scenario), f"{scenario}_{row}"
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
    groups = read_json("cluster_info.json")["groups"]
    counts, shares = cluster_risk()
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
        table(profiles, {k: "{:.2f}" for k in ["Cluster 0", "Cluster 1", "All"]})
        st.caption("Ordinal measures use their original codes. Binary means are shares of Yes.")
    st.caption("K-means used 11 behavioral attributes. The silhouette score of 0.149 indicates substantial overlap.")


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


def evaluation_panel():
    scope = st.radio("Evaluation scope", ["Held-out test", "Training cross-validation"], horizontal=True)
    c, r = st.columns(2)
    if scope == "Training cross-validation":
        st.caption("Five folds on the 316 training rows. Phase 4 includes dummy baselines. Phase 5 compares default and tuned shortlisted models.")
        phase = st.selectbox("Experiment", ["Phase 5 tuning", "Phase 4 baseline comparison"])
        for box, title, filename, metric in [(c, "Classification", "classification", "macro_f1"),
                                             (r, "Regression", "regression", "RMSE")]:
            with box:
                st.subheader(title)
                if phase == "Phase 5 tuning":
                    frame = read_csv(filename + "_cv.csv", True).copy()
                    frame["model"] = frame.model.map(pretty_model)
                    table(frame[["scenario", "model", "baseline_" + metric, "tuned_" + metric, "best_params"]].round(3))
                else:
                    frame = read_csv("phase4_" + ("clf" if title == "Classification" else "reg") + "_results.csv")
                    table(frame.round(3))
        return
    st.caption("The same 79 held-out students are used across scenarios. Models and hyperparameters were selected on training folds.")
    for box, title, filename, metric in [(c, "Classification · macro F1", "classification", "macro_f1"),
                                         (r, "Regression · RMSE", "regression", "RMSE")]:
        with box:
            st.subheader(title)
            frame = read_csv(filename + "_test.csv", True).copy()
            frame["scenario"] = frame.scenario.str.title()
            frame["model"] = frame.model.map(pretty_model)
            fig = px.bar(frame, x="scenario", y=metric, color="version", barmode="group",
                         color_discrete_map={"baseline": "#8e94b0", "tuned": VIOLET},
                         category_orders={"scenario": SCENARIO_TITLES}, hover_data=["model"],
                         labels={"scenario": "Scenario", "RMSE": "RMSE (grade points)", "macro_f1": "Macro F1"})
            chart(fig)
            with st.expander("View metric values"):
                table(frame.round(3))
    st.subheader("Where the models make errors")
    scenario = st.selectbox("Inspect scenario", list(SCENARIOS), format_func=str.title)
    p = read_csv("test_predictions.csv", True).query("scenario == @scenario")
    error = read_csv("error_analysis.csv", True).set_index("scenario").loc[scenario]
    st.caption(f"{int(error.missed_high)} of {int(error.high_total)} actual High-risk cases were missed. "
               f"MAE was {error.MAE_zero:.2f} for the {int(error.zero_count)} zero grades and {error.MAE_nonzero:.2f} for nonzero grades.")
    a, b = st.columns(2)
    with a:
        matrix = pd.crosstab(p.actual_risk, p.risk_tuned).reindex(index=RISKS, columns=RISKS, fill_value=0)
        chart(px.imshow(matrix, text_auto=True, color_continuous_scale=HEATMAP, aspect="auto",
                        labels={"x": "Predicted risk", "y": "Actual risk", "color": "Records"}))
    with b:
        chart(px.scatter(p, x="actual_grade", y="grade_tuned", opacity=.7, color_discrete_sequence=[SKY],
                         labels={"actual_grade": "Actual G3", "grade_tuned": "Predicted G3"})
              .add_shape(type="line", x0=0, x1=20, y0=0, y1=20, line=dict(dash="dot", color=MUTED)))
    st.subheader("Permutation feature importance")
    task = st.radio("Model task", ["Classification", "Regression"], horizontal=True, key="importance_task")
    code = "clf" if task == "Classification" else "reg"
    importance = read_csv("feature_importance.csv", True).query("scenario == @scenario and task == @code")
    chart(px.bar(importance.nlargest(8, "importance").sort_values("importance"),
                 y="feature", x="importance", orientation="h", color_discrete_sequence=[SKY],
                 labels={"feature": "Feature", "importance": "Decrease in macro F1" if code == "clf" else "Increase in RMSE"}))
    st.caption("Importance measures the effect of shuffling a feature on held-out performance. Correlated features can share predictive signal.")


def mining():
    heading("Data Mining & Model Evaluation", "Explore student groups, rule evidence, and the performance of the six exported models.")
    a, b, c = st.tabs(["Student clusters", "Association rules", "Model evaluation"])
    with a:
        cluster_panel()
    with b:
        rules_panel()
    with c:
        evaluation_panel()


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
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        return default


def assistant_page():
    heading("Smart Data Mining Assistant", "Ask about dataset statistics, student groups, rule evidence, or model results.")
    api_key = setting("GEMINI_API_KEY")
    if not api_key:
        st.caption("Local evidence mode is active. Configure Gemini credentials in the hosting settings to enable Gemini.")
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


with st.sidebar:
    with st.container(key="lab_brand", gap="small"):
        st.markdown("### Student Performance Lab")
        st.caption("AIE323 Data Mining · Team 24")
    st.divider()
    page = st.radio("Section", PAGES, format_func=NAV_LABELS.get, label_visibility="collapsed")
    st.divider()
    st.caption("UCI Student Performance · Mathematics")

try:
    dict(zip(PAGES, [overview, predict_page, mining, assistant_page, what_if]))[page]()
except (ValueError, RuntimeError, OSError) as error:
    st.error(f"Could not complete this request. {error}")
