"""Editable report source. Run with ReportLab and Matplotlib installed."""

from io import BytesIO
from pathlib import Path
import json
import sys
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import ROOT, RISKS, SCENARIOS, cluster_risk, pretty_model, read_csv, students

OUT = ROOT / "report"
INK = "#152c42"
MUTED = "#40566b"
TEAL = "#087862"
BLUE = "#35648d"
PALE = "#eaf1f5"
LINE = "#dce6ed"
styles = {
    "kicker": ParagraphStyle("Kicker", fontName="Helvetica-Bold", fontSize=10, leading=13,
                             textColor=colors.HexColor(TEAL), spaceAfter=12),
    "title": ParagraphStyle("Title", fontName="Helvetica-Bold", fontSize=33, leading=36,
                            textColor=colors.HexColor(INK), spaceAfter=14),
    "section": ParagraphStyle("Section", fontName="Helvetica-Bold", fontSize=24, leading=28,
                              textColor=colors.HexColor(INK), spaceAfter=11),
    "sub": ParagraphStyle("Sub", fontName="Helvetica-Bold", fontSize=13, leading=16,
                          textColor=colors.HexColor(INK), spaceBefore=9, spaceAfter=5),
    "body": ParagraphStyle("Body", fontName="Helvetica", fontSize=10.5, leading=14.75,
                           textColor=colors.HexColor(INK), spaceAfter=8),
    "small": ParagraphStyle("Small", fontName="Helvetica", fontSize=9, leading=12,
                            textColor=colors.HexColor(MUTED), spaceAfter=8),
    "cell": ParagraphStyle("Cell", fontName="Helvetica", fontSize=9.2, leading=12,
                           textColor=colors.HexColor(INK), alignment=TA_LEFT),
    "header": ParagraphStyle("Header", fontName="Helvetica-Bold", fontSize=9, leading=11,
                             textColor=colors.white),
}
story = []
data = students()
counts, shares = cluster_risk()
errors = read_csv("error_analysis.csv", True).set_index("scenario")
clf = read_csv("classification_test.csv", True)
reg = read_csv("regression_test.csv", True)
clf_t = clf.query("version == 'tuned'").set_index("scenario")
reg_t = reg.query("version == 'tuned'").set_index("scenario")
rules = read_csv("association_rules.csv")
evidence = json.loads((OUT / "verification.json").read_text(encoding="utf-8"))


def p(text, style="body"):
    story.append(Paragraph(text, styles[style]))


def section(number, name):
    story.append(PageBreak())
    p(f"AIE323 DATA MINING   /   TEAM 24   /   {number}", "kicker")
    p(name, "section")


def grid(head, rows, widths):
    formatted = [[Paragraph(escape(str(c)), styles["header"]) for c in head]]
    formatted += [[Paragraph(escape(str(c)), styles["cell"]) for c in row] for row in rows]
    t = Table(formatted, colWidths=widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(PALE)]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor(LINE)),
    ]))
    story.extend([t, Spacer(1, 8)])


def figure(fig, caption):
    memory = BytesIO()
    fig.savefig(memory, format="png", dpi=180, facecolor="white")
    plt.close(fig)
    memory.seek(0)
    width, height = ImageReader(memory).getSize()
    story.append(Image(memory, width=490, height=490 * height / width, hAlign="LEFT"))
    p(caption, "small")


def decorate(canvas, doc):
    width, _ = A4
    canvas.setStrokeColor(colors.HexColor(LINE))
    canvas.line(48, 43, width - 48, 43)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.setFont("Helvetica", 8)
    canvas.drawString(48, 29, "STUDENT ACADEMIC PERFORMANCE & RISK ANALYSIS")
    canvas.drawRightString(width - 48, 29, str(doc.page))


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#a2b5c3", "xtick.color": MUTED, "ytick.color": MUTED})

p("AIE323 DATA MINING   /   GUIDED PROJECT 3   /   TEAM 24", "kicker")
p("Student Academic<br/>Performance &amp;<br/>Risk Analysis", "title")
p("Final project report", "sub")
p("We used secondary-school mathematics records to estimate a final grade and identify students who might benefit from review. "
  "The project compares predictions before period grades, after G1, and after G2. It also explores behavior groups and recurring "
  "patterns that can inform questions for educators.")
grid(["Math records", "Schools", "Mean final grade", "Observed High risk"],
     [[len(data), data.school.nunique(), f"{data.G3.mean():.2f}/20", f"{data.risk_level.eq('High').mean():.1%}"]],
     [125, 90, 138, 142])
p("Dataset and exploratory analysis", "sub")
p("The UCI Student Performance dataset includes Mathematics and Portuguese language course files. We used the 395 rows in "
  "the Mathematics file, collected through school reports and questionnaires at two Portuguese secondary schools. "
  "Its 33 original attributes include nominal variables such as school and caregiver role, binary variables such as school support, "
  "ordinal codes such as study time, and discrete numerical variables such as absences and period grades.")
fig, ax = plt.subplots(figsize=(8, 2.42), layout="constrained")
grades = data.G3.value_counts().reindex(range(21), fill_value=0)
ax.bar(grades.index, grades, color=[BLUE if g == 0 else TEAL for g in grades.index], width=.78)
ax.set(xlabel="Final mathematics grade (G3, 0–20)", ylabel="Records", xticks=range(0, 21, 2))
ax.set_axisbelow(True)
ax.grid(axis="y", alpha=.18)
figure(fig, f"Figure 1. The median final grade is {data.G3.median():.0f}/20. Zero final grades account for "
       f"{data.G3.eq(0).sum()} of {len(data)} records. Source: Mathematics data, Phase 1.")
p("Phase 1 interprets ten plots covering grade distributions and progression, study time, failures, school support, sex, "
  "residence, absences, and rank correlations. The absence median is 4, with an upper tail reaching 75.", "small")

section("METHODS", "Data preparation and mining")
p("Targets and grade bands", "sub")
p("Regression targets G3 on a 0–20 scale. Classification groups G3 into High (0–9, below the 10/20 pass boundary), "
  "Medium (10–13, passing with a modest margin), and Low (14–20, at least 70% of the grade scale). "
  "The 14/20 threshold is a project-defined distinction for a stronger passing margin.")
grid(["Risk", "Grade range", "Records", "Share"], [[k, RISKS[k].replace("–", "-"), data.risk_level.eq(k).sum(),
      f"{data.risk_level.eq(k).mean():.1%}"] for k in RISKS], [105, 125, 125, 140])
p("Preparation and leakage controls", "sub")
p("Phase 2 checked for nulls, blank entries, duplicates and invalid ranges. All 395 records were retained. IQR-flagged values "
  "fell within valid ranges. The team retained raw absences and added log1p(absences). Other derived variables were mean parental "
  "education, a 5:2 weekday/weekend alcohol score, support count, and the Late-only G2 minus G1 change.")
p("The fixed stratified split contains 316 training and 79 held-out rows. Pipelines learn one-hot encoding, scaling, "
  "and feature selection inside the training folds. The team compared standard, min-max, and robust scaling plus all features, "
  "mutual information, random forest selection, and PCA. Phase 5 uses standardization and task-specific random forest selection. "
  "Early excludes G1 and G2, Mid uses G1 only, and Late uses both. G3 and risk are excluded from every input.")
p("Behavioral clustering and association rules", "sub")
p("Phase 3 compared K-means, hierarchical clustering, and Gaussian mixtures on 11 behavioral fields. It checked size balance, "
  "internal metrics, and stability. K-means with k=2 had silhouette 0.149 and mean subsample ARI 0.857, indicating overlapping "
  "but reasonably reproducible groups. Observed outcomes were joined after clustering.")
profiles = read_csv("cluster_profiles.csv").set_index("feature")
grid(["Group", "Records", "Absences, mean", "G3, mean", "High risk"], [
    [f"Cluster {i}", counts.loc[i].sum(), f"{profiles.loc['absences', f'group_{i}']:.2f}",
     f"{data.join(read_csv('student_clusters.csv').set_index('row_id')).query('cluster == @i').G3.mean():.2f}",
     f"{shares.loc[i, 'High']:.1%}"] for i in counts.index], [100, 78, 130, 95, 92])
p("Apriori and FP-Growth found the same frequent itemsets at minimum support 0.05. The strongest exported rule by lift "
  "combines frequent outings and past failures. Of the 40 records with both antecedents, 29 were High risk "
  "(support 7.34%, confidence 72.5%, lift 2.20). The behavior-only rules were weaker. These patterns are exploratory.")

section("SUPERVISED LEARNING", "Model evaluation and tuning")
p("Phase 4 compared a majority dummy with logistic regression, a decision tree, k-nearest neighbors, RBF SVM, random forest, "
  "and gradient boosting. The team also compared a mean dummy, linear regression, ridge, random forest and gradient boosting for G3. "
  "Class-weight tests, zero-grade exclusions and cluster membership experiments informed the shortlist. "
  "Zero-grade records stayed in training, and the cluster label stayed outside the final features.")
p("Phase 5 tuned shortlisted models using the same five training folds stratified by risk. Macro F1 selected classifiers, "
  "with High-risk recall as the scenario-level tie-breaker. RMSE selected regressors. Both tasks used the 79-row holdout after selection.")
grid(["Scenario", "Classifier", "Macro F1", "High recall", "Regressor", "MAE", "RMSE"], [
    [s.title(), pretty_model(clf_t.loc[s, "model"]), f"{clf_t.loc[s, 'macro_f1']:.3f}",
     f"{clf_t.loc[s, 'high_recall']:.3f}", pretty_model(reg_t.loc[s, "model"]),
     f"{reg_t.loc[s, 'MAE']:.3f}", f"{reg_t.loc[s, 'RMSE']:.3f}"] for s in SCENARIOS],
     [58, 94, 59, 60, 94, 57, 73])
p("Table 3. Tuned-model test results. MAE and RMSE are in grade points. The test set contains 26 High-risk records.", "small")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 2.65), layout="constrained")
order = list(SCENARIOS)
for ax, frame, col, ylabel in [(ax1, clf, "macro_f1", "Macro F1"), (ax2, reg, "RMSE", "RMSE (grade points)")]:
    x = range(len(order))
    for variant, color, offset in [("baseline", "#a1b7c9", -.18), ("tuned", TEAL, .18)]:
        values = frame.query("version == @variant").set_index("scenario").loc[order, col]
        ax.bar([k + offset for k in x], values, width=.34, color=color, label=variant.title())
    ax.set(xticks=list(x), xticklabels=[s.title() for s in order], ylabel=ylabel)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
ax1.set_ylim(0, 1.06)
ax2.set_ylim(0, max(reg.RMSE) + 0.85)
figure(fig, "Figure 2. Untuned and tuned holdout results. The baseline bars use the strongest shortlisted default configurations "
       "on training folds. Phase 4's majority and mean dummy benchmarks are reported separately in the notebook.")
p(f"Early missed {errors.loc['early', 'missed_high']} of 26 High-risk cases, Mid missed {errors.loc['mid', 'missed_high']}, "
  f"and Late missed {errors.loc['late', 'missed_high']}. Zero-grade test rows had larger errors: Early MAE was "
  f"{errors.loc['early', 'MAE_zero']:.2f} for zeros and {errors.loc['early', 'MAE_nonzero']:.2f} for nonzeros. "
  "Permutation analysis ranked G1 and G2 first in Mid and Late, respectively, for both tasks. Correlated variables "
  "can share importance, and permutation scores describe the fitted models.")

section("FINDINGS", "Findings and dashboard implementation")
top = rules.query("rule == 'past_failures'").iloc[0]
actions = [
    ("Refresh estimates after each period grade",
     f"Macro F1 rises from {clf_t.loc['early', 'macro_f1']:.3f} Early to {clf_t.loc['late', 'macro_f1']:.3f} Late. "
     "Schedule model updates at grading checkpoints and keep early support available while stronger inputs are pending."),
    ("Review early risk with teachers",
     f"The Early model missed {errors.loc['early', 'missed_high']} of 26 High-risk test cases. "
     "Use the prediction alongside teacher observations and recorded grades before deciding whom to contact."),
    ("Offer follow-up after a past failure",
     f"{top.confidence:.1%} of the {top.students} students with past failures were High risk in the observed data. "
     "Use academic history as a reason to ask what support the student needs."),
    ("Use group profiles to plan support capacity",
     f"High risk was {shares.loc[0, 'High']:.1%} in Cluster 0 and {shares.loc[1, 'High']:.1%} in Cluster 1. "
     "Use the aggregate profile to plan study and attendance support. The overlapping groups have limited value as individual labels."),
    ("Clarify the meaning of zero grades",
     f"The cohort contains {data.G3.eq(0).sum()} zero grades, and the Early model's MAE on the seven test zeros was "
     f"{errors.loc['early', 'MAE_zero']:.2f}. Review assessment status and document missing exams or withdrawals when known."),
]
for title, detail in actions:
    p(title, "sub")
    p(detail)
p("Web application", "sub")
p("The Streamlit dashboard includes overview charts, student prediction, clustering and association-rule views, "
  "model evaluation, an evidence-based assistant, and What-If Analysis. It loads the trained Joblib pipelines and saved CSV/JSON results. "
  "Manual and existing profiles use the same row-wise transformations, fitted encoders, scalers, and feature selectors as training. "
  "The simulator reuses the model input pipeline after each edit. Charts use Plotly, and the app displays probabilities only when the "
  "classifier implements them.")
p("The local application and both bonus pages passed interaction checks. Public hosting requires a connected GitHub "
  "and Streamlit account. Academic risk estimates support review and are not definitive judgments.", "small")

section("BONUS VERIFICATION", "Assistant and What-If Analysis")
p("Smart Data Mining Assistant", "sub")
p("Gemini selects from a compact catalog drawn from the project data and evaluation artifacts. The application validates the "
  "returned evidence IDs and renders the associated text and source references. Row-specific inference runs locally through the "
  "exported models. Local evidence mode gives answers if credentials are missing or the API is unavailable.")
for item in evidence["assistant"][:3]:
    p(escape(item["question"]), "sub")
    parts = item["text"].split("\n\n")
    p(escape(parts[0].replace("**", "")))
    p(escape(parts[-1].strip("*")) + ". Checked against the source. Correct in local evidence mode.", "small")
p("HTTP parsing and quota fallback passed with simulated responses. A live Gemini request requires an API key. "
  "The verification record includes two additional checks for association rules and model prediction.", "small")
p("What-If Analysis on dataset row 0", "sub")
grid(["Scenario and edit", "Original grade / risk", "Modified grade / risk", "Change"],
     [[f"{item['scenario'].title()}: {item['field']} {item['old']} to {item['new']}",
       f"{item['before']['grade']:.2f} / {item['before']['risk']}",
       f"{item['after']['grade']:.2f} / {item['after']['risk']}", f"{item['delta']:+.2f}"]
      for item in evidence["what_if"]], [171, 113, 120, 91])
for item in evidence["what_if"]:
    a, b = item["before"], item["after"]
    p(f"{item['title']}. High-risk probability changed from {a['probabilities'].get('High', 0):.1%} to "
      f"{b['probabilities'].get('High', 0):.1%}. The category went from {a['risk']} to {b['risk']}.", "small")
p("The simulator recomputes dependent fields such as log absences or grade trend before inference. Grade differences use "
  "unrounded outputs. Changes in predictions describe the model's behavior and do not establish causal effects.", "small")

section("CRITICAL REFLECTION", "Limitations and Future Work")
grid(["Priority and limitation", "Implementation and expected benefit", "Validation"], [
    ["1. Checkpoint timing. Absence totals may include future events in Early and Mid.",
     "Build dated snapshots at each grading checkpoint. Fit and validate using only events known at each cutoff. "
     "This would make the early evaluation more realistic.",
     "Replay checkpoints on a prospective cohort. Report macro F1, High-risk recall and RMSE."],
    ["2. Generalization. Two schools, 395 records and one held-out split.",
     "Collect later cohorts and additional schools. Reserve a complete cohort or school for final validation. "
     "This would quantify transfer across cohorts and settings.",
     "Report site-specific metrics and bootstrap intervals for macro F1, High-risk recall and RMSE."],
    ["3. Missed cases and uncertain probabilities. Early recall is weak and calibration is untested.",
     "Estimate calibration and subgroup error using training folds. Test calibrated thresholds at a fixed review workload. "
     "This would clarify the balance between missed students and false alarms.",
     "Compare Brier score, reliability plots, and subgroup recall and false-positive rates on independent data."],
    ["4. Ambiguous zero grades. The data does not state why the zero was recorded.",
     "Collect assessment and withdrawal status. Test a two-stage approach if the new labels support distinct pathways. "
     "This would distinguish grade estimation from assessment completion.",
     "Compare MAE on zero and nonzero records and PR-AUC for status prediction on a separate cohort."],
], [130, 202, 163])
p("Conclusion", "sub")
p(f"Later period grades bring the clearest improvement. The Late models reach {clf_t.loc['late', 'macro_f1']:.3f} macro F1 and "
  f"{reg_t.loc['late', 'RMSE']:.3f} RMSE on the held-out rows. Early models remain limited for individual screening. "
  "The dashboard connects predictions, descriptive patterns, and low-stakes simulations to the underlying project evidence.")
p("References", "sub")
p('1. Cortez, P. (2008). Student Performance. UCI Machine Learning Repository. '
  '<link href="https://doi.org/10.24432/C5TG7T" color="#087862">doi:10.24432/C5TG7T</link>. CC BY 4.0.', "small")
p("2. Cortez, P., and Silva, A. M. G. (2008). Using Data Mining to Predict Secondary School Student Performance. "
  "Proceedings of the Fifth Annual Future Business Technology Conference.", "small")
p("3. AIE323 Data Mining Final Project guided brief and Data Mining Project Bonus brief. Course materials.", "small")
p("4. Team 24. Notebooks, Phases 1-5, cumulative modeling artifacts, and Phase 6 verification record.", "small")

doc = SimpleDocTemplate(str(OUT / "AIE323_Team24_Final_Report.pdf"), pagesize=A4, leftMargin=48, rightMargin=48,
                        topMargin=47, bottomMargin=57, title="Student Academic Performance & Risk Analysis",
                        author="AIE323 Team 24")
doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
