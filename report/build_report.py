"""Editable report generator for AIE323 Team 24 Final Report.

Run from repository root with ReportLab and Matplotlib installed:
    .venv\\Scripts\\python.exe report\\build_report.py
"""

from io import BytesIO
import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import (
    ROOT,
    RISKS,
    SCENARIOS,
    cluster_risk,
    cluster_silhouette,
    pipeline_feature_info,
    pretty_model,
    raw_students,
    read_csv,
    read_json,
    scenario_fields,
    students,
)

OUT = ROOT / "report"
PDF_PATH = OUT / "AIE323_Team24_Final_Report.pdf"

# Clean academic palette echoing the dashboard's violet/slate identity while staying crisp on white paper
INK = "#191829"
MUTED = "#4e5166"
ACCENT = "#5b3fa6"
SKY = "#1f7a9c"
MINT = "#128067"
CORAL = "#c4455b"
PALE = "#f3f1fa"
LINE = "#dad6eb"

styles = {
    "kicker": ParagraphStyle(
        "Kicker", fontName="Helvetica-Bold", fontSize=9.2, leading=12,
        textColor=colors.HexColor(ACCENT), spaceAfter=8,
    ),
    "title": ParagraphStyle(
        "Title", fontName="Helvetica-Bold", fontSize=28, leading=32,
        textColor=colors.HexColor(INK), spaceAfter=10,
    ),
    "section": ParagraphStyle(
        "Section", fontName="Helvetica-Bold", fontSize=20, leading=24,
        textColor=colors.HexColor(INK), spaceAfter=8,
    ),
    "sub": ParagraphStyle(
        "Sub", fontName="Helvetica-Bold", fontSize=11.4, leading=14,
        textColor=colors.HexColor(INK), spaceBefore=7, spaceAfter=3.5,
    ),
    "body": ParagraphStyle(
        "Body", fontName="Helvetica", fontSize=9.4, leading=13,
        textColor=colors.HexColor(INK), spaceAfter=5,
    ),
    "small": ParagraphStyle(
        "Small", fontName="Helvetica", fontSize=8.3, leading=11,
        textColor=colors.HexColor(MUTED), spaceAfter=5,
    ),
    "cell": ParagraphStyle(
        "Cell", fontName="Helvetica", fontSize=8.2, leading=10.4,
        textColor=colors.HexColor(INK), alignment=TA_LEFT,
    ),
    "header": ParagraphStyle(
        "Header", fontName="Helvetica-Bold", fontSize=8.2, leading=10,
        textColor=colors.white, alignment=TA_LEFT,
    ),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#9a96b3",
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})

# Load actual project artifacts as single source of truth
raw = raw_students()
data = students()
split = read_json("split.json")
features_meta = read_json("features.json")
shortlist_meta = read_json("shortlist.json")
manifest = read_json("manifest.json", True)
counts, shares = cluster_risk()
silhouette = cluster_silhouette()
profiles = read_csv("cluster_profiles.csv").set_index("feature")
clusters_df = read_csv("student_clusters.csv").set_index("row_id")
rules = read_csv("association_rules.csv")
p4_clf = read_csv("phase4_clf_results.csv")
p4_reg = read_csv("phase4_reg_results.csv")
p5_clf_cv = read_csv("classification_cv.csv", True)
p5_reg_cv = read_csv("regression_cv.csv", True)
clf_test = read_csv("classification_test.csv", True)
reg_test = read_csv("regression_test.csv", True)
clf_t = clf_test.query("version == 'tuned'").set_index("scenario")
clf_b = clf_test.query("version == 'baseline'").set_index("scenario")
reg_t = reg_test.query("version == 'tuned'").set_index("scenario")
reg_b = reg_test.query("version == 'baseline'").set_index("scenario")
errors = read_csv("error_analysis.csv", True).set_index("scenario")
importance = read_csv("feature_importance.csv", True)
evidence = json.loads((OUT / "verification.json").read_text(encoding="utf-8"))

train_df = data.loc[split["train"]]
test_df = data.loc[split["test"]]
story = []


def p(text, style="body"):
    story.append(Paragraph(text, styles[style]))


def section(kicker, heading_text):
    story.append(PageBreak())
    p(f"AIE323 DATA MINING   /   TEAM 24   /   {kicker}", "kicker")
    p(heading_text, "section")


def grid(head, rows, widths):
    formatted = [[Paragraph(escape(str(c)), styles["header"]) for c in head]]
    formatted += [[Paragraph(escape(str(c)), styles["cell"]) for c in row] for row in rows]
    table_obj = Table(formatted, colWidths=widths, hAlign="LEFT", repeatRows=1)
    table_obj.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(PALE)]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor(LINE)),
    ]))
    story.extend([table_obj, Spacer(1, 5)])


def figure(fig, caption, width_pt=499):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    w, h = ImageReader(buf).getSize()
    img = Image(buf, width=width_pt, height=width_pt * h / w, hAlign="LEFT")
    story.append(KeepTogether([img, Spacer(1, 3), Paragraph(caption, styles["small"])]))


def fmt_params(raw_json):
    params = json.loads(raw_json)
    return ", ".join(f"{k.removeprefix('model__')}={v}" for k, v in params.items()) or "Starting config"


def decorate(canvas, doc):
    width, _ = A4
    canvas.setStrokeColor(colors.HexColor(LINE))
    canvas.line(48, 42, width - 48, 42)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.setFont("Helvetica", 7.8)
    canvas.drawString(48, 28, "ALAMEIN INTERNATIONAL UNIVERSITY  ·  AIE323 DATA MINING  ·  TEAM 24 (PROJECT 3)")
    canvas.drawRightString(width - 48, 28, f"Page {doc.page}")


# =============================================================================
# PAGE 1 — COVER & EXECUTIVE OVERVIEW
# =============================================================================
p("ALAMEIN INTERNATIONAL UNIVERSITY   /   AIE323 DATA MINING   /   PROJECT 3", "kicker")
p("Student Academic Performance<br/>&amp; Risk Analysis", "title")
p(
    "Complete End-to-End Data Mining Report covering Exploratory Data Analysis, Preprocessing &amp; Feature Engineering, "
    "Clustering &amp; Association Rule Mining, Supervised Model Development &amp; Hyperparameter Tuning, Held-Out Evaluation, "
    "Nine-Page Public Streamlit Deployment, and Bonus Features (Smart Data Mining Assistant &amp; What-If Analysis)."
)

grid(
    ["Team 24 Members", "Student ID", "Project Metadata", "Details"],
    [
        ["Sama Osama Goma Ahmed", "23101571", "Course & Project", "AIE323 Data Mining · Project 3 (30 + 5 Bonus)"],
        ["Rodaina Mohamed Mustafa", "23101892", "Dataset", "UCI Student Performance — Mathematics (n = 395)"],
        ["Abdelrahman Mohamed", "23101577", "Teaching Assistant", "Eng. Menna"],
        ["Mohamed Eslam", "23101451", "Live Public App", "aie323-team24-student-performance.streamlit.app"],
        ["Yousef Nafea", "23102361", "GitHub Repository", "github.com/mmomo55555/aie323-team24-student-performance"],
        ["Ahmed Sherif", "23100755", "Technology Stack", "Python 3.12 · Streamlit · Plotly · scikit-learn 1.8.0"],
    ],
    [132, 62, 100, 205],
)

p("Executive Summary", "sub")
p(
    f"Using the UCI Mathematics cohort ({len(raw)} student records from two Portuguese secondary schools, 33 original attributes), "
    "Team 24 built a leakage-safe Data Mining pipeline to predict final mathematics grades (G3, 0–20) and three-tier academic risk "
    "(High 0–9, Medium 10–13, Low 14–20) across three realistic school-year checkpoints: <b>Early</b> (before period grades), "
    "<b>Mid</b> (after G1), and <b>Late</b> (after G1 and G2). All six production models were selected exclusively via 5-fold "
    f"stratified cross-validation on {len(train_df)} training records and evaluated once on {len(test_df)} held-out students."
)

grid(
    ["Records / Columns", "Mean / Median G3", "Observed High Risk", "Held-Out Macro F1 (E→L)", "Held-Out RMSE (E→L)"],
    [[
        f"{len(raw)} rows · {raw.shape[1]} raw",
        f"{raw.G3.mean():.2f} / {raw.G3.median():.0f}",
        f"{data.risk_level.eq('High').sum()} ({data.risk_level.eq('High').mean():.1%})",
        f"{clf_t.loc['early', 'macro_f1']:.3f} -> {clf_t.loc['late', 'macro_f1']:.3f}",
        f"{reg_t.loc['early', 'RMSE']:.3f} -> {reg_t.loc['late', 'RMSE']:.3f}",
    ]],
    [98, 92, 103, 103, 103],
)

p("Deliverable Alignment with Course Rubric", "sub")
p(
    "This report and the live nine-page Streamlit dashboard expose every phase of the team's notebooks directly from the "
    "saved artifacts without retraining at startup: (1) <b>Overview</b>, (2) <b>Exploratory Data Analysis</b> (all 10 Phase 1 plots), "
    "(3) <b>Preprocessing &amp; Feature Engineering</b> (Phase 2 audit, split, formulas, and pipeline dimensions), "
    "(4) <b>Student Prediction</b>, (5) <b>What-If Analysis</b> (Bonus), (6) <b>Data Mining</b> (Phase 3 K-Means &amp; Apriori/FP-Growth), "
    "(7) <b>Model Development</b> (Phase 4 &amp; 5 candidate comparisons and tuning), (8) <b>Model Evaluation</b> (held-out diagnostics "
    "&amp; permutation importance), and (9) <b>Project Assistant</b> (Bonus)."
)

# =============================================================================
# PAGE 2 — DATASET UNDERSTANDING & EXPLORATORY DATA ANALYSIS (PHASE 1)
# =============================================================================
section("PHASE 1 · DATA UNDERSTANDING &amp; EDA", "Dataset Profile &amp; Exploratory Data Analysis")
p(
    "The dataset originates from Cortez (2008, UCI Machine Learning Repository, CC BY 4.0) and combines official school grade "
    "reports with student questionnaires from Gabriel Pereira (GP, 349 students) and Mousinho da Silveira (MS, 46 students). "
    "Each record represents one student in Mathematics across <b>33 original columns</b>: 17 nominal/binary attributes, "
    "10 ordinal codes (parental education, travel/study time, family quality, free time, outings, alcohol, health), and "
    "6 discrete numerical attributes (age, failures, absences, G1, G2, and final target G3). Missing values equal 0."
)

# Multi-panel figure summarizing key Phase 1 EDA plots
fig, axes = plt.subplots(2, 2, figsize=(8.4, 3.85), layout="constrained")
# Panel A: G3 distribution
g3_counts = raw["G3"].value_counts().reindex(range(21), fill_value=0)
axes[0, 0].bar(g3_counts.index, g3_counts, color=[CORAL if g == 0 else ACCENT for g in g3_counts.index], width=0.8)
axes[0, 0].set(title="A. Final Grade Distribution (G3)", xlabel="G3 (0–20)", ylabel="Students", xticks=range(0, 21, 2))
axes[0, 0].grid(axis="y", alpha=0.2)

# Panel B: Grades across periods
bp = axes[0, 1].boxplot([raw["G1"], raw["G2"], raw["G3"]], tick_labels=["G1", "G2", "G3"], patch_artist=True)
for patch, col in zip(bp["boxes"], [SKY, ACCENT, MINT]):
    patch.set_facecolor(col)
    patch.set_alpha(0.65)
axes[0, 1].set(title="B. Period Grade Progression", ylabel="Grade (0–20)", ylim=(-1, 21))
axes[0, 1].grid(axis="y", alpha=0.2)

# Panel C: G3 by Past Failures
fail_groups = [raw.loc[raw.failures == k, "G3"] for k in sorted(raw.failures.unique())]
fail_labels = [f"{k}\n(n={(raw.failures == k).sum()})" for k in sorted(raw.failures.unique())]
bp2 = axes[1, 0].boxplot(fail_groups, tick_labels=fail_labels, patch_artist=True)
for patch in bp2["boxes"]:
    patch.set_facecolor(SKY)
    patch.set_alpha(0.65)
axes[1, 0].set(title="C. Final Grade by Past Failures", xlabel="Prior Failures", ylabel="G3 (0–20)", ylim=(-1, 21))
axes[1, 0].grid(axis="y", alpha=0.2)

# Panel D: Spearman Correlation Heatmap (exact 9 Phase 1 columns)
corr_cols = ["age", "studytime", "failures", "absences", "goout", "Medu", "G1", "G2", "G3"]
corr = raw[corr_cols].corr(method="spearman")
im = axes[1, 1].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
axes[1, 1].set_xticks(range(len(corr_cols)), corr_cols, rotation=38, ha="right", fontsize=6.8)
axes[1, 1].set_yticks(range(len(corr_cols)), corr_cols, fontsize=6.8)
axes[1, 1].set_title("D. Spearman Rank Correlations")
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        val = corr.iloc[i, j]
        txt = f"{val:+.2f}".replace("+0.", ".").replace("-0.", "-.").replace("+1.00", "1.0")
        axes[1, 1].text(j, i, txt, ha="center", va="center",
                        fontsize=5.6, color="white" if abs(val) > 0.55 else INK)

figure(
    fig,
    f"Figure 1. Selected Phase 1 EDA visualizations (all 10 plots are interactive in the dashboard's Exploratory Data Analysis page). "
    f"Median G3 is {raw.G3.median():.0f}/20 with {raw.G3.eq(0).sum()} zero grades ({raw.G3.eq(0).mean():.1%}); "
    f"Spearman rank correlations with G3 are {corr.loc['G3', 'G2']:+.2f} for G2 and {corr.loc['G3', 'G1']:+.2f} for G1.",
)

p("Summary of All Ten Interpreted Phase 1 Visualizations", "sub")
abs_rho = float(raw[["absences", "G3"]].corr(method="spearman").iloc[0, 1])
grid(
    ["#", "Section & Chart", "Key Evidence & Interpretation (Correlation != Causation)"],
    [
        ["1", "Academic · G3 distribution", f"Mean {raw.G3.mean():.2f}, median {raw.G3.median():.0f}/20; {raw.G3.eq(0).sum()} zeros (9.6%) retained for analysis."],
        ["2", "Academic · G1/G2/G3 periods", f"Medians steady at 11/11/11; zeros rise from {raw.G1.eq(0).sum()} (G1) to {raw.G2.eq(0).sum()} (G2) to {raw.G3.eq(0).sum()} (G3)."],
        ["3", "Academic · Past failures", "Median G3 drops sharply from 11/20 (0 failures, n=312) to 8/20 (1 failure, n=50) and 6/20 (3 failures)."],
        ["4", "Academic · School support", "Supported students have lower median G3 (9 vs 11); reflects targeting struggling students, not causal harm."],
        ["5", "Behavior · Weekly study time", "Medians rise modestly across bands (10–12/20) with heavy overlap and small >10h group (n=27)."],
        ["6", "Behavior · Absence distribution", f"Right-skewed (median {raw.absences.median():.0f}, Q3 {raw.absences.quantile(0.75):.0f}, max {raw.absences.max()}), motivating log1p transform."],
        ["7", "Behavior · Absences vs G3", f"Weak monotonic link (Spearman rho = {abs_rho:+.2f}); all 38 G3=0 rows occur at 0 absences."],
        ["8", "Demographics · Recorded sex", "Substantial overlap (Male median 11, Female 10); observational comparison cannot isolate confounders."],
        ["9", "Demographics · Residence", "Urban students (n=307, median 11) slightly exceed rural (n=88, median 10) with wide overlap."],
        ["10", "Correlation · Spearman matrix", f"G2 ({corr.loc['G3', 'G2']:+.2f}) and G1 ({corr.loc['G3', 'G1']:+.2f}) dominate G3; failures ({corr.loc['G3', 'failures']:+.2f}) & Medu ({corr.loc['G3', 'Medu']:+.2f}) lead early signals."],
    ],
    [28, 130, 341],
)

# =============================================================================
# PAGE 3 — PREPROCESSING, FEATURE ENGINEERING & LEAKAGE PREVENTION (PHASE 2)
# =============================================================================
section("PHASE 2 · DATA PREPARATION", "Preprocessing, Feature Engineering &amp; Leakage Controls")
p(
    "Phase 2 audited the raw 395 × 33 table before any modeling. Checks found <b>0 missing values</b>, <b>0 blank text entries</b>, "
    "<b>0 full duplicate rows</b>, <b>0 duplicate student profiles</b> (ignoring grades), and <b>0 out-of-range or invalid category values</b>. "
    "Accordingly, no imputation or record deletion was required—all 395 students were preserved."
)
p(
    "<b>Outlier &amp; Zero-Grade Decisions:</b> The 1.5 × IQR rule flagged 1 age record (22), 15 absence values (21–75, 3.8%), and "
    "13 G2 records (all equal to 0, belonging to the 38-student G3 = 0 group). All flagged values lie inside documented UCI ranges "
    "and were retained as real observations. All 38 records with G3 = 0 (9.6%) have 0 recorded absences and weaker prior grades "
    "(mean G1 7.53 vs 11.27, mean G2 4.66 vs 11.36, mean failures 0.92 vs 0.27); because withdrawal status is unrecorded, they "
    "were kept and later verified in Phase 4 ablation experiments."
)

p("Target Definition, Threshold Justification &amp; Stratified Split", "sub")
p(
    "Regression targets continuous G3 (0–20). Classification maps G3 into three risk bands anchored to the Portuguese 10/20 "
    "passing threshold: <b>High risk (0–9)</b> for failing grades, <b>Medium risk (10–13)</b> for passing with a modest margin, "
    "and <b>Low risk (14–20)</b> for strong performance (>=70%). A single 80/20 split stratified by risk level (random_state=42) "
    f"produced <b>{len(train_df)} training</b> and <b>{len(test_df)} held-out test</b> students with identical class shares "
    "(High 32.9%, Medium 41.8%, Low 25.3%)."
)

p("Row-Wise Feature Engineering (artifacts/features.py)", "sub")
eng_specs = [
    ("parent_edu", "(Medu + Fedu) / 2", "Early, Mid, Late", "Combined parental education"),
    ("alcohol_use", "(5 * Dalc + 2 * Walc) / 7", "Early, Mid, Late", "Day-weighted weekly alcohol score"),
    ("support_count", "Yes count in {schoolsup, famsup, paid}", "Early, Mid, Late", "Total support channels (0–3)"),
    ("log_absences", "ln(1 + absences)", "Early, Mid, Late", "Compresses absence skew (3.67 -> 0.56)"),
    ("grade_trend", "G2 - G1", "Late only", "Period 1 to Period 2 grade trajectory"),
]
tr_corr = train_df[[name for name, *_ in eng_specs] + ["G3"]].corr(method="spearman")["G3"]
grid(
    ["Engineered Feature", "Formula (Strictly Row-Wise)", "Stages", "Train Spearman rho (G3)", "Rationale"],
    [[name, formula, stages, f"{tr_corr[name]:+.3f}", why] for name, formula, stages, why in eng_specs],
    [85, 138, 72, 74, 130],
)

p("Encoding, Scaling, Feature Selection &amp; Scenario Feature Availability", "sub")
p(
    "Inside every scikit-learn pipeline, binary nominal columns use OneHotEncoder(drop='if_binary', handle_unknown='ignore') "
    "while multi-class nominal columns are one-hot encoded (expanding 17 nominal fields to 30 indicators) and ordinal integers are "
    "preserved. In Phase 2 5-fold training CV (Logistic Regression benchmark), <b>StandardScaler</b> outperformed MinMaxScaler and "
    "RobustScaler across all three stages (Early 0.475, Mid 0.752, Late 0.847), and <b>SelectFromModel(RandomForest, 200 trees)</b> "
    "outperformed all-features, Mutual Information (k=10, 20), and PCA (95% variance) in macro F1 (Early 0.527, Mid 0.760, Late 0.869)."
)

avail_rows = []
for stage, desc in SCENARIOS.items():
    ci = pipeline_feature_info(stage, "clf")
    ri = pipeline_feature_info(stage, "reg")
    fields = scenario_fields(stage)
    grades = ", ".join(g for g in ("G1", "G2") if g in fields) or "None"
    eng_n = sum(1 for f in ("parent_edu", "alcohol_use", "support_count", "log_absences", "grade_trend") if f in fields)
    avail_rows.append([
        stage.title(), desc, grades, eng_n, ci["inputs"], ci["encoded"], len(ci["selected"]), len(ri["selected"]),
    ])
grid(
    ["Stage", "Checkpoint", "Prior Grades", "Eng.", "Inputs", "Encoded", "Sel. Clf", "Sel. Reg"],
    avail_rows,
    [42, 165, 58, 34, 42, 52, 53, 53],
)
p(
    "<b>Leakage Prevention:</b> (1) G3 and risk_level never enter inputs or What-If edits; (2) the 80/20 split was fixed prior "
    "to fitting; (3) encoders, scalers, and Random Forest selectors fit exclusively inside training CV folds; (4) all 5 engineered "
    "features are row-wise; and (5) Early excludes G1/G2/grade_trend while Mid excludes G2/grade_trend.",
    "small",
)

# =============================================================================
# PAGE 4 — UNSUPERVISED DATA MINING (PHASE 3)
# =============================================================================
section("PHASE 3 · UNSUPERVISED DATA MINING", "Behavioral Clustering &amp; Association Rule Mining")
p("Student Behavioral Clustering (K-Means, Hierarchical, Gaussian Mixture)", "sub")
p(
    f"Phase 3 prepared a grade-free behavioral matrix of <b>{len(features_meta['cluster'])} features</b> "
    "(studytime, failures, log_absences, goout, freetime, alcohol_use, health, famrel, activities, paid, romantic) so segments "
    "reflect behavior rather than outcomes. Comparing K-Means, Agglomerative Hierarchical clustering, and Gaussian Mixture Models "
    f"across k = 2..6 selected <b>K-Means (k = 2)</b> for cluster balance and reproducibility (subsample ARI 0.857). The silhouette "
    f"score of <b>{silhouette:.3f}</b> confirms substantial overlap, so clusters describe broad tendencies rather than sharp boundaries."
)

cluster_rows = []
for i in counts.index:
    mean_g3 = data.join(clusters_df).query("cluster == @i")["G3"].mean()
    cluster_rows.append([
        f"Cluster {i}",
        "More social, less study time" if i == 0 else "More study time, less social",
        int(counts.loc[i].sum()),
        f"{profiles.loc['studytime', f'group_{i}']:.2f}",
        f"{profiles.loc['goout', f'group_{i}']:.2f}",
        f"{profiles.loc['absences', f'group_{i}']:.2f}",
        f"{mean_g3:.2f}",
        f"{shares.loc[i, 'High']:.1%}",
    ])
grid(
    ["Cluster", "Behavioral Profile", "Students", "Study", "Goout", "Absences", "Mean G3", "High Risk"],
    cluster_rows,
    [52, 128, 56, 40, 42, 54, 58, 69],
)

p("Association Rule Mining (Apriori &amp; FP-Growth)", "sub")
p(
    "Apriori and FP-Growth produced identical frequent itemsets at minimum support 0.05 on binarized behavioral and history "
    "indicators (e.g., past failures >= 1, frequent outings >= 4/5, study time code 1, high absences >= 10, high alcohol >= 2.5). "
    "Rules targeting High academic risk were ranked by lift (confidence divided by the 32.9% baseline High-risk rate). "
    "Both all-predictor and behavior-only views are exploratory associations and are exposed interactively on the Data Mining page."
)

top_rules = rules.query("view == 'all'").sort_values("lift", ascending=False).head(5)
grid(
    ["Antecedent -> Consequent (All Predictors)", "Matching Students", "Support", "Confidence", "Lift"],
    [
        [f"{r.rule.replace('_', ' ')} -> High risk", int(r.students), f"{r.support:.2%}", f"{r.confidence:.1%}", f"{r.lift:.2f}"]
        for r in top_rules.itertuples()
    ],
    [220, 82, 65, 72, 60],
)
top_beh = rules.query("view == 'behavior_only'").sort_values("lift", ascending=False).iloc[0]
p(
    f"In the behavior-only view (excluding prior failures), the strongest rule is "
    f"<b>{top_beh.rule.replace('_', ' ')} -> High risk</b> (n={int(top_beh.students)}, support {top_beh.support:.2%}, "
    f"confidence {top_beh.confidence:.1%}, lift {top_beh.lift:.2f}), confirming that past academic history carries stronger "
    "risk signal than lifestyle items alone.",
    "small",
)

# =============================================================================
# PAGE 5 — MODEL DEVELOPMENT & HYPERPARAMETER TUNING (PHASES 4 & 5 CV)
# =============================================================================
section("PHASES 4 &amp; 5 · MODEL DEVELOPMENT", "Algorithm Comparison, Experiments &amp; Hyperparameter Tuning")
p(
    "Phase 4 evaluated <b>7 classification algorithms</b> (Majority Dummy, Logistic Regression, Decision Tree, Random Forest, "
    "Gradient Boosting, RBF SVM, K-Nearest Neighbors k=11) and <b>5 regression algorithms</b> (Mean Dummy, Linear Regression, "
    "Ridge, Random Forest, Gradient Boosting) using the exact same 5 stratified folds on the 316 training records. "
    "Classification used <b>Macro F1</b> as primary criterion (tracking High-risk recall alongside); regression used <b>RMSE</b>."
)

# Phase 4 cross-scenario CV tables
clf_piv = p4_clf.pivot(index="model", columns="scenario", values="macro_f1")[["early", "mid", "late"]].sort_values("late", ascending=False)
clf_rec = p4_clf.pivot(index="model", columns="scenario", values="high_recall")[["early", "mid", "late"]]
grid(
    ["Classification Algorithm (Phase 4 · 5-Fold Training CV)", "Early F1 (Rec)", "Mid F1 (Rec)", "Late F1 (Rec)"],
    [
        [
            pretty_model(m),
            f"{clf_piv.loc[m, 'early']:.3f} ({clf_rec.loc[m, 'early']:.3f})",
            f"{clf_piv.loc[m, 'mid']:.3f} ({clf_rec.loc[m, 'mid']:.3f})",
            f"{clf_piv.loc[m, 'late']:.3f} ({clf_rec.loc[m, 'late']:.3f})",
        ]
        for m in clf_piv.index
    ],
    [205, 98, 98, 98],
)

reg_piv = p4_reg.pivot(index="model", columns="scenario", values="RMSE")[["early", "mid", "late"]].sort_values("late")
reg_r2 = p4_reg.pivot(index="model", columns="scenario", values="R2")[["early", "mid", "late"]]
grid(
    ["Regression Algorithm (Phase 4 · 5-Fold Training CV)", "Early RMSE (R2)", "Mid RMSE (R2)", "Late RMSE (R2)"],
    [
        [
            pretty_model(m),
            f"{reg_piv.loc[m, 'early']:.3f} ({reg_r2.loc[m, 'early']:.3f})",
            f"{reg_piv.loc[m, 'mid']:.3f} ({reg_r2.loc[m, 'mid']:.3f})",
            f"{reg_piv.loc[m, 'late']:.3f} ({reg_r2.loc[m, 'late']:.3f})",
        ]
        for m in reg_piv.index
    ],
    [205, 98, 98, 98],
)

p("Phase 4 Development Experiments (Training CV Only)", "sub")
p(
    "<b>1. Class Weighting:</b> Balanced class weights improved High-risk recall in 9 of 12 comparisons (largest gains: RBF SVM "
    "+0.097 Mid / +0.087 Late, Random Forest +0.095 Mid) while changing Macro F1 by -0.017 to +0.023, so class_weight was tuned "
    "in Phase 5 rather than synthesizing students via oversampling.<br/>"
    "<b>2. Zero-Grade Retention (keep_g3_zero = True):</b> Removing the 31 training G3 = 0 rows while validating on all students "
    "worsened Macro F1 (-0.005 to -0.054), High-risk recall (-0.029 to -0.221), and RMSE (+0.20 to +0.64) across every model.<br/>"
    "<b>3. Cluster Label Ablation (use_cluster_label = False):</b> Appending a fold-fitted K-Means cluster feature gave small, "
    "inconsistent shifts (Macro F1 -0.032 to +0.027; RMSE -0.063 to +0.029), so cluster labels were excluded."
)

section("PHASE 5 · TUNING &amp; EVALUATION", "Hyperparameter Tuning &amp; Held-Out Evaluation")
p("Phase 5 Grid-Search Selection &amp; Selected Hyperparameters (Training CV)", "sub")
sel_rows = []
for s in SCENARIOS:
    for kind, key, metric in [("classification", "clf", "macro_f1"), ("regression", "reg", "RMSE")]:
        m = manifest["models"][s][key]
        cv_df = p5_clf_cv if kind == "classification" else p5_reg_cv
        r = cv_df.loc[cv_df.scenario.eq(s) & cv_df.model.eq(m)].iloc[0]
        sel_rows.append([
            s.title(), kind.title(), pretty_model(m),
            f"{r[f'baseline_{metric}']:.3f} -> {r[f'tuned_{metric}']:.3f}",
            fmt_params(r["best_params"]),
        ])
grid(
    ["Stage", "Task", "Selected Model", "Training CV (Base->Tuned)", "Selected Hyperparameters"],
    sel_rows,
    [45, 74, 102, 105, 173],
)
p(
    "<b>Honest Tuning Assessment:</b> Grid search did not improve every model. Early Logistic Regression retained its starting "
    "configuration (CV Macro F1 unchanged at 0.527), and Mid Logistic Regression improved in training CV (0.760 -> 0.768) while "
    "dipping slightly on held-out Macro F1 (0.763 -> 0.753, though held-out balanced accuracy rose 0.758 -> 0.761). Conversely, "
    "tuning changed the CV winner in Early regression (Ridge -> Random Forest) and Late classification (Random Forest -> Gradient Boosting), "
    "improving both training CV and held-out scores.",
    "small",
)

p(f"Held-Out Test Performance ({len(test_df)} Students · Evaluated Once After Selection)", "sub")

grid(
    ["Stage", "Classifier", "Acc.", "Macro F1", "High Rec.", "Regressor", "MAE", "RMSE", "R2"],
    [
        [
            s.title(), pretty_model(clf_t.loc[s, "model"]),
            f"{clf_t.loc[s, 'accuracy']:.3f}", f"{clf_t.loc[s, 'macro_f1']:.3f}", f"{clf_t.loc[s, 'high_recall']:.3f}",
            pretty_model(reg_t.loc[s, "model"]),
            f"{reg_t.loc[s, 'MAE']:.3f}", f"{reg_t.loc[s, 'RMSE']:.3f}", f"{reg_t.loc[s, 'R2']:.3f}",
        ]
        for s in SCENARIOS
    ],
    [40, 86, 40, 52, 52, 86, 45, 50, 48],
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 2.2), layout="constrained")
order = list(SCENARIOS)
x = np.arange(len(order))
for ax, frame, col, ylabel in [(ax1, clf_test, "macro_f1", "Held-Out Macro F1"), (ax2, reg_test, "RMSE", "Held-Out RMSE (pts)")]:
    for variant, color, offset in [("baseline", "#9a96b3", -0.18), ("tuned", ACCENT if col == "macro_f1" else SKY, 0.18)]:
        vals = frame.query("version == @variant").set_index("scenario").loc[order, col]
        bars = ax.bar(x + offset, vals, width=0.34, color=color, label=variant.title())
        for b_rect, v in zip(bars, vals):
            ax.text(b_rect.get_x() + b_rect.get_width() / 2, v + (0.02 if col == "macro_f1" else 0.08),
                    f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax.set(xticks=x, xticklabels=[s.title() for s in order], ylabel=ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left" if col == "macro_f1" else "upper right", fontsize=8)
ax1.set_ylim(0, 1.05)
ax2.set_ylim(0, max(reg_test.RMSE) + 0.85)
figure(
    fig,
    "Figure 2. Phase 5 held-out baseline vs. tuned test scores across all three checkpoints (n = 79 test students). "
    "Higher Macro F1 and lower RMSE indicate stronger performance.",
)

p("Error Analysis &amp; Held-Out Permutation Feature Importance", "sub")
grid(
    ["Stage", "Missed High Risk (of 26)", "High Pred. Low", "False High", "MAE (G3 = 0, n=7)", "MAE (G3 > 0, n=72)", "Top Clf / Reg Feature"],
    [
        [
            s.title(),
            int(errors.loc[s, "missed_high"]),
            int(errors.loc[s, "high_predicted_low"]),
            int(errors.loc[s, "false_high"]),
            f"{errors.loc[s, 'MAE_zero']:.2f}",
            f"{errors.loc[s, 'MAE_nonzero']:.2f}",
            f"{importance.query('scenario == @s and task == \"clf\"').nlargest(1, 'importance').iloc[0].feature} / "
            f"{importance.query('scenario == @s and task == \"reg\"').nlargest(1, 'importance').iloc[0].feature}",
        ]
        for s in SCENARIOS
    ],
    [45, 76, 62, 52, 82, 84, 98],
)
p(
    "Early screening missed 18 of 26 High-risk held-out students (5 predicted Low), demonstrating that early estimates must only "
    "supplement teacher judgment. Adding G1 drops missed High-risk cases to 4 (0 predicted Low); adding G2 drops misses to 1 "
    "(96.2% High-risk recall). Zero-grade students drive disproportionate regression error across all stages (MAE 8.71 vs 2.55 in Early). "
    "Permutation importance confirms log_absences/Medu/failures lead Early models, G1 dominates Mid, and G2 dominates Late.",
    "small",
)

# =============================================================================
# PAGE 7 — FINDINGS & NINE-PAGE DEPLOYED APPLICATION
# =============================================================================
section("INSIGHTS &amp; DEPLOYMENT", "Evidence-Based Findings &amp; Deployed Web Application")
p("Five Evidence-Based, Actionable Findings", "sub")
fail_rule = rules.query("rule == 'past_failures'").iloc[0]
top_rule = rules.query("view == 'all'").nlargest(1, "lift").iloc[0]
findings_list = [
    (
        "1. Update risk screening at each grading checkpoint",
        f"Held-out Macro F1 improves from {clf_t.loc['early', 'macro_f1']:.3f} (Early) to {clf_t.loc['mid', 'macro_f1']:.3f} (Mid) "
        f"and {clf_t.loc['late', 'macro_f1']:.3f} (Late), while grade RMSE falls from {reg_t.loc['early', 'RMSE']:.3f} to "
        f"{reg_t.loc['late', 'RMSE']:.3f} points. Schools should re-score students as soon as G1 and G2 become available.",
    ),
    (
        "2. Pair Early screening with educator review and attendance checks",
        f"Because the Early classifier missed {int(errors.loc['early', 'missed_high'])} of 26 High-risk test students, "
        "early outputs should prompt supportive check-ins rather than automated academic decisions.",
    ),
    (
        "3. Prioritize proactive check-ins for students with prior failures",
        f"{fail_rule.confidence:.1%} of the {int(fail_rule.students)} students with prior failures were High risk, rising to "
        f"{top_rule.confidence:.1%} (lift {top_rule.lift:.2f}, n={int(top_rule.students)}) when combined with frequent outings.",
    ),
    (
        "4. Use behavioral cluster profiles for aggregate support planning",
        f"Cluster 0 (more social, less study time) shows {shares.loc[0, 'High']:.1%} High risk vs. {shares.loc[1, 'High']:.1%} "
        f"in Cluster 1. Given the low silhouette ({silhouette:.3f}), use cluster rates for cohort planning rather than individual labeling.",
    ),
    (
        "5. Record administrative reasons behind zero final grades",
        f"The 38 G3 = 0 records have 0 absences and substantially higher regression error (Early MAE {errors.loc['early', 'MAE_zero']:.2f} "
        f"vs {errors.loc['early', 'MAE_nonzero']:.2f}). Logging exam absence or withdrawal separately enables cleaner modeling.",
    ),
]
for title, detail in findings_list:
    p(f"<b>{title}:</b> {detail}")

p("Publicly Deployed Nine-Page Streamlit Application", "sub")
p(
    "The live application is hosted on Streamlit Community Cloud at "
    '<link href="https://aie323-team24-student-performance.streamlit.app/" color="#5b3fa6">'
    "aie323-team24-student-performance.streamlit.app</link>, automatically synced with "
    '<link href="https://github.com/mmomo55555/aie323-team24-student-performance" color="#5b3fa6">'
    "github.com/mmomo55555/aie323-team24-student-performance</link> (branch main). "
    "All six Phase 5 Joblib pipelines and saved artifacts load with caching—no models are retrained at startup, and inference "
    "validates inputs and recomputes engineered features identically to training."
)

grid(
    ["#", "Dashboard Page", "Core Functionality & Grounded Artifacts"],
    [
        ["1", "Overview", "Cohort KPIs, G3 & risk distributions, expandable findings & Phase 5 limitations."],
        ["2", "Exploratory Data Analysis", "All 10 interactive Plotly charts reproducing Phase 1 EDA + 33-column schema & summary."],
        ["3", "Preprocessing & Feature Eng.", "Phase 2 audit, IQR outliers, log-absence toggle, 80/20 split, formulas, pipeline funnel & leakage controls."],
        ["4", "Student Prediction", "Existing student or manual entry across Early/Mid/Late running the real Phase 5 pipelines."],
        ["5", "What-If Analysis (Bonus)", "Stage-bounded sliders/controls, real-time feature recomputation, grade/probability comparison & reset."],
        ["6", "Data Mining", "Phase 3 K-Means cluster mix, profile means, silhouette score & Apriori/FP-Growth rules."],
        ["7", "Model Development", "All 7 classifiers & 5 regressors in 5-fold CV, Phase 4 experiments, Phase 5 tuning & selection basis."],
        ["8", "Model Evaluation", "Held-out baseline vs. tuned comparisons, confusion matrices, actual-vs-predicted & permutation importance."],
        ["9", "Project Assistant (Bonus)", "Gemini evidence-ID selection with local verified fallback and live local model inference."],
    ],
    [22, 134, 343],
)

# =============================================================================
# PAGE 8 — DEPLOYED APPLICATION SCREENSHOTS
# =============================================================================
section("LIVE APPLICATION SHOWCASE", "Deployed Dashboard Screenshots")
p(
    "Screenshots captured directly from the live nine-page Streamlit application "
    '(<link href="https://aie323-team24-student-performance.streamlit.app/" color="#5b3fa6">'
    "aie323-team24-student-performance.streamlit.app</link>), illustrating the consistent dark-violet interface, "
    "interactive Plotly visualizations, real-time What-If simulation, and grounded Gemini evidence selection."
)

shots_dir = OUT / "screenshots"
shot_specs = [
    (shots_dir / "01_overview.png", "A. Overview — Cohort KPIs, G3 & Risk Distributions"),
    (shots_dir / "02_eda.png", "B. Exploratory Data Analysis — 10 Interactive Phase 1 Charts"),
    (shots_dir / "03_what_if.png", "C. What-If Analysis (Late) — Student 0 G2: 6 -> 11 (6.05 -> 11.02)"),
    (shots_dir / "04_assistant.png", "D. Project Assistant — Live Gemini Evidence Selection & Citations"),
]
shot_rows = []
for row_i in range(0, 4, 2):
    img_row = []
    cap_row = []
    for img_path, cap in shot_specs[row_i : row_i + 2]:
        iw, ih = ImageReader(str(img_path)).getSize()
        w_pt = 242
        img_row.append(Image(str(img_path), width=w_pt, height=w_pt * ih / iw))
        cap_row.append(Paragraph(escape(cap), styles["small"]))
    shot_rows.extend([img_row, cap_row])

shot_grid = Table(shot_rows, colWidths=[250, 249], hAlign="LEFT")
shot_grid.setStyle(TableStyle([
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("LEFTPADDING", (0, 0), (-1, -1), 3),
    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ("TOPPADDING", (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
]))
story.extend([shot_grid, Spacer(1, 6)])
p(
    "All nine pages—including Preprocessing &amp; Feature Engineering, Student Prediction, Data Mining, Model Development, "
    "and Model Evaluation—are demonstrated end-to-end in the accompanying 4m36s screen-recorded demo video "
    "(report/AIE323_Team24_Recorded_Demo.mp4).",
    "small",
)

# =============================================================================
# PAGE 9 — BONUS VERIFICATION (ASSISTANT & WHAT-IF ANALYSIS)
# =============================================================================
section("BONUS TASKS · VERIFICATION", "Smart Data Mining Assistant &amp; What-If Analysis")
p("Bonus Task 1 — Smart Data Mining Assistant (Verified Evidence)", "sub")
p(
    "The assistant connects natural-language questions to a verified project evidence catalog (built from the saved CSV/JSON "
    "artifacts) and local pipeline inference. When GEMINI_API_KEY is configured, Gemini selects matching evidence IDs and Python "
    "validates and renders the exact grounded figures with citations; local evidence mode handles missing credentials or HTTP 429 "
    "rate limits without fabricating answers."
)

grid(
    ["Verified Assistant Question", "Grounded Output & Citations (Checked in verify_project.py)"],
    [
        [
            item["question"],
            item["text"].replace("**", "").replace("*", "").replace("\n\n", "  |  "),
        ]
        for item in evidence["assistant"]
    ],
    [164, 335],
)

p("Bonus Task 2 — Interactive What-If Analysis (Three Verified Scenarios on Student 0)", "sub")
grid(
    ["Scenario & Input Change", "Before (Grade / Risk / P(High))", "After (Grade / Risk / P(High))", "Grade Delta"],
    [
        [
            f"{item['scenario'].title()}: {item['title']} ({item['field']} {item['old']} -> {item['new']})",
            f"{item['before']['grade']:.2f} / {item['before']['risk']} / {item['before']['probabilities'].get('High', 0):.1%}",
            f"{item['after']['grade']:.2f} / {item['after']['risk']} / {item['after']['probabilities'].get('High', 0):.1%}",
            f"{item['delta']:+.2f} pts",
        ]
        for item in evidence["what_if"]
    ],
    [186, 126, 126, 61],
)
p(
    "All dependent features (such as log_absences and grade_trend) are recomputed before running the real Phase 5 pipelines. "
    "What-If deltas reflect model response to hypothetical inputs and do not establish causal intervention effects.",
    "small",
)

# =============================================================================
# PAGE 9 — CRITICAL REFLECTION, LIMITATIONS, FUTURE WORK & REFERENCES
# =============================================================================
section("CRITICAL REFLECTION", "Limitations, Prioritized Future Work &amp; Conclusion")
p("Mandatory Limitations &amp; Prioritized Future Improvement Plan", "sub")
grid(
    ["Priority & Concrete Limitation", "Technical Change & Expected Benefit", "Validation Metric / Experiment"],
    [
        [
            "1. Checkpoint timing: Historical absence totals may include post-checkpoint events in Early/Mid.",
            "Log timestamped attendance snapshots at each grading cutoff and retrain/evaluate strictly on time-aligned features for realistic early screening.",
            "Prospective checkpoint replay comparing Macro F1, High-risk recall, and RMSE.",
        ],
        [
            "2. External generalization: Small cohort (n=395) from two schools and one 79-student holdout.",
            "Collect subsequent cohorts and external schools; hold out an entire cohort/school for out-of-domain validation.",
            "Site/cohort-specific Macro F1, High-risk recall, RMSE, and bootstrap confidence intervals.",
        ],
        [
            "3. Early missed cases & probability calibration: Early recall is 0.308 and probabilities are uncalibrated.",
            "Evaluate subgroup recall/false alarms and fit training-fold probability calibration (isotonic/Platt) with workload-constrained thresholds.",
            "Brier score, reliability diagrams, and subgroup recall/FPR on an independent test split.",
        ],
        [
            "4. Ambiguous zero grades: Source data does not distinguish low exam scores from withdrawals.",
            "Capture assessment-completion/dropout labels and evaluate a two-stage pipeline (completion classifier + conditional grade regressor).",
            "PR-AUC for completion status plus separate zero vs. nonzero G3 MAE on external data.",
        ],
    ],
    [136, 198, 165],
)

p("Conclusion &amp; References", "sub")
p(
    f"Period grades provide the decisive predictive leap (Late held-out Macro F1 {clf_t.loc['late', 'macro_f1']:.3f}, "
    f"RMSE {reg_t.loc['late', 'RMSE']:.3f}, High-risk recall {clf_t.loc['late', 'high_recall']:.3f}), whereas Early models "
    "serve best as low-stakes prompts alongside teacher judgment. All nine dashboard pages, six exported pipelines, and both "
    "bonus modules are verified locally and publicly live.",
)
p(
    '1. Cortez, P. (2008). Student Performance, UCI Machine Learning Repository. '
    '<link href="https://doi.org/10.24432/C5TG7T" color="#5b3fa6">doi:10.24432/C5TG7T</link> (CC BY 4.0).  '
    "2. Cortez, P., &amp; Silva, A. M. G. (2008). Using Data Mining to Predict Secondary School Student Performance, FUBUTEC.  "
    "3. AIU AIE323 Final Project &amp; Bonus Guidelines.  "
    "4. Team 24 Notebooks (Phases 1–5), artifacts, phase5_results, and report/verification.json.",
    "small",
)

# Delete existing PDF cleanly before rebuilding so no stale artifact remains
if PDF_PATH.exists():
    PDF_PATH.unlink()

doc = SimpleDocTemplate(
    str(PDF_PATH),
    pagesize=A4,
    leftMargin=48,
    rightMargin=48,
    topMargin=44,
    bottomMargin=54,
    title="AIE323 Team 24 — Student Academic Performance & Risk Analysis (Final Report)",
    author="AIE323 Team 24",
)
doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
print(f"Built {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")
