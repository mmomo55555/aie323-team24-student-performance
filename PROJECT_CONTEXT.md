# Project Handover Context

**Status:** Nine-page Streamlit application implemented and locally verified (automated suite + browser inspection). Ready for / updated on GitHub `main` (`https://github.com/mmomo55555/aie323-team24-student-performance`) feeding Streamlit Community Cloud (`https://aie323-team24-student-performance.streamlit.app/`).

## Objective and Scope

- **University / Course / Team:** Alamein International University · AIE323 Data Mining · Team 24 · Guided Project 3 (Student Academic Performance & Risk Analysis, 30 marks + 5 bonus marks).
- **Dataset:** UCI Student Performance — Mathematics (`student-mat.csv`, 395 student records, 33 original attributes, 0–20 final grade `G3`).
- **Tasks:** Predict final mathematics grade (`G3`) and academic risk (`High` 0–9, `Medium` 10–13, `Low` 14–20) across three temporal checkpoints (`Early`, `Mid`, `Late`), plus expose full academic Data Mining workflow (EDA, preprocessing & feature engineering, clustering, association rules, model development, held-out evaluation) and bonus features (grounded AI Assistant and interactive What-If Analysis).

## Current Application (9 Independent Pages)

Sidebar navigation order controlled by `PAGES` in [app.py](app.py):

1. **Overview** (`overview`) — Cohort KPIs, final grade and risk distributions, expandable failures/period-grade comparisons, evidence-based findings, and limitations/future work.
2. **Exploratory Data Analysis** (`eda_page`) — Interactive Plotly reproduction of all 10 Phase 1 EDA visualizations organized into Academic Performance (4 charts), Behavioral Factors (3 charts), Demographic Analysis (2 charts), and Correlation Analysis (1 full-width Spearman heatmap), plus expandable 33-column schema & descriptive statistics and evidence-based interpretations below every chart.
3. **Preprocessing & Feature Engineering** (`preprocessing_page`) — Phase 2 data quality audit (0 missing, 0 blanks, 0 duplicates, 0 invalid values), attribute types, 1.5× IQR outlier audit, `absences` vs `log_absences` skew comparison, `G3 = 0` retention analysis (38 records), risk thresholds (10/20 pass boundary), stratified 80/20 split (316 train / 79 test), 5 row-wise engineered features & formulas with training-set Spearman correlations, encoding/scaling/selection comparisons, live pipeline feature-count funnel, Early/Mid/Late feature availability table, and leakage safeguards.
4. **Student Prediction** (`predict_page`) — Existing student or manual entry across Early/Mid/Late using the six fitted Phase 5 pipelines, displaying predicted grade, risk badge, class probabilities, stage metadata, and held-out metrics.
5. **What-If Analysis** (`what_if`) — Interactive profile simulator with stage-bounded controls, real-time feature recomputation, grade & probability comparisons, reset button, and explicit non-causality notice.
6. **Data Mining** (`mining`) — Saved Phase 3 K-Means (`k = 2`) behavior clusters, within-cluster risk mix, profile means, silhouette score (`0.149`), and exported association rules (`All predictors` / `Behavior only`) with support, confidence, and lift.
7. **Model Development** (`model_development_page`) — Scenario selector, Phase 4 5-fold training-CV comparisons across all 7 classifiers and 5 regressors (including dummy baselines) with algorithm reference tables, Phase 4 development experiments (class weighting, `G3 = 0` retention, cluster-label ablation), Phase 4 shortlist rationale, Phase 5 grid-search tuning comparisons and search spaces, and final 6-model selection summary explicitly separating training CV from held-out test performance and documenting where tuning did not improve a model.
8. **Model Evaluation** (`model_evaluation`) — Unchanged held-out evaluation view: selected models, fitted estimator parameters, baseline vs. tuned held-out scores, training CV tables, confusion matrices, actual vs. predicted grades, error analysis, and permutation feature importance.
9. **Project Assistant** (`assistant_page`) — Grounded natural-language assistant using Gemini evidence-ID selection with local verified fallback and direct local pipeline inference for student/stage prediction prompts.

## Important Files & Reusable Functions

| Path | Responsibility |
| --- | --- |
| [app.py](app.py) | Streamlit entry point, `PAGES` dispatch, shared helpers (`heading()`, `chart()`, `table()`, `feature_label()`, `grid_parameters()`, `tuned_test_row()`, `model_context()`, `profile_editor()`, `eda_group_box()`), and all 9 page renderers. |
| [utils.py](utils.py) | Cached readers (`read_csv()`, `read_json()`, `raw_students()`, `students()`), schema/validation (`scenario_fields()`, `raw_fields()`, `profile_for()`, `model_input()`), inference (`load_model()`, `predict()`), pipeline inspection (`pipeline_feature_info()`), clustering stats (`cluster_risk()`, `cluster_silhouette()`), and display formatting (`pretty_model()`). |
| [assistant.py](assistant.py) | Verified evidence catalog (`evidence_catalog()`), Gemini structured selection (`selection_from_gemini()`), and routing/fallback (`answer_question()`). |
| [.streamlit/config.toml](.streamlit/config.toml) & [.streamlit/dashboard.css](.streamlit/dashboard.css) | Dark purple theme (`#101018` / `#1b1b29` / `#b197ff`), KPI cards, sidebar active state, and responsive 2-column mobile metric grids. |
| [verify_project.py](verify_project.py) | Reproducible integration suite checking model parity on all 79 held-out records, feature parity on all 395 records, input validation, 3 What-If scenarios, 5 assistant questions + mock Gemini/429 fallback, and all 9 Streamlit pages via `AppTest`. |

## Data, Artifacts & Models (Sources of Truth)

- **Raw data:** `student-mat.csv` (395 × 33, semicolon-delimited).
- **Phase 2–4 artifacts (`artifacts/`):** `student_features.csv` (395 × 39 + `row_id`), `split.json` (316 train / 79 test), `features.json`, `features.py`, `shortlist.json`, `phase4_clf_results.csv`, `phase4_reg_results.csv`, `phase4_weight_results.csv`, `phase4_g3_zero.csv`, `phase4_cluster_test.csv`, `cluster_features.csv`, `cluster_info.json`, `cluster_profiles.csv`, `student_clusters.csv`, `association_rules.csv`. (Older `.joblib` files in `artifacts/` require scikit-learn 1.9.1 and are not loaded by the app.)
- **Phase 5 models & results (`phase5_results/`):** `manifest.json`, six fitted scikit-learn 1.8.0 pipelines (`{early,mid,late}_{clf,reg}.joblib`), `classification_cv.csv`, `regression_cv.csv`, `classification_test.csv`, `regression_test.csv`, `test_predictions.csv`, `error_analysis.csv`, `feature_importance.csv`, `summary.md`.
- **Selected production models & held-out scores:**
  - Early: Logistic Regression (Macro F1 `0.487`) · Random Forest (RMSE `4.152`)
  - Mid: Logistic Regression (Macro F1 `0.753`) · Gradient Boosting (RMSE `2.357`)
  - Late: Gradient Boosting (Macro F1 `0.825`) · Gradient Boosting (RMSE `1.512`)
- **Notebooks (`notebooks/`):** Preserved unmodified (`Phase_1_EDA_Required_Only.ipynb` through `Phase_5_Evaluation_and_Tuning.ipynb` + `Phase_5_Executed.ipynb`).

## Dependencies & Run Commands

- Python 3.12 with pinned [requirements.txt](requirements.txt) (`streamlit==1.68.0`, `plotly==7.2.0`, `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.8.0`, `joblib==1.6.0`, `requests==2.34.2`, `python-dotenv==1.2.1`).
- Windows workspace interpreter: `.venv\Scripts\python.exe`.
- Install: `.venv\Scripts\python.exe -m pip install -r requirements.txt`
- Run locally: `.venv\Scripts\python.exe -m streamlit run app.py` → `http://localhost:8501`
- Run verification: `.venv\Scripts\python.exe verify_project.py`
- Optional Gemini configuration: set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`) via process environment, Streamlit Cloud Secrets, or ignored local `.env` (see `.env.example`). Never commit secrets.

## Key Implementation Decisions

- **No retraining or preprocessing at startup:** All six Phase 5 pipelines and Phase 2–5 CSV/JSON artifacts are read with `@lru_cache`; live dataset summaries are computed directly from `student-mat.csv` and `artifacts/student_features.csv`.
- **Pipeline introspection:** Encoded column counts (`47`, `48`, `50`), selected feature counts (`16/15/9` clf, `13/4/3` reg), and selected feature names are read directly from the fitted Phase 5 pipelines via `utils.pipeline_feature_info()` rather than hardcoded.
- **Faithful Phase 1–5 evidence:** All 10 EDA charts replicate Phase 1 directly; Phase 2 scaler and feature-selection CV benchmark tables record the exact Phase 2 training-CV outputs (not saved to CSV in Phase 2); Model Development clearly separates training CV from held-out test metrics and notes that tuning did not improve Early classification (kept starting config) or Mid classification held-out Macro F1 (`0.763 → 0.753`).
- **Backward compatibility:** Existing `PAGES` keys for the original 6 pages and all existing page implementations remain intact.

## Verification, Git & Remaining Notes

- **Automated tests:** `.venv\Scripts\python.exe verify_project.py` passed with exit code 0 across all 9 pages, 6 fitted pipelines, 395-row feature parity, 3 What-If scenarios, and 5 assistant questions (including mocked Gemini + HTTP 429 fallback).
- **Live local browser verification:** Inspected `http://localhost:8501` across all 9 sidebar pages, confirming zero runtime/console errors, all 10 EDA Plotly charts, interactive toggles/scenario selectors, and dark purple theme consistency after resolving KPI/legend/table layout polish items.
- **Remaining caveats:** Long hyperparameter strings and free-text descriptions inside dense tables remain horizontally scrollable within Streamlit's dataframe container by design. Live Gemini API calls require `GEMINI_API_KEY` configured in `.env` or Streamlit Cloud Secrets (verified locally via mocked responses and local fallback mode).
