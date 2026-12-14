# Student Academic Performance & Risk Analysis

**Alamein International University · AIE323 Data Mining · Project 3 · Team 24**

Interactive Data Mining web application analyzing the [UCI Student Performance Mathematics cohort](https://doi.org/10.24432/C5TG7T) (395 student records from two Portuguese secondary schools, CC BY 4.0) to predict final mathematics grades (`G3`, 0–20) and academic risk categories (`High` 0–9, `Medium` 10–13, `Low` 14–20) across three checkpoints (**Early**, **Mid**, and **Late**).

- **Live Public Application:** https://aie323-team24-student-performance.streamlit.app/
- **Repository:** https://github.com/mmomo55555/aie323-team24-student-performance

## Repository Structure

```text
├── app.py                     # Nine-page Streamlit dashboard entry point
├── utils.py                   # Artifact loading, input validation, and inference helpers
├── assistant.py               # Grounded AI Assistant (Gemini evidence selection + local fallback)
├── verify_project.py          # Automated verification suite (models, parity, UI, bonus features)
├── student-mat.csv            # Original UCI Mathematics dataset (395 × 33)
├── requirements.txt           # Pinned Python 3.12 runtime dependencies
├── .streamlit/                # Dark-violet Streamlit theme and CSS styling
├── notebooks/                 # Original Phases 1–5 notebooks + executed Phase 5 copy
├── artifacts/                 # Saved Phase 2–4 preprocessing, clustering, rules, and CV outputs
├── phase5_results/            # Six trained scikit-learn 1.8.0 pipelines and held-out evaluations
└── report/                    # Final PDF report, presentation slides, and verification record
```

## Dashboard Pages

| Page | Purpose |
| --- | --- |
| **Overview** | Cohort statistics, final grade and risk distributions, evidence-based findings, and limitations. |
| **Exploratory Data Analysis** | All 10 interactive Plotly visualizations reproducing Phase 1 EDA across academic, behavioral, demographic, and correlation sections. |
| **Preprocessing & Feature Engineering** | Phase 2 data quality audit, IQR outliers, raw vs. log-absences toggle, risk thresholds, stratified 80/20 split, engineered feature formulas, pipeline dimensionality, and leakage boundaries. |
| **Student Prediction** | Real inference for an existing student or manual profile across Early, Mid, and Late checkpoints. |
| **What-If Analysis** | Interactive stage-bounded profile editor comparing original vs. modified grade and risk predictions in real time (non-causal). |
| **Data Mining** | Phase 3 K-Means (`k = 2`) behavior cluster profiles and Apriori/FP-Growth High-risk association rules. |
| **Model Development** | Phase 4 5-fold training-CV comparisons across all 7 classifiers and 5 regressors (including dummy baselines), development experiments, and Phase 5 grid-search selection. |
| **Model Evaluation** | Held-out 79-student performance, baseline vs. tuned comparisons, confusion matrices, actual vs. predicted grades, error analysis, and permutation feature importance. |
| **Project Assistant** | Grounded natural-language assistant using Gemini evidence-ID selection with deterministic local fallback and local model inference. |

Early excludes `G1` and `G2`; Mid adds `G1`; Late adds `G1`, `G2`, and `grade_trend`. `G3` and `risk_level` are excluded from all inputs. Estimates support educator review and are not definitive judgments. Historical cumulative `absences` are not timestamped by checkpoint, which is documented as a limitation.

## Run Locally

Install Python 3.12 and run from the repository root:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python`. Open `http://localhost:8501`. The six exported Phase 5 pipelines load on demand from `phase5_results/` without retraining at startup.

## Optional Gemini Configuration

Copy [`.env.example`](.env.example) to `.env` (gitignored) and set `GEMINI_API_KEY` (or configure it in Streamlit Community Cloud **Secrets**). `GEMINI_MODEL` is optional. Without a key, or on API rate limits, the assistant falls back cleanly to verified local project evidence.

## Verification & Deliverables

Run the automated test suite from the repository root:

```powershell
.venv\Scripts\python.exe verify_project.py
```

Academic submission deliverables included in `report/`:
- [AIE323_Team24_Final_Report.pdf](report/AIE323_Team24_Final_Report.pdf) — Complete 13-page final report covering all 14 structured sections, 10 numbered EDA charts, bonus verification, live screenshots, limitations, and future work.
- [AIE323_Team24_Presentation.pptx](report/AIE323_Team24_Presentation.pptx) — Final presentation deck.
- [AIE323_Team24_Recorded_Demo_Silent.mp4](report/AIE323_Team24_Recorded_Demo_Silent.mp4) — Silent 3m 40s HD screen recording demonstrating all 9 pages of the running Streamlit application (no audio track).
- [verification.json](report/verification.json) — Reproducible verification output for models, What-If scenarios, and assistant checks.
