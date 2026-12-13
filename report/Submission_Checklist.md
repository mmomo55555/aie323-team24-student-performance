# Team 24 Submission Checklist

| Official criterion | Marks | Evidence and completion status |
| --- | ---: | --- |
| Data Understanding & EDA | 4 | Phase 1 documents the UCI source, 33 attributes, types, and targets with 10 interpreted visualizations. All 10 visualizations are reproduced interactively on the dedicated **Exploratory Data Analysis** page. |
| Preprocessing & Feature Engineering | 4 | Phase 2 audits missing values (0), duplicates (0), valid ranges (0 invalid), IQR outliers, and zero grades (38), defines targets, compares scaling/selection, and persists the stratified 80/20 split. All decisions and pipeline dimensions are exposed on **Preprocessing & Feature Engineering**. App inputs match training features for all 395 rows. |
| Data Mining Algorithms & Implementation | 6 | Phases 3–4 compare 7 classifiers, 5 regressors, and dummy baselines, run class-weight / zero-grade / cluster ablation tests, and export K-Means clusters and Apriori/FP-Growth rules. Exposed on **Data Mining** and **Model Development**. |
| Evaluation, Tuning & Interpretation | 4 | Executed Phase 5 includes 5-fold training CV, grid search, held-out evaluation on 79 untouched records, confusion matrices, error analysis, and permutation importance. All 6 exported pipelines reproduce held-out predictions (`verify_project.py`). |
| Deployment & Functioning Application | 6 | All 9 Streamlit pages passed automated (`verify_project.py`) and live browser checks both locally (`localhost:8501`) and publicly at https://aie323-team24-student-performance.streamlit.app/. |
| Limitations & Future Improvement Plan | 2 | The updated PDF report (`report/AIE323_Team24_Final_Report.pdf`) and Overview page detail 4 prioritized limitations (checkpoint attendance timing, external cohort generalization, early recall/calibration, zero-grade ambiguity) with concrete implementation and validation plans. |
| Report, Repository & Documentation | 1 | Clean GitHub repository (https://github.com/mmomo55555/aie323-team24-student-performance) with original/executed notebooks, pinned `requirements.txt`, updated `README.md`, `PROJECT_CONTEXT.md`, updated 9-page Final Report PDF, updated 9-page Recorded Demo MP4, and `Demo_Script.md`. |
| Individual Understanding & Discussion | 3 | Notebooks, updated report, demo script, and live 9-page dashboard give all six Team 24 members full evidence for discussion. |
| Bonus: Smart Data Mining Assistant | 1.5 | Grounded Gemini evidence-ID selection with deterministic local fallback and local pipeline inference. 5 verified questions (4 evidence + 1 live Student 0 prediction) plus mocked Gemini & HTTP 429 fallback verified in `verify_project.py`. |
| Bonus: What-If Analysis | 1.5 | Stage-bounded interactive controls, real-time feature recomputation (`log_absences`, `grade_trend`, etc.), real pipeline inference, grade & probability comparisons, reset, and non-causal disclaimer. 3 verified scenarios documented in `verification.json` and the report. |
| Bonus: Testing, Interpretation & Deployment | 2 | Both bonus features are integrated in the live public Streamlit deployment, covered in the updated Final Report and Recorded Demo video, and verified in `report/verification.json`. |

## Reproduction & Verification Record

- **Repository:** https://github.com/mmomo55555/aie323-team24-student-performance (`main`)
- **Public Deployment:** https://aie323-team24-student-performance.streamlit.app/
- **Automated Verification:** `.venv\Scripts\python.exe verify_project.py` passes with exit code 0 across all 9 Streamlit pages, 6 fitted pipelines (237 held-out classification + 237 regression predictions), 395-row feature parity, input validation, 3 What-If scenarios, and 5 assistant checks.
- **Report Rebuild:** `.venv\Scripts\python.exe report\build_report.py` regenerates `report/AIE323_Team24_Final_Report.pdf` directly from project artifacts.
