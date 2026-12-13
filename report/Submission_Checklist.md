# Team 24 submission checklist

| Official criterion | Marks | Evidence and completion status |
| --- | ---: | --- |
| Data Understanding & EDA | 4 | Phase 1 documents the source, variables and targets. It contains ten saved visualization outputs with written interpretations. The overview reuses selected findings. |
| Preprocessing & Feature Engineering | 4 | Phase 2 audits missing values, duplicates, valid ranges and outliers, defines the targets, compares scaling and feature selection, and persists the split. App inputs reproduced the training feature values for all 395 records in each scenario. |
| Data Mining Algorithms & Implementation | 6 | Phases 3–4 compare classification, regression and baselines, investigate feature selection and groups, and retain Apriori and FP-Growth rules. The report explains the grade thresholds. |
| Evaluation, Tuning & Interpretation | 4 | Executed Phase 5 includes training cross-validation, grid tuning, holdout results, comparisons, error analysis and permutation importance. All six exports reproduce the holdout predictions. |
| Deployment & Functioning Application | 6 | Local server and all five Streamlit sections passed verification. Public publication and signed-out verification are pending account access. Deployment steps are in the README. |
| Limitations & Future Improvement Plan | 2 | The PDF report and deck cover time alignment, independent cohorts, probability calibration, and zero-grade status. The report gives a validation experiment for each. |
| Report, Repository & Documentation | 1 | GitHub-ready local repository with original and executed notebooks, reproducible dependencies, final report, presentation, demo material, and submission archive. Remote publication is pending. |
| Individual Understanding & Discussion | 3 | The notebooks, deck, demo script and report give the team the evidence for discussion. This criterion is assessed individually by the course staff. |
| Bonus Smart Data Mining Assistant | 1.5 | Gemini evidence selection and deterministic fallback are integrated. Four project evidence answers and one local pipeline prediction were checked. API response handling and quota fallback were simulated. Live Gemini verification is pending credentials. |
| Bonus What-If Analysis | 1.5 | Live profile editing, transformations, inference, comparison, and reset are integrated. Three real model comparisons are in the verification record. |
| Bonus testing, interpretation and deployment integration | 2 | Both features are part of the local app and the demo. Local verification is complete. Public deployment and live Gemini verification remain pending. |

## Reproduction record

The cumulative archive was `artifacts.zip`. The original notebooks were preserved. The executed Phase 5 copy fixes the archive lookup and uses Python 3.12 with scikit-learn 1.8.0. The older serialized pipelines loaded in a separate scikit-learn 1.9.1 environment and reproduced all saved K-means labels.

The held-out split contains 79 rows. Three scenarios produced 237 matching regression values and 237 matching classification labels. The verification checked exact scenario features, presence and validity of probabilities, leakage exclusions, invalid inputs, both profile entry paths, and simulator reset.

See [verification.json](verification.json) for the actual assistant messages, source references, and before/after values and probabilities. Simulated Gemini HTTP tests covered successful evidence IDs and rate-limit handling. The signed-out public URL and live Gemini checks remain open.
