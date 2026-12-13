# Running Application Demonstration (9-Page Dashboard)

Target duration: ~4 minutes 15 seconds (within the 3–5 minute rubric requirement). Open the live dashboard (`https://aie323-team24-student-performance.streamlit.app/` or local `http://localhost:8501`) with the sidebar visible, walking through all nine pages in order and using dataset Student 0 for live inference and What-If demonstrations.

## Scene 1 · Overview

Show the four cohort metrics, the final grade distribution, and observed risk categories.

> Welcome to Team 24's Student Academic Performance and Risk Analysis dashboard for AIE323 Data Mining. Using 395 mathematics records from two Portuguese secondary schools, the cohort averages 10.42 out of 20, with 130 students, or 32.9 percent, in the High-risk category. Notice the 38 zero final grades, which we retained because the source file does not confirm whether they reflect exam scores or withdrawals.

## Scene 2 · Exploratory Data Analysis

Open **Exploratory Data Analysis** and scroll across the four sections showing the 10 interactive Phase 1 Plotly visualizations.

> The Exploratory Data Analysis page interactively reproduces all ten visualizations from our Phase 1 notebook across four sections: Academic Performance, Behavioral Factors, Demographic Analysis, and Correlation Analysis. Past class failures show a sharp drop in median final grade, absences are strongly right-skewed up to 75, and the Spearman heatmap confirms G2 and G1 correlate most strongly with G3 at 0.96 and 0.88.

## Scene 3 · Preprocessing & Feature Engineering

Open **Preprocessing & Feature Engineering**, toggle **Log-transformed absences**, and scroll to the pipeline funnel and Early, Mid, Late feature availability table.

> Preprocessing and Feature Engineering documents our Phase 2 audit. The raw dataset had zero missing values, zero duplicates, and zero invalid ranges, so all 395 records were kept. Applying log1p compresses absence skewness from 3.67 to 0.56. We defined three risk bands around the 10-out-of-20 passing threshold, locked a stratified 80-to-20 split of 316 training and 79 test rows, engineered five strictly row-wise features, and prevented leakage by fitting scaling and Random Forest selection inside training folds only.

## Scene 4 · Student Prediction

Open **Student Prediction**, select **Late**, keep **Student 0**, and click **Run prediction**.

> On Student Prediction, choosing the Late checkpoint for Student 0 runs our exported scikit-learn pipelines directly. The Gradient Boosting regressor predicts 6.05 out of 20, and the Gradient Boosting classifier predicts High risk with full class probabilities below. Early and Mid checkpoints remain available earlier in the year with fewer prior grades, and every prediction is framed as decision support rather than a definitive judgment.

## Scene 5 · What-If Analysis (Early)

Open **What-If Analysis** on **Early** with **Student 0**, change **Weekly study time** from **2–5 hours** to **5–10 hours**, then show the updated comparison.

> For our first bonus feature, What-If Analysis lets users modify stage-available inputs and recompute dependent features in real time. In Early, raising weekly study time from two to five hours to five to ten hours moves the predicted grade from 10.64 to 10.68, lowers High-risk probability from 23.6 to 19.6 percent, and keeps the Low-risk label.

## Scene 6 · What-If Analysis (Mid)

Switch **Prediction scenario** to **Mid**, reduce **Recorded absences** from **6** to **2**, and show the updated metrics and probabilities.

> In the Mid scenario, reducing recorded absences from six to two recomputes log absences automatically. The predicted grade stays at 6.66 out of 20, while the Logistic Regression classifier updates the High-risk probability from 91.3 to 92.6 percent.

## Scene 7 · What-If Analysis (Late)

Switch **Prediction scenario** to **Late**, raise **Second-period grade (G2)** from **6** to **11**, and show the new grade and risk transition.

> Finally, in Late, raising G2 from six to eleven automatically updates the engineered grade trend. The predicted final grade jumps from 6.05 to 11.02, and predicted risk moves from High to Medium as High-risk probability drops from 90.8 to 14 percent. As noted on screen, these are hypothetical model responses, not causal intervention effects.

## Scene 8 · Data Mining

Open **Data Mining**, show **Student clusters**, then switch to the **Association rules** tab.

> On Data Mining, Phase 3 K-Means clustering groups students on eleven behavioral features without grades. Cluster zero shows 45.8 percent High risk versus 25.7 percent in Cluster one, though the 0.149 silhouette score shows substantial overlap. Under Association Rules, Apriori and FP-Growth highlight frequent outings combined with past failures as the highest-lift High-risk pattern, with 72.5 percent confidence and lift 2.20.

## Scene 9 · Model Development

Open **Model Development**, switch scenario to **Late**, briefly view **Classification**, **Regression**, and scroll to the **Phase 5 tuning** and **Final Model Selection** summary.

> Model Development explains how our six final models were chosen. Across 5-fold training cross-validation, we compared seven classifiers and five regressors including dummy baselines, tested balanced class weights, verified keeping zero-grade records, and excluded cluster labels. Phase 5 grid search did not improve every model—Early Logistic Regression kept its default settings—while tuning improved Early regression and Late classification.

## Scene 10 · Model Evaluation

Open **Model Evaluation**, show **Held-out test** charts, then switch to **Errors & feature importance**.

> Model Evaluation separates final held-out testing on the untouched 79 students. From Early to Late, Macro F1 rises from 0.487 to 0.825, and RMSE drops from 4.152 to 1.512 grade points. In diagnostics, Early missed 18 of 26 High-risk students whereas Late missed just one, and permutation importance confirms G1 and G2 dominate Mid and Late predictions.

## Scene 11 · Project Assistant & Closing

Open **Project Assistant**, ask the first three verified questions in turn, then close on the verified outputs and citations.

> Our second bonus feature is the grounded Project Assistant. Asking about risk counts returns 130 High, 165 Medium, and 100 Low risk with its Phase 2 source citation. Asking about clusters reports 45.8 versus 25.7 percent High risk, and asking for the best scenario cites Late at 0.825 Macro F1 and 1.512 RMSE. Gemini selects verified evidence IDs when configured, while local fallback and direct pipeline inference keep every answer grounded. Thank you for watching Team 24's demonstration.
