# Running application demonstration

Allow about four minutes. Open the app in a browser at its local or verified public URL. Keep the sidebar visible and use dataset row 0 throughout the prediction examples.

## 0:00–0:27 · Overview

Show the four overview metrics and the two distributions.

> This is Team 24's Student Academic Performance and Risk Analysis project. We used 395 mathematics records from two Portuguese schools. The average final grade is 10.42 out of 20 and 130 students are in the observed High-risk category. The grade distribution includes 38 zeros. We kept those records because the source does not explain whether they reflect a grade, a missed assessment, or another outcome.

## 0:27–0:53 · Real student prediction

Open **Student Prediction**, select **Late**, keep **Student 0**, and click **Run prediction**.

> The Late scenario uses both period grades. The actual regression pipeline estimates 6.05 out of 20 for this row. The classification pipeline predicts High risk. The probabilities below come from the fitted classifier. These estimates support review. Early and Mid are available earlier in the school year and have fewer grades available as inputs.

## 0:53–1:20 · Student groups and rules

Open **Data Mining & Model Evaluation**. Show **Student clusters**, then **Association rules**.

> The clustering used eleven behavior features and excluded all grades. Cluster zero has a High-risk share of about 46 percent, versus 26 percent in Cluster one. The clusters overlap, so we use the profiles to understand group patterns. The top rule pairs frequent outings and past failures. Its confidence is 72.5 percent, with lift 2.20.

## 1:20–1:49 · Evaluation

Open the **Model evaluation** tab. Show the held-out charts and toggle training cross-validation briefly if time permits.

> The training folds selected the models. These charts show performance on the separate 79-row holdout. From Early to Late, macro F1 rose from 0.487 to 0.825, and grade RMSE fell from 4.152 to 1.512. The Early classifier missed 18 of the 26 High-risk cases, so it needs teacher review and better time-aligned data.

## 1:49–3:02 · What-If Analysis

Open **What-If Analysis**. Keep **Student 0** and show each result before switching scenarios.

> First, in Early, change weekly study time from 2–5 hours to 5–10 hours. The grade estimate rises from 10.64 to 10.68 and the risk label stays Low. Reset the controls. Next, in Mid, reduce absences from six to two. The grade estimate stays at 6.66, while the predicted High-risk probability moves from 91.3 to 92.6 percent. Finally, in Late, raise G2 from six to eleven. The model recomputes the grade trend. The grade estimate goes from 6.05 to 11.02, and High risk changes to Medium. These are hypothetical model outputs. They do not show what would happen if a teacher intervened.

## 3:02–3:49 · Smart Data Mining Assistant

Open **Smart Data Mining Assistant**. Ask the first three suggested questions, one at a time. Keep each result visible with its evidence line.

> The first answer counts 130 High, 165 Medium, and 100 Low-risk records. The second gives the High-risk shares for both clusters. The third identifies Late as the best tested scenario and cites the actual evaluation tables. The assistant displays project evidence. If Gemini credentials are available, Gemini selects the evidence to display. The local evidence mode works without a key.

## 3:49–4:04 · Conclusion

Return to the overview.

> Later period grades made the predictions substantially more accurate on this holdout. The next steps are to align the attendance data to prediction checkpoints and validate on a new school or cohort.
