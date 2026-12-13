# Student Academic Performance & Risk Analysis

AIE323 Data Mining, Project 3, Team 24. The application explores mathematics performance, estimates final grades and academic risk, and shows how estimates change when student inputs change.

The dataset is the [UCI Student Performance mathematics cohort](https://doi.org/10.24432/C5TG7T), with 395 records from two Portuguese secondary schools. The original file is included under CC BY 4.0. The public application should be used for coursework and exploratory analysis.

## Run locally

Install Python 3.12 and open a terminal in the project directory.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `python3.12 -m venv .venv` and replace `.venv\Scripts\python.exe` with `.venv/bin/python`. Open `http://localhost:8501`. The exported pipelines load on demand from `phase5_results/` without training at startup. Keep the pinned scikit-learn version for these exports.

## Use the dashboard

| Page | What to do |
| --- | --- |
| Overview | Explore cohort statistics, grade and risk distributions, and expandable evidence-based findings and limitations. |
| Exploratory Data Analysis | Inspect all 10 interactive Plotly visualizations reproducing Phase 1 EDA across academic performance, behavioral factors, demographics, and Spearman correlations. |
| Preprocessing & Feature Engineering | Review the Phase 2 data quality audit, IQR outlier and zero-grade analysis, risk thresholds, stratified 80/20 split, engineered feature formulas, encoding/scaling/selection, leakage safeguards, and Early/Mid/Late availability. |
| Student Prediction | Select a stage and choose a student or enter a profile manually. Review the input fields, chosen models, and held-out scores before running a prediction. |
| What-If Analysis | Review the selected profile and models, then change available inputs to compare predictions. Use **Reset changes** to restore the original inputs. |
| Data Mining | Compare the observed cluster profiles and risk shares. Browse association rules with support, confidence, and lift. |
| Model Development | Compare all 7 classifiers and 5 regressors (including dummy baselines) in 5-fold training CV, inspect Phase 4 development experiments, and review Phase 5 grid-search tuning and final model selection. |
| Model Evaluation | Compare baseline and tuned held-out results, training CV and held-out metrics, fitted parameters, confusion matrices, actual-vs-predicted grades, and permutation feature importance. |
| Project Assistant | Ask a suggested or custom question. For local model inference, try “Predict student 0 using the Late scenario.” |

Early excludes G1 and G2. Mid allows G1. Late allows G1 and G2. G3 and the classification target are excluded from every model. High risk means G3 0–9, Medium means 10–13, and Low means 14–20. Estimates are subject to model error, and simulated changes cannot establish causality.

## Configure Gemini

For local development, copy [`.env.example`](.env.example) to `.env` at the project root and fill in `GEMINI_API_KEY`. The app reads the file when it runs. `GEMINI_MODEL` is optional.

```dotenv
GEMINI_API_KEY=replace-with-your-key
# GEMINI_MODEL=gemini-3.5-flash-lite
```

You can also set the key in the process environment or use Streamlit Secrets. Environment values and Streamlit Secrets take precedence over `.env`. Use the following TOML in Streamlit Community Cloud's **Secrets** settings or in `.streamlit/secrets.toml` locally.

```toml
GEMINI_API_KEY = "replace-with-your-key"
GEMINI_MODEL = "gemini-3.5-flash-lite"
```

The API selects relevant evidence from the project's verified facts. The app renders the chosen evidence and citations directly. Questions that request a prediction for a public row run the fitted pipelines locally. Missing credentials, quota errors, and invalid API responses use the app's local evidence mode. The repository ignores `.env` and local Streamlit Secrets. Get a key through [Google AI Studio](https://aistudio.google.com/app/apikey). The [Gemini structured-output guide](https://ai.google.dev/gemini-api/docs/structured-output) describes the API contract.

## Publish on Streamlit Community Cloud

[Open the public Streamlit app](https://aie323-team24-student-performance.streamlit.app/). It deploys `app.py` from the `main` branch of the GitHub repository.

1. Create an empty GitHub repository you are authorized to use. Commit the files in this directory, including `app.py`, `requirements.txt`, `artifacts/`, and `phase5_results/`, then push to the chosen branch. The included submission archives are delivery copies.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and connect the GitHub account or organization that owns the repository.
3. Choose **Create app**, select the repository and branch, and enter `app.py` as the entry point.
4. In **Advanced settings**, select Python 3.12 and paste the Gemini keys in **Secrets**. Deploy.
5. Open the assigned public URL in a signed-out browser and confirm that it loads. Run a prediction, change a What-If input, and ask the first three assistant questions in the verification record. Check for the “Gemini evidence selection” label on the answers. Record the verified URL here and in the submission.

[Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Cloud secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

## Reproduce the work

- `notebooks/` contains the five original notebooks and the executed Phase 5 copy. `student-mat.csv` is the original UCI input for Phases 1 and 2.
- `artifacts/` contains the cumulative Phase 2–4 artifacts, including the original preprocessing and clustering exports. Those older pickles require scikit-learn 1.9.1. The app reads the saved tables and does not import the older pickles.
- `phase5_results/` contains six fitted pipelines, training-fold tuning tables, held-out evaluation and prediction tables, the feature importance and error analyses, feature code, and the model manifest.
- Run Phases 1–4 with the notebook dependencies below and scikit-learn 1.9.1, using the project root as the kernel working directory. Phase 2 regenerates shared artifacts. Reproduce those phases in a copy if you want to keep the supplied outputs byte-for-byte.
- Install the pinned app requirements with scikit-learn 1.8.0 for Phase 5. Add `nbconvert nbclient nbformat ipykernel matplotlib seaborn mlxtend tabulate` for the notebooks, then run from the repository root:

```powershell
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/Phase_5_Executed.ipynb
```

In Jupyter, set the working directory to the repository root or the `notebooks/` folder for the executed Phase 5 copy and choose **Run All**. The original Phase 5 notebook retains its historical path.

Run `python verify_project.py` from the root to reproduce model parity checks, the app interactions, and the evidence in `report/verification.json`. Add `GEMINI_API_KEY` to the environment before this command to include the optional live Gemini checks.

See the [final report](report/AIE323_Team24_Final_Report.pdf), [presentation](report/AIE323_Team24_Presentation.pptx), [recorded demo](report/AIE323_Team24_Recorded_Demo.mp4), [demo script](report/Demo_Script.md), and [grading checklist](report/Submission_Checklist.md). The recording uses footage from the running local application and synthesized narration. The editable report source is `report/build_report.py`. Install `matplotlib` and `reportlab`, generate the verification record, then run `python report/build_report.py` to rebuild the PDF.
