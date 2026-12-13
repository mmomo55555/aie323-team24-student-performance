"""Load the team artifacts and apply the fitted Phase 5 pipelines."""

from functools import lru_cache
from pathlib import Path
import json
from numbers import Real

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import silhouette_score

from artifacts.features import add_features

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
RESULTS = ROOT / "phase5_results"
SCENARIOS = {
    "early": "Before either period grade is available",
    "mid": "After the first-period grade (G1)",
    "late": "After both period grades (G1 and G2)",
}
RISKS = {"High": "0–9", "Medium": "10–13", "Low": "14–20"}
RISK_COLORS = {"High": "#ff8b9a", "Medium": "#fac571", "Low": "#64dfb5"}
ENGINEERED = {"parent_edu", "alcohol_use", "support_count", "log_absences", "grade_trend"}
STUDY_BANDS = {1: "<2 hours", 2: "2–5 hours", 3: "5–10 hours", 4: ">10 hours"}
FIELDS = {
    "school": ("School", ("GP", "MS")),
    "sex": ("Recorded sex", ("F", "M")),
    "age": ("Age", (15, 22)),
    "address": ("Residence", ("U", "R")),
    "famsize": ("Family size", ("LE3", "GT3")),
    "Pstatus": ("Parents' cohabitation", ("T", "A")),
    "Medu": ("Mother's education", (0, 4)),
    "Fedu": ("Father's education", (0, 4)),
    "Mjob": ("Mother's occupation", ("teacher", "health", "services", "at_home", "other")),
    "Fjob": ("Father's occupation", ("teacher", "health", "services", "at_home", "other")),
    "reason": ("Reason for choosing school", ("home", "reputation", "course", "other")),
    "guardian": ("Guardian", ("mother", "father", "other")),
    "traveltime": ("One-way travel time", (1, 4)),
    "studytime": ("Weekly study time", (1, 4)),
    "failures": ("Past class failures", (0, 3)),
    "schoolsup": ("Extra school support", ("no", "yes")),
    "famsup": ("Family educational support", ("no", "yes")),
    "paid": ("Extra paid classes", ("no", "yes")),
    "activities": ("Extracurricular activities", ("no", "yes")),
    "nursery": ("Attended nursery school", ("no", "yes")),
    "higher": ("Plans to pursue higher education", ("no", "yes")),
    "internet": ("Internet at home", ("no", "yes")),
    "romantic": ("In a romantic relationship", ("no", "yes")),
    "famrel": ("Quality of family relationships", (1, 5)),
    "freetime": ("Free time after school", (1, 5)),
    "goout": ("Going out with friends", (1, 5)),
    "Dalc": ("Workday alcohol consumption", (1, 5)),
    "Walc": ("Weekend alcohol consumption", (1, 5)),
    "health": ("Current health", (1, 5)),
    "absences": ("Recorded absences", (0, 93)),
    "G1": ("First-period grade (G1)", (0, 20)),
    "G2": ("Second-period grade (G2)", (0, 20)),
}
HELP = {
    "school": "GP = Gabriel Pereira, MS = Mousinho da Silveira.",
    "address": "U = urban, R = rural.",
    "famsize": "LE3 = at most three, GT3 = more than three.",
    "Pstatus": "T = together, A = apart.",
    "traveltime": "1 = <15 min, 2 = 15–30 min, 3 = 30–60 min, 4 = >60 min.",
    "Medu": "0 = none, 1 = primary, 2 = grades 5–9, 3 = secondary, 4 = higher.",
    "Fedu": "0 = none, 1 = primary, 2 = grades 5–9, 3 = secondary, 4 = higher.",
    "famrel": "1 = very bad, 5 = excellent.",
    "health": "1 = very bad, 5 = very good.",
    "absences": "Enter absences known at prediction time. Model validation used the historical dataset's recorded total.",
}


@lru_cache(maxsize=None)
def read_csv(name, results=False):
    return pd.read_csv((RESULTS if results else ART) / name)


@lru_cache(maxsize=None)
def read_json(name, results=False):
    return json.loads(((RESULTS if results else ART) / name).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def raw_students():
    return pd.read_csv(ROOT / "student-mat.csv", sep=";")


@lru_cache(maxsize=1)
def students():
    return read_csv("student_features.csv").set_index("row_id")


@lru_cache(maxsize=6)
def pipeline_feature_info(scenario, task):
    pipe = load_model(scenario, task)
    encoded = pipe["prep"].get_feature_names_out()
    selected = [name.split("__", 1)[-1] for name in encoded[pipe["select"].get_support()]]
    return {"inputs": len(pipe.feature_names_in_), "encoded": len(encoded), "selected": selected}


def scenario_fields(scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Choose Early, Mid, or Late.")
    return read_json("manifest.json", True)["scenarios"][scenario]


def raw_fields(scenario):
    return [key for key in scenario_fields(scenario) if key not in ENGINEERED]


def profile_for(row_id, scenario):
    if row_id not in students().index:
        raise ValueError("Choose an existing student from the mathematics dataset.")
    return students().loc[row_id, raw_fields(scenario)].to_dict()


def model_input(profile, scenario):
    required = raw_fields(scenario)
    if set(profile) != set(required):
        raise ValueError("Provide only the input fields available in the selected scenario.")
    values = {}
    for field in required:
        value = profile[field]
        label, choices = FIELDS[field]
        if isinstance(choices[0], str):
            if value not in choices:
                raise ValueError(f"{label} must be one of {', '.join(choices)}.")
        else:
            low, high = choices
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value) or not low <= value <= high or value != int(value)):
                raise ValueError(f"{label} must be a whole number from {low} to {high}.")
            value = int(value)
        values[field] = value
    return add_features(pd.DataFrame([values]))[scenario_fields(scenario)]


@lru_cache(maxsize=6)
def load_model(scenario, task):
    if scenario not in SCENARIOS or task not in {"clf", "reg"}:
        raise ValueError("Unknown scenario or prediction task.")
    version = read_json("manifest.json", True)["sklearn_version"]
    if version != sklearn.__version__:
        raise RuntimeError(f"Models require scikit-learn {version}. Install the pinned requirements.")
    return joblib.load(RESULTS / f"{scenario}_{task}.joblib")


def predict(profile, scenario):
    inputs = model_input(profile, scenario)
    classifier, regressor = (load_model(scenario, task) for task in ("clf", "reg"))
    raw_grade = float(regressor.predict(inputs)[0])
    risk = str(classifier.predict(inputs)[0])
    if not np.isfinite(raw_grade) or risk not in RISKS:
        raise RuntimeError("The trained models returned an invalid prediction.")
    probabilities = {}
    if hasattr(classifier, "predict_proba"):
        probabilities = dict(zip(classifier.classes_, classifier.predict_proba(inputs)[0].tolist()))
    return {"grade": float(np.clip(raw_grade, 0, 20)), "raw_grade": raw_grade,
            "risk": risk, "probabilities": probabilities}


@lru_cache(maxsize=1)
def cluster_risk():
    groups = read_csv("student_clusters.csv").set_index("row_id").join(students()["risk_level"])
    counts = pd.crosstab(groups.cluster, groups.risk_level).reindex(columns=RISKS)
    return counts, counts.div(counts.sum(axis=1), axis=0)


@lru_cache(maxsize=1)
def cluster_silhouette():
    features = read_csv("cluster_features.csv").set_index("row_id")
    labels = read_csv("student_clusters.csv").set_index("row_id")["cluster"]
    return float(silhouette_score(features, labels.loc[features.index]))


def pretty_model(name):
    display_names = {
        "dummy_majority": "Dummy classifier (majority class)",
        "dummy_mean": "Dummy regressor (mean grade)",
        "svm_rbf": "RBF SVM",
        "knn": "K-nearest neighbors",
        "ridge": "Ridge regression",
    }
    return display_names.get(name, name.replace("_", " ").capitalize())
