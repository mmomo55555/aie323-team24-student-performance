"""Run reproducible integration checks and save the bonus examples."""

from dataclasses import asdict
import json
import os
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests
from streamlit.testing.v1 import AppTest

from assistant import DEFAULT_MODEL, SUGGESTED, answer_question
from utils import (RISKS, ROOT, SCENARIOS, load_model, model_input, predict, pretty_model, profile_for,
                   read_csv, read_json, students)

CASES = [
    ("early", 0, "studytime", 3, "Weekly study time increased"),
    ("mid", 0, "absences", 2, "Recorded absences reduced"),
    ("late", 0, "G2", 11, "Second-period grade raised"),
]


def check_models():
    data = students()
    expected = read_csv("test_predictions.csv", True).set_index(["scenario", "row_id"])
    ids = read_json("split.json")["test"]
    for scenario in SCENARIOS:
        schema = read_json("manifest.json", True)["scenarios"][scenario]
        assert not {"G3", "risk_level"}.intersection(schema)
        engineered = pd.concat([model_input(profile_for(i, scenario), scenario) for i in data.index], ignore_index=True)
        pd.testing.assert_frame_equal(engineered, data[schema].reset_index(drop=True), check_dtype=False,
                                      rtol=1e-12, atol=1e-12)
        x = engineered.iloc[ids]
        clf, reg = (load_model(scenario, task) for task in ["clf", "reg"])
        assert list(clf.feature_names_in_) == list(reg.feature_names_in_) == schema
        np.testing.assert_array_equal(clf.predict(x), expected.loc[scenario].loc[ids, "risk_tuned"])
        np.testing.assert_allclose(reg.predict(x), expected.loc[scenario].loc[ids, "grade_tuned"], atol=1e-9)
        if hasattr(clf, "predict_proba"):
            assert set(clf.classes_) == set(RISKS)
            proba = clf.predict_proba(x)
            assert ((proba >= 0) & (proba <= 1)).all()
            np.testing.assert_allclose(proba.sum(1), 1)
    bad = profile_for(0, "early")
    for update in [{"G3": 20}, {"G1": 15}, {"absences": -1}, {"age": 18.5}, {"schoolsup": "maybe"}]:
        try:
            model_input(bad | update, "early")
        except ValueError:
            continue
        raise AssertionError(f"Invalid input accepted: {update}")


def check_simulations():
    rows = []
    for s, i, field, value, title in CASES:
        profile = profile_for(i, s)
        before, after = predict(profile, s), predict(profile | {field: value}, s)
        assert 0 <= before["grade"] <= 20 and 0 <= after["grade"] <= 20
        rows.append({"title": title, "scenario": s, "row_id": i, "field": field,
                     "old": profile[field], "new": value, "before": before, "after": after,
                     "delta": after["grade"] - before["grade"]})
    return rows


def check_assistant():
    data = students()
    groups = read_csv("student_clusters.csv").set_index("row_id").join(data.risk_level)
    shares = groups.risk_level.eq("High").groupby(groups.cluster).mean()
    clf = read_csv("classification_test.csv", True).query("version == 'tuned'").set_index("scenario").macro_f1
    reg = read_csv("regression_test.csv", True).query("version == 'tuned'").set_index("scenario").RMSE
    rules = read_csv("association_rules.csv").query("view == 'all'")
    top = rules.loc[rules.lift.idxmax()]
    row = predict(profile_for(0, "late"), "late")
    expected = [
        [f"{risk} {data.risk_level.eq(risk).sum()} ({data.risk_level.eq(risk).mean():.1%})" for risk in RISKS],
        [f"{share:.1%}" for share in shares],
        [clf.idxmax().title(), f"{clf.max():.3f}", f"{reg.min():.3f}"],
        [f"{top.confidence:.1%}", f"{top.support:.2%}", f"{top.lift:.2f}"],
        [f"{row['grade']:.2f}/20", f"{row['risk']} risk"],
    ]
    results = []
    for question, evidence in zip(SUGGESTED, expected):
        reply = answer_question(question)
        assert all(value in reply.text for value in evidence)
        results.append({"question": question, **asdict(reply), "verified_values": evidence, "correct": True})
    assert "don’t have project evidence" in answer_question("What is the capital of Bolivia?").text
    mock_response = Mock()
    mock_response.json.return_value = {"candidates": [{"content": {"parts": [{"text": '{"ids":["risk"]}'}]}}]}
    with patch("assistant.requests.post", return_value=mock_response) as post:
        reply = answer_question(SUGGESTED[0], "mock-key")
        assert reply.mode == "Gemini evidence selection" and "High 130" in reply.text
        assert "mock-key" not in post.call_args.args[0]
        assert SUGGESTED[0] in post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"]
    mock_response.status_code = 429
    mock_response.raise_for_status.side_effect = requests.HTTPError(response=mock_response)
    with patch("assistant.requests.post", return_value=mock_response):
        reply = answer_question(SUGGESTED[0], "mock-key")
        assert "quota" in reply.notice and "High 130" in reply.text
    key = os.environ.get("GEMINI_API_KEY", "")
    live = []
    if key:
        for question, values in zip(SUGGESTED[:3], expected):
            reply = answer_question(question, key, os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
            live.append({"question": question, **asdict(reply),
                         "correct": reply.mode == "Gemini evidence selection" and all(v in reply.text for v in values)})
    return results, live


def check_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=35).run()
    assert not app.exception and not app.error and len(app.metric) == 4
    assert "Evidence-based findings" in [item.label for item in app.expander]
    nav = app.sidebar.radio[0]
    expected_nav = [
        "Overview",
        "Exploratory Data Analysis",
        "Preprocessing & Feature Engineering",
        "Student Prediction",
        "What-If Analysis",
        "Data Mining",
        "Model Development",
        "Model Evaluation",
        "Project Assistant",
    ]
    assert list(nav.options) == expected_nav

    nav.set_value("Exploratory Data Analysis").run()
    assert not app.exception and not app.error
    assert len(app.metric) == 4
    assert len(app.get("plotly_chart")) == 10

    nav.set_value("Preprocessing & Feature Engineering").run()
    assert not app.exception and not app.error
    assert len(app.metric) == 4
    assert len(app.get("plotly_chart")) >= 4
    avail = next(item.value for item in app.dataframe if "Selected (Clf)" in item.value)
    assert list(avail["Pipeline inputs"]) == [34, 35, 37]
    assert list(avail["Encoded"]) == [47, 48, 50]
    assert list(avail["Selected (Clf)"]) == [16, 15, 9]
    assert list(avail["Selected (Reg)"]) == [13, 4, 3]
    app.radio(key="prep_abs_view").set_value("Log-transformed absences").run()
    app.selectbox(key="prep_inspect_stage").set_value("late").run()
    assert not app.exception and not app.error

    nav.set_value("Student Prediction").run()
    manifest = read_json("manifest.json", True)
    for scenario, fields in manifest["scenarios"].items():
        app.selectbox[0].set_value(scenario).run()
        profile = next(item.value for item in app.dataframe if "Recorded value" in item.value)
        expected_grades = {f"{'First' if grade == 'G1' else 'Second'}-period grade ({grade})"
                           for grade in ("G1", "G2") if grade in fields}
        assert {label for label in profile.Attribute if "period grade" in label} == expected_grades
        counts = next(item.value for item in app.dataframe if "Pipeline input fields" in item.value)
        assert counts.set_index("Stage").loc[scenario.title(), "Pipeline input fields"] == len(fields)
        models = " ".join(item.value for item in app.markdown)
        assert all(pretty_model(name) in models for name in manifest["models"][scenario].values())
        metrics = next(item.value for item in app.dataframe if "Held-out result" in item.value).set_index("Metric")
        held_out = read_csv("classification_test.csv", True).query("scenario == @scenario and version == 'tuned'")
        assert metrics.loc["Macro F1", "Held-out result"] == f"{held_out.iloc[0].macro_f1:.3f}"
        app.button[0].click().run()
        outcome = predict(profile_for(0, scenario), scenario)
        assert app.metric[0].value == f"{outcome['grade']:.2f} / 20" and app.metric[1].value == outcome["risk"]
        assert not app.exception and not app.error
    app.radio(key="pred_source").set_value("Manual entry").run()
    app.button[0].click().run()
    assert len(app.metric) == 2 and not app.error
    nav.set_value("Data Mining").run()
    assert len(app.tabs) == 2 and not app.exception and not app.error
    assert any({"Support", "Confidence", "Lift"}.issubset(item.value.columns) for item in app.dataframe)
    nav.set_value("Model Development").run()
    assert not app.exception and not app.error
    assert len(app.metric) == 4
    assert len(app.get("plotly_chart")) >= 8
    app.selectbox(key="dev_scenario").set_value("late").run()
    summary = next(item.value for item in app.dataframe if "Selection basis (training CV)" in item.value)
    assert len(summary) == 6
    assert not app.exception and not app.error
    nav.set_value("Model Evaluation").run()
    app.selectbox(key="evaluation_scenario").set_value("late").run()
    model_table = next(item.value for item in app.dataframe if "Risk classifier" in item.value)
    assert list(model_table.Stage) == [stage.title() for stage in SCENARIOS]
    parameters = next(item.value for item in app.dataframe if "Grid-search choice" in item.value)
    assert "learning_rate = 0.03" in " ".join(parameters["Grid-search choice"])
    assert len(app.get("plotly_chart")) == 2 and not app.exception and not app.error
    app.radio(key="evaluation_scope").set_value("Training cross-validation").run()
    all_algorithm_tables = [item.value for item in app.dataframe if "Algorithm" in item.value and "Candidates" not in item.value]
    assert [len(frame) for frame in all_algorithm_tables] == [7, 5]
    app.radio(key="evaluation_scope").set_value("Errors & feature importance").run()
    assert len(app.get("plotly_chart")) == 4
    app.radio(key="importance_task").set_value("Regression").run()
    assert any("Increase in RMSE (grade points)" in item.value.columns for item in app.dataframe)
    assert not app.exception and not app.error
    nav.set_value("What-If Analysis").run()
    next(slider for slider in app.slider if slider.label == "Recorded absences").set_value(2).run()
    assert not app.exception and not app.error
    app.button[0].click().run()
    assert app.metric[0].value == app.metric[1].value
    app.selectbox(key="what_scenario").set_value("late").run()
    model_text = " ".join(item.value for item in app.markdown)
    assert pretty_model(manifest["models"]["late"]["reg"]) in model_text
    with (
        patch.dict(os.environ, {"GEMINI_API_KEY": ""}),
        patch("dotenv.dotenv_values", return_value={}),
        patch("streamlit.secrets", {}),
    ):
        nav.set_value("Smart Data Mining Assistant").run()
        app.chat_input[0].set_value(SUGGESTED[0]).run()
    assert "High 130" in " ".join(item.value for item in app.markdown)
    assert not app.exception and not app.error


if __name__ == "__main__":
    check_models()
    simulations = check_simulations()
    assistant, live = check_assistant()
    check_app()
    evidence = {"what_if": simulations, "assistant": assistant, "gemini_live": live,
                "passed": [
                    "Six pipelines loaded and reproduced 237 held-out outputs per task.",
                    "Scenario input matrices matched training features for all 395 rows.",
                    "Probability sums, prohibited grade inputs, invalid options and numeric ranges verified.",
                    "All nine Streamlit pages passed, including 10 interactive EDA visualizations, "
                    "preprocessing & feature engineering views, model development comparisons, "
                    "scenario-specific profiles, held-out metrics, cross-validation algorithms, "
                    "diagnostic charts, manual prediction, and What-If reset.",
                    "Gemini response parsing and HTTP 429 fallback passed with simulated HTTP responses.",
                ]}
    output = ROOT / "report" / "verification.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
