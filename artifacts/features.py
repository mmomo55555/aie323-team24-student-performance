import numpy as np


def add_features(data):
    """Row-wise features, so nothing is learned from other records."""
    out = data.copy()
    out["parent_edu"] = (out["Medu"] + out["Fedu"]) / 2
    out["alcohol_use"] = (5 * out["Dalc"] + 2 * out["Walc"]) / 7
    out["support_count"] = out[["schoolsup", "famsup", "paid"]].eq("yes").sum(axis=1)
    out["log_absences"] = np.log1p(out["absences"])
    if {"G1", "G2"}.issubset(out.columns):
        out["grade_trend"] = out["G2"] - out["G1"]
    return out
