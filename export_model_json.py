"""
Export model.joblib (RandomForestClassifier + StandardScaler) into a compact
JSON structure that plain JavaScript can evaluate, with no server needed.

Run: python export_model_json.py
Produces: model_web.json
"""
import json
import joblib
import numpy as np

bundle = joblib.load("model.joblib")
clf = bundle["model"]
scaler = bundle["scaler"]
feature_names = bundle["feature_names"]

trees = []
for est in clf.estimators_:
    t = est.tree_
    counts = t.value[:, 0, :]
    prob1 = (counts[:, 1] / counts.sum(axis=1)).tolist()
    trees.append({
        "feature": t.feature.tolist(),          # -2 == leaf
        "threshold": t.threshold.tolist(),
        "left": t.children_left.tolist(),
        "right": t.children_right.tolist(),
        "prob1": prob1,
    })

out = {
    "feature_names": feature_names,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "trees": trees,
    "honest_cv_accuracy": bundle.get("honest_cv_accuracy"),
}

with open("model_web.json", "w") as f:
    json.dump(out, f)

print(f"Exported {len(trees)} trees, {len(feature_names)} features -> model_web.json")
print(f"File size: {len(json.dumps(out)) / 1024:.1f} KB")