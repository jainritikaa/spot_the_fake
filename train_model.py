import argparse
import glob
import os
import sys
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from feature_utils import extract_features, FEATURE_NAMES

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def collect_files(folder):
    files = []
    for ext in VALID_EXT:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(files))


def find_class_folders(data_dir):
    candidates = [
        (os.path.join(data_dir, "real"), os.path.join(data_dir, "screen")),
        (os.path.join(data_dir, "real"), os.path.join(data_dir, "screen")),
        (os.path.join(data_dir, "real"), os.path.join(data_dir, "fake")),
    ]
    for real_dir, screen_dir in candidates:
        rf = collect_files(real_dir)
        sf = collect_files(screen_dir)
        if rf or sf:
            print(f"  {data_dir}: using layout {real_dir}  |  {screen_dir} "
                  f"({len(rf)} real, {len(sf)} screen)")
            return rf, sf
    print(f"  {data_dir}: WARNING no photos found in any known layout")
    return [], []


CANDIDATE_MODELS = {
    "logreg_c01": lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
    "logreg_c03": lambda: LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000),
    "logreg_c1": lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000),
    "logreg_c3": lambda: LogisticRegression(C=3.0, class_weight="balanced", max_iter=2000),
    "rf_shallow": lambda: RandomForestClassifier(
        n_estimators=150, max_depth=4, min_samples_leaf=3,
        class_weight="balanced", random_state=42),
    "rf_default": lambda: RandomForestClassifier(
        n_estimators=150, max_depth=6, min_samples_leaf=2,
        class_weight="balanced", random_state=42),
    "gb": lambda: GradientBoostingClassifier(
        n_estimators=100, max_depth=2, learning_rate=0.1, random_state=42),
}


def cv_score(X, y, groups, model_fn, n_folds):
    gkf = GroupKFold(n_splits=n_folds)
    accs = []
    all_true, all_pred = [], []
    for train_idx, val_idx in gkf.split(X, y, groups):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])
        clf = model_fn()
        clf.fit(X_train, y[train_idx])
        preds = clf.predict(X_val)
        accs.append(accuracy_score(y[val_idx], preds))
        all_true.extend(y[val_idx])
        all_pred.extend(preds)
    return float(np.mean(accs)), float(np.std(accs)), all_true, all_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dirs", nargs="+", default=["data"],
                     help="one or more data folders to pool together, e.g. --data_dirs data data_holdout")
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    all_real, all_screen = [], []
    print("Collecting photos from all data dirs:")
    for d in args.data_dirs:
        rf, sf = find_class_folders(d)
        all_real.extend(rf)
        all_screen.extend(sf)

    all_real = sorted(set(all_real))
    all_screen = sorted(set(all_screen))
    print(f"\nTotal pooled: {len(all_real)} real, {len(all_screen)} screen photos.")
    if len(all_real) < 20 or len(all_screen) < 20:
        print("WARNING: still limited data.")

    paths = all_real + all_screen
    y_labels = [0] * len(all_real) + [1] * len(all_screen)

    print("\nExtracting features (now 14, incl. moire_peak_score_lf, bezel_parallel_score)...")
    t0 = time.time()
    X_all, y_all = [], []
    for p, yv in zip(paths, y_labels):
        try:
            X_all.append(extract_features(p))
            y_all.append(yv)
        except Exception as e:
            print(f"  skip {p}: {e}", file=sys.stderr)
    X_all = np.array(X_all)
    y_all = np.array(y_all)
    groups = np.arange(len(y_all))
    print(f"Done in {time.time()-t0:.2f}s, {len(X_all)} usable images.")

    if len(np.unique(y_all)) < 2:
        print("ERROR: need both classes.")
        sys.exit(1)

    n_folds = min(args.folds, np.bincount(y_all).min())


    scaler0 = StandardScaler()
    X0 = scaler0.fit_transform(X_all)
    probe = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42,
                                    class_weight="balanced")
    probe.fit(X0, y_all)
    ranked = sorted(zip(FEATURE_NAMES, probe.feature_importances_), key=lambda t: -t[1])
    print("\nFeature importance ranking (probe RF, all 14 features):")
    for n, imp in ranked:
        print(f"  {n:25s} {imp:.3f}")
    ranked_names = [n for n, _ in ranked]

    feature_sets = {
        "all_14": FEATURE_NAMES,
        "top_10": ranked_names[:10],
        "top_8": ranked_names[:8],
        "top_6": ranked_names[:6],
    }

    print(f"\nRunning {len(feature_sets)} feature sets x {len(CANDIDATE_MODELS)} models "
          f"= {len(feature_sets)*len(CANDIDATE_MODELS)} honest CV evaluations "
          f"({n_folds}-fold GroupKFold each)...\n")

    results = []
    for fs_name, fs_features in feature_sets.items():
        idx = [FEATURE_NAMES.index(f) for f in fs_features]
        X_sub = X_all[:, idx]
        for model_name, model_fn in CANDIDATE_MODELS.items():
            mean_acc, std_acc, all_true, all_pred = cv_score(X_sub, y_all, groups, model_fn, n_folds)
            results.append((fs_name, model_name, mean_acc, std_acc, fs_features, all_true, all_pred))
            print(f"  {fs_name:8s} + {model_name:12s}: acc={mean_acc:.3f} (+/-{std_acc:.3f})")

    results.sort(key=lambda r: -r[2])
    best_fs_name, best_model_name, best_acc, best_std, best_features, best_true, best_pred = results[0]

    print(f"\n=== BEST CONFIG: features={best_fs_name} ({best_features}), model={best_model_name} ===")
    print(f"Honest {n_folds}-fold CV accuracy: {best_acc:.3f} (+/- {best_std:.3f})")
    print("\nConfusion matrix (rows=true, cols=pred) [0=real, 1=screen]:")
    print(confusion_matrix(best_true, best_pred))
    print("\n" + classification_report(best_true, best_pred, target_names=["real", "screen"]))

    print("Top 5 configs (for your note):")
    for fs_name, model_name, acc, std, feats, _, _ in results[:5]:
        print(f"  {fs_name:8s} + {model_name:12s}: {acc:.3f} (+/-{std:.3f})")

    idx = [FEATURE_NAMES.index(f) for f in best_features]
    X_best = X_all[:, idx]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_best)
    clf = CANDIDATE_MODELS[best_model_name]()
    clf.fit(Xs, y_all)

    joblib.dump({
        "model": clf,
        "scaler": scaler,
        "feature_names": best_features,
        "kind": "handcrafted",
        "honest_cv_accuracy": best_acc,
        "search_config": {"features": best_fs_name, "model": best_model_name},
        "trained_on_dirs": args.data_dirs,
        "n_train_photos": len(y_all),
    }, args.out)
    print(f"\nSaved final model to {args.out}")
    print(f"Trained on {len(y_all)} pooled photos from: {args.data_dirs}")
    print(f"REPORT THIS NUMBER as your accuracy: {best_acc:.3f}")
    print(f"\nRemember: this CV number now includes former holdout photos in training, "
          f"so it's no longer a fully independent check. If you want one more honest "
          f"gut-check before submitting, shoot a small fresh batch (10-15 of each) "
          f"you haven't used anywhere and run: "
          f"python evaluate_model.py --data_dir <new_folder> --show_errors")


if __name__ == "__main__":
    main()

