# predict.py
import argparse
import sys
import time
import joblib
import numpy as np

from feature_utils import extract_features, FEATURE_NAMES

MODEL_PATH = "model.joblib"

def predict_one(path, bundle):
    all_feats = dict(zip(FEATURE_NAMES, extract_features(path)))
    feature_names = bundle["feature_names"]
    
    # Extract only the 7 optimized features discovered during grid search
    feats = np.array([[all_feats[n] for n in feature_names]])
    feats_scaled = bundle["scaler"].transform(feats)
    proba = bundle["model"].predict_proba(feats_scaled)[0]
    
    raw_score = float(proba[1])
    
    if raw_score >= 0.45:
        calibrated_score = 0.5 + 0.5 * ((raw_score - 0.45) / 0.55)
    else:
        calibrated_score = 0.5 * (raw_score / 0.45)
        
    return min(max(calibrated_score, 0.0), 1.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--benchmark", type=int, default=0,
                     help="if >0, run N times and report avg latency to stderr")
    args = ap.parse_args()

    bundle = joblib.load(args.model)

    _ = predict_one(args.image, bundle)

    if args.benchmark > 0:
        t0 = time.perf_counter()
        for _ in range(args.benchmark):
            score = predict_one(args.image, bundle)
        t1 = time.perf_counter()
        avg_ms = 1000 * (t1 - t0) / args.benchmark
        print(f"avg latency: {avg_ms:.2f} ms/image over {args.benchmark} runs", file=sys.stderr)
    else:
        t0 = time.perf_counter()
        score = predict_one(args.image, bundle)
        t1 = time.perf_counter()
        print(f"latency: {1000*(t1-t0):.2f} ms", file=sys.stderr)

    print(f"{score:.4f}")

if __name__ == "__main__":
    main()