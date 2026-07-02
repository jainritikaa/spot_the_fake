
import argparse
import glob
import os

import numpy as np

from feature_utils import extract_features, FEATURE_NAMES

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def collect_files(folder):
    files = []
    for ext in VALID_EXT:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
        files.extend(glob.glob(os.path.join(folder, f"*{ext.upper()}")))
    return sorted(set(files))


def cohens_d(a, b):
    na, nb = len(a), len(b)
    pooled_std = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2) + 1e-9)
    return (a.mean() - b.mean()) / pooled_std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()

    real_files = collect_files(os.path.join(args.data_dir, "real"))
    screen_files = collect_files(os.path.join(args.data_dir, "screen"))

    real_feats = np.array([extract_features(f) for f in real_files])
    screen_feats = np.array([extract_features(f) for f in screen_files])

    print(f"{len(real_files)} real, {len(screen_files)} screen\n")
    print(f"{'feature':25s} {'real mean±std':>20s} {'screen mean±std':>20s} {'cohens_d':>10s}")
    print("-" * 80)

    results = []
    for i, name in enumerate(FEATURE_NAMES):
        r = real_feats[:, i]
        s = screen_feats[:, i]
        d = cohens_d(s, r)  # positive d = feature is higher for screens
        results.append((name, r.mean(), r.std(), s.mean(), s.std(), d))

    results.sort(key=lambda t: -abs(t[5]))
    for name, rm, rs, sm, ss, d in results:
        print(f"{name:25s} {rm:8.3f}±{rs:<8.3f} {sm:8.3f}±{ss:<8.3f} {d:>10.2f}")

    print("\n|d| < 0.3 = weak/noise, 0.3-0.8 = moderate, > 0.8 = strong separator")
    print("(positive d means the feature tends to be HIGHER for screen photos)")


if __name__ == "__main__":
    main()
