"""Ablation study: MAGIC-full vs MAGIC-no-density vs MAGIC-no-centroid.

Runs on Dataset 2 (Unequal Density) and Dataset 5 (UCI Breast Cancer).
Zeroing an affinity is done via alpha=0, which forces that signal's raw weight
to 0 before normalization — the remaining two affinities share the full weight.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
from sklearn.preprocessing import StandardScaler

from magic_clustering import MAGIC, compute_metrics


VARIANTS = [
    ("MAGIC-full",        dict(alpha_g=1.0, alpha_d=1.0, alpha_c=1.0)),
    ("MAGIC-no-density",  dict(alpha_g=1.0, alpha_d=0.0, alpha_c=1.0)),
    ("MAGIC-no-centroid", dict(alpha_g=1.0, alpha_d=1.0, alpha_c=0.0)),
    ("MAGIC-gauss-only",  dict(alpha_g=1.0, alpha_d=0.0, alpha_c=0.0)),
]


def run_ablation(X, y, n_clusters, tag):
    results = []
    for name, alpha_kwargs in VARIANTS:
        magic = MAGIC(n_clusters=n_clusters, random_state=42, **alpha_kwargs)
        labels = magic.fit_predict(X, y)
        m = compute_metrics(X, labels, y)
        w_mean = magic.w_history_.mean(axis=0) if len(magic.w_history_) > 0 else np.array([1/3,1/3,1/3])
        results.append({
            "name":        name,
            "ari":         m["ari"],
            "silhouette":  m["silhouette"],
            "db":          m["davies_bouldin"],
            "n_iter":      magic.n_iter_,
            "reason":      magic.convergence_reason_,
            "mean_w_g":    w_mean[0],
            "mean_w_d":    w_mean[1],
            "mean_w_c":    w_mean[2],
        })

    W = 108
    print(f"\n{'='*W}")
    print(f"  ABLATION — {tag}")
    print(f"{'='*W}")
    print(f"{'Variant':<22} {'ARI':>8} {'Silhouette':>12} {'D-B':>8} "
          f"{'n_iter':>7} {'reason':<24} {'mean_wg':>8} {'mean_wd':>8} {'mean_wc':>8}")
    print(f"{'-'*W}")

    full_ari = results[0]["ari"]
    for r in results:
        delta = r["ari"] - full_ari
        delta_str = f"({delta:+.4f})" if delta != 0 else "baseline"
        sil = f"{r['silhouette']:.4f}" if r["silhouette"] is not None else "  None"
        db  = f"{r['db']:.4f}"         if r["db"]         is not None else "  None"
        print(f"{r['name']:<22} {r['ari']:>8.4f} {sil:>12} {db:>8} "
              f"{r['n_iter']:>7} {r['reason']:<24} "
              f"{r['mean_w_g']:>8.4f} {r['mean_w_d']:>8.4f} {r['mean_w_c']:>8.4f}  {delta_str}")

    # ARI drop from full to each ablation
    print("\n  ARI impact summary:")
    for r in results[1:]:
        drop = full_ari - r["ari"]
        print(f"    Remove {r['name'].replace('MAGIC-no-','').replace('MAGIC-',''):<12}: "
              f"ARI {r['ari']:.4f}  (drop = {drop:+.4f})")

    return results


def main():
    rng = np.random.RandomState(42)

    # Dataset 2: Unequal Density
    X2 = np.vstack([
        rng.randn(400, 2) * 0.5 + [0, 0],
        rng.randn(100, 2) * 2.0 + [2, 2],
    ])
    y2 = np.array([0]*400 + [1]*100)
    run_ablation(X2, y2, n_clusters=2, tag="Dataset 2: Unequal Density")

    # Dataset 3: Non-Gaussian Crescents
    from sklearn.datasets import make_moons
    X3, y3 = make_moons(n_samples=400, noise=0.08, random_state=42)
    run_ablation(X3, y3, n_clusters=2, tag="Dataset 3: Non-Gaussian Crescents")

    # Dataset 4: UCI Wine
    from sklearn.datasets import load_wine
    wine = load_wine()
    X4 = StandardScaler().fit_transform(wine.data)
    y4 = wine.target
    run_ablation(X4, y4, n_clusters=3, tag="Dataset 4: UCI Wine")

    # Dataset 5: UCI Breast Cancer
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer()
    X5 = StandardScaler().fit_transform(bc.data)
    y5 = bc.target
    run_ablation(X5, y5, n_clusters=2, tag="Dataset 5: UCI Breast Cancer")


if __name__ == '__main__':
    main()
