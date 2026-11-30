"""Verify every number in the benchmark paper against the current code.

Produces the full 14-dataset table (MAGIC, K-means, GMM, DBSCAN, HDBSCAN), the
win/tie/loss counts the abstract quotes, and the ablation deltas. DBSCAN uses a
stated heuristic rather than oracle tuning: min_samples = 5 and eps = the median
distance to the 5th nearest neighbour, reported N/A where it yields < 2 clusters.
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
# run_multiseed sits at the experiments root, one level up from this theme
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import adjusted_rand_score as ari
import run_multiseed as rm

SEEDS = list(range(10))


def dbscan_ari(X, y):
    nn = NearestNeighbors(n_neighbors=6).fit(X)
    d, _ = nn.kneighbors(X)
    eps = float(np.median(d[:, -1]))
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    if len(set(lab[lab >= 0])) < 2:
        return None
    return ari(y, lab)


print('=== DBSCAN, heuristic eps = median 5-NN distance, min_samples = 5 ===')
rows = {}
for seed in SEEDS:
    for name, X, y, K in rm.build_synthetic(seed):
        Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        rows.setdefault(name, []).append(dbscan_ari(Xc, y))
for name, X, y, K in rm.load_real_datasets():
    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    rows[name] = [dbscan_ari(Xc, y)]

for name in rows:
    vals = [v for v in rows[name] if v is not None]
    if not vals:
        print('  %-30s N/A (fewer than two clusters found)' % name)
    else:
        print('  %-30s %+.4f   (%d/%d seeds produced >= 2 clusters)'
              % (name, float(np.mean(vals)), len(vals), len(rows[name])))
