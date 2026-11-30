"""Check the '429 of 500 points as noise' claim about HDBSCAN on D2.

D2 must be built with run_multiseed.build_synthetic()'s exact RNG ordering: a
single RandomState per seed, advanced by D1's three randn(100,2) draws before
D2 is drawn. Using a fresh RandomState for D2 alone gives different data and
numbers that cannot be compared with the published table.
"""
import sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import numpy as np
import hdbscan
from sklearn.metrics import adjusted_rand_score as ari


def build_d2(seed):
    """Exactly as run_multiseed.build_synthetic() reaches D2."""
    rng = np.random.RandomState(seed)
    rng.randn(100, 2); rng.randn(100, 2); rng.randn(100, 2)      # D1 consumes these
    X = np.vstack([rng.randn(400, 2) * 0.5 + [0, 0],
                   rng.randn(100, 2) * 2.0 + [2, 2]])
    y = np.array([0] * 400 + [1] * 100)
    return X, y


print(f'{"seed":>5s} {"noise/500":>10s} {"% of all":>9s} {"% of sparse":>12s} {"ARI":>9s}')
print('-' * 50)
rows = []
for seed in range(10):
    X, y = build_d2(seed)
    lab = hdbscan.HDBSCAN(min_cluster_size=10).fit_predict(X)
    noise = lab == -1
    a = ari(y, lab)
    rows.append((noise.sum(), 100 * noise.sum() / 500,
                 100 * noise[y == 1].sum() / 100, a))
    print(f'{seed:5d} {noise.sum():10d} {100*noise.sum()/500:8.1f}% '
          f'{100*noise[y==1].sum()/100:11.1f}% {a:9.4f}')

a = np.array(rows)
print()
print(f'10-seed mean noise      : {a[:,0].mean():.0f}/500 '
      f'({a[:,1].mean():.1f}% +/- {a[:,1].std():.1f})')
print(f'10-seed mean sparse lost: {a[:,2].mean():.1f}% +/- {a[:,2].std():.1f}')
print(f'10-seed mean ARI        : {a[:,3].mean():+.4f} +/- {a[:,3].std():.4f}')
print(f'trials with ARI > 0.5   : {(a[:,3] > 0.5).sum()}/10')
print()
print('Paper intro claims : 429/500 noise (85.8%), ARI -0.113')
print('Paper Table 1 says : HDBSCAN D2 ARI = 0.004 +/- 0.245')
worst = int(np.argmin(a[:, 3]))
print(f'closest single seed: seed {worst}, {int(a[worst,0])}/500 noise, ARI {a[worst,3]:+.4f}')
