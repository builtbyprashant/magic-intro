"""Were HDBSCAN's per-dataset min_cluster_size values tuned on ARI?

The paper concedes that min_cluster_size is set per dataset and that this is the
only per-dataset hyperparameter any method receives. A reviewer can reasonably
ask whether those values were picked by looking at the ARI they produced, which
would make the comparison self-serving in HDBSCAN's favour. The git history is a
single squashed commit and the selection function is a bare lookup table, so
there is no provenance record to appeal to.

This settles it from the outside instead. For every dataset we sweep
min_cluster_size across the whole plausible range and ask where the value the
benchmark actually uses sits in that ranking. If the chosen values were tuned on
ARI they would sit at or near the top on most datasets, and an oracle that picks
the best value per dataset would gain almost nothing over them.

Protocol matches run_multiseed.py exactly: same generators, same seeds, same
preprocessing, HDBSCAN defaults other than min_cluster_size.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import numpy as np
import hdbscan
from sklearn.metrics import adjusted_rand_score

from run_multiseed import build_synthetic, load_real_datasets, hdbscan_mcs_for, SEEDS

GRID = list(range(5, 31))
ORDER = ['D1: Separated Gaussians', 'D2: Unequal Density', 'D3: Crescents',
         'D4: UCI Wine', 'D5: Breast Cancer', 'D6: Two Moons',
         'D7: Concentric Circles', 'D8: Anisotropic Blobs',
         'D9: Variable-Density Blobs', 'D10: Ecoli', 'D11: Dermatology',
         'D12: Pima Diabetes', 'D13: Heart Disease', 'D14: German Credit']


def ari_at(X, y, mcs):
    labels = hdbscan.HDBSCAN(min_cluster_size=mcs).fit_predict(X)
    return adjusted_rand_score(y, labels)


def main():
    print('Sweeping min_cluster_size over %d..%d on all 14 datasets.'
          % (GRID[0], GRID[-1]))
    print('Synthetic: mean over %d seeds (data regenerated per seed).' % len(SEEDS))
    print('Real: HDBSCAN is deterministic on fixed data, so one fit per value.')
    print()

    curves = {}
    sizes = {}

    for tag, X, y, K in load_real_datasets():
        curves[tag] = np.array([ari_at(X, y, m) for m in GRID])
        _, counts = np.unique(y, return_counts=True)
        sizes[tag] = (len(X), K, int(counts.min()))

    acc = {}
    for seed in SEEDS:
        for tag, X, y, K in build_synthetic(seed):
            acc.setdefault(tag, []).append([ari_at(X, y, m) for m in GRID])
            if tag not in sizes:
                _, counts = np.unique(y, return_counts=True)
                sizes[tag] = (len(X), K, int(counts.min()))
    for tag, runs in acc.items():
        curves[tag] = np.array(runs).mean(axis=0)

    print('%-28s %5s %4s %6s   %6s %6s   %6s %6s   %s'
          % ('dataset', 'n', 'K', 'small', 'chosen', 'ARI', 'best', 'ARI', 'rank of chosen'))
    print('-' * 104)

    chosen_aris, best_aris, ranks, at_top = [], [], [], 0
    for tag in ORDER:
        c = curves[tag]
        mcs = hdbscan_mcs_for(tag)
        i = GRID.index(mcs)
        j = int(np.argmax(c))
        # rank 1 = highest ARI in the sweep; ties share the better rank
        rank = int((c > c[i] + 1e-12).sum()) + 1
        n, K, smallest = sizes[tag]
        chosen_aris.append(c[i])
        best_aris.append(c[j])
        ranks.append(rank)
        if rank == 1:
            at_top += 1
        print('%-28s %5d %4d %6d   %6d %6.3f   %6d %6.3f   %2d of %d'
              % (tag, n, K, smallest, mcs, c[i], GRID[j], c[j], rank, len(GRID)))

    chosen_mean = float(np.mean(chosen_aris))
    best_mean = float(np.mean(best_aris))
    print()
    print('HDBSCAN mean ARI at the values the paper uses : %.3f' % chosen_mean)
    print('HDBSCAN mean ARI under a per-dataset ARI oracle: %.3f' % best_mean)
    print('Headroom the chosen values leave on the table  : %.3f ARI' % (best_mean - chosen_mean))
    print('Datasets where the chosen value is the best one: %d of %d' % (at_top, len(ORDER)))
    print('Median rank of the chosen value                : %.1f of %d'
          % (float(np.median(ranks)), len(GRID)))
    print()

    if best_mean - chosen_mean > 0.02 and at_top <= len(ORDER) // 3:
        print('VERDICT: the values were not selected to maximise ARI. An oracle')
        print('         tuning min_cluster_size per dataset on the labels beats')
        print('         them by %.3f mean ARI, so the reported comparison is not' % (best_mean - chosen_mean))
        print('         one in which HDBSCAN was given its best case.')
    else:
        print('VERDICT: the chosen values sit close to the ARI-optimal ones. The')
        print('         paper should NOT claim they were set without reference to')
        print('         ARI, because this sweep cannot rule that out.')


if __name__ == '__main__':
    main()
