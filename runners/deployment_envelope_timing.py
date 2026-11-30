"""Does MAGIC converge in under a tenth of a second across the claimed envelope?

The deployment section claims windows "representative of command-centre scale
(n = 500-2000, d = 10-30)" converge in under a tenth of a second on a commodity
CPU. runtime_cpu.txt only covers d=2 and d=10, so the upper half of that
dimensionality range rested on nothing. This closes the gap.

Timing convention matches runtime_cpu.txt: the one-time process warm-up
(BLAS threadpool plus lazy imports, several seconds) is paid once per process
rather than once per window, so it is excluded by warming before the clock
starts. Timing it inside the first measurement is the classic way to report a
one-second fit for a fifty-millisecond operation.
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from magic_clustering import MAGIC

SEEDS = range(10)
BUDGET = 0.1
GRID = [(500, 2, 2), (500, 10, 3), (2000, 10, 3),
        (2000, 20, 3), (500, 30, 3), (2000, 30, 3)]


def warm():
    X, _ = make_blobs(n_samples=400, n_features=4, centers=3, random_state=99)
    X = StandardScaler().fit_transform(X)
    for _ in range(3):
        MAGIC(n_clusters=3, random_state=0).fit(X)


def main():
    warm()
    print('warm process; one-time initialisation excluded, as in runtime_cpu.txt')
    print('budget: %.2f s per window, %d seeds per configuration' % (BUDGET, len(SEEDS)))
    print()
    print('%-22s %9s %9s %9s %7s %8s  %s'
          % ('window', 'mean s', 'max s', 'min s', 'iters', 'x mixture',
             'within budget'))
    print('-' * 86)

    worst = 0.0
    rows, ratios = [], []
    for n, d, K in GRID:
        ts, its, refs = [], [], []
        for seed in SEEDS:
            X, _ = make_blobs(n_samples=n, n_features=d, centers=K,
                              random_state=seed)
            X = StandardScaler().fit_transform(X)
            # the yardstick: a mixture fit on the same window, timed in the
            # same process, so machine load moves both together
            g0 = time.perf_counter()
            GaussianMixture(n_components=K, random_state=seed).fit(X)
            refs.append(time.perf_counter() - g0)
            m = MAGIC(n_clusters=K, random_state=seed)
            t0 = time.perf_counter()
            m.fit(X)
            ts.append(time.perf_counter() - t0)
            its.append(m.n_iter_)
        worst = max(worst, max(ts))
        ratio = float(np.mean(ts) / np.mean(refs)) if np.mean(refs) else float('nan')
        ratios.append(ratio)
        rows.append((n, d, max(ts)))
        print('%-22s %9.3f %9.3f %9.3f %7.1f %8.2f  %s'
              % ('%d pts, %d-D' % (n, d), np.mean(ts), max(ts), min(ts),
                 np.mean(its), ratio, 'yes' if max(ts) < BUDGET else 'NO'))

    print()
    print('worst case across the whole claimed envelope: %.3f s' % worst)
    inside = [r for r in rows if 500 <= r[0] <= 2000 and 10 <= r[1] <= 30]
    print('within the paper\'s stated range (n 500-2000, d 10-30): worst %.3f s'
          % max(r[2] for r in inside))
    print()
    print('cost relative to a mixture fit on the same windows: mean %.2fx,'
          % float(np.mean(ratios)))
    print('range %.2fx to %.2fx. This ratio is the reproducible quantity: both'
          % (float(np.min(ratios)), float(np.max(ratios))))
    print('methods slow down together, so load cancels out of it.')
    print()
    if worst < BUDGET:
        print('RESULT: the claim holds on this machine. Worst point %.3f s,'
              % worst)
        print('        %.0f%% under the stated budget. That is a real but not'
              % (100 * (BUDGET - worst) / BUDGET))
        print('        generous margin: the claim is tied to the CPU named in')
        print('        the paper, and a slower or busier machine can breach it.')
    else:
        print('RESULT: the absolute budget is breached on this machine at'
              ' %.3f s.' % worst)
        print('        Before concluding the paper is wrong, check the ratio')
        print('        above. If it is in line with the frozen run, the method')
        print('        has not changed and this machine is simply slower or')
        print('        busier; re-run on an idle machine. A ratio that has also')
        print('        moved is the case that indicts the code.')
    print()
    print('Independently, the real datasets already reach d=34 (Dermatology,')
    print('358x34) at 60.6 ms in runtime_vs_baselines.txt, which is')
    print('consistent with the figures above.')


if __name__ == '__main__':
    main()
