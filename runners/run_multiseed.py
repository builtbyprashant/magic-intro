"""
Multi-seed benchmark: MAGIC vs K-means, GMM, HDBSCAN across 14 datasets.

Seeds 0-9 for both data generation (synthetic) and model initialization.
Reports mean and standard deviation of ARI across the 10 seeds.

Datasets:
  D1–D9 : synthetic (varied per session summary configs)
  D4    : UCI Wine (real)
  D5    : UCI Breast Cancer (real)
  D10   : Ecoli (bioinformatics, 336x7, K=8)
  D11   : Dermatology (clinical bioinformatics, 366x34, K=6)
  D12   : Pima Diabetes (healthcare ops, 768x8, K=2)
  D13   : Heart Disease (healthcare ops, 303x13, K=2)
  D14   : German Credit (fraud/financial tabular, 1000x20, K=2)
"""

import sys, os, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
from sklearn.datasets import (make_moons, make_circles, make_blobs,
                               load_wine, load_breast_cancer, fetch_openml)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import hdbscan

from magic_clustering import MAGIC, compute_metrics

SEEDS = list(range(10))


# -----------------------------------------------------------------------
# Dataset builders
# -----------------------------------------------------------------------

def build_synthetic(seed):
    """Build all synthetic datasets for a given random seed."""
    rng = np.random.RandomState(seed)
    datasets = []

    # D1: Separated Gaussians (3 clusters)
    X = np.vstack([rng.randn(100,2)+[0,0], rng.randn(100,2)+[8,0], rng.randn(100,2)+[4,7]])
    y = np.array([0]*100+[1]*100+[2]*100)
    datasets.append(('D1: Separated Gaussians', X, y, 3))

    # D2: Unequal Density (2 clusters: tight + loose)
    X = np.vstack([rng.randn(400,2)*0.5+[0,0], rng.randn(100,2)*2.0+[2,2]])
    y = np.array([0]*400+[1]*100)
    datasets.append(('D2: Unequal Density', X, y, 2))

    # D3: Non-Gaussian Crescents
    X, y = make_moons(n_samples=400, noise=0.08, random_state=seed)
    datasets.append(('D3: Crescents', X, y, 2))

    # D6: Two Moons (tighter)
    X, y = make_moons(n_samples=600, noise=0.05, random_state=seed)
    datasets.append(('D6: Two Moons', X, y, 2))

    # D7: Concentric Circles
    X, y = make_circles(n_samples=600, noise=0.05, factor=0.4, random_state=seed)
    datasets.append(('D7: Concentric Circles', X, y, 2))

    # D8: Anisotropic Blobs
    T = np.array([[0.6,-0.6],[-0.4,0.8]])
    X_base, y = make_blobs(n_samples=600, centers=3, random_state=seed)
    datasets.append(('D8: Anisotropic Blobs', X_base @ T, y, 3))

    # D9: Variable-Density Blobs
    X = np.vstack([rng.randn(300,2)*0.3+[0,0], rng.randn(200,2)*1.0+[6,0], rng.randn(100,2)*2.5+[3,5]])
    y = np.array([0]*300+[1]*200+[2]*100)
    datasets.append(('D9: Variable-Density Blobs', X, y, 3))

    return datasets


def load_real_datasets():
    """Load all real-world datasets once (data is fixed across seeds)."""
    real = []

    # D4: UCI Wine
    wine = load_wine()
    real.append(('D4: UCI Wine', StandardScaler().fit_transform(wine.data), wine.target, 3))

    # D5: UCI Breast Cancer
    bc = load_breast_cancer()
    real.append(('D5: Breast Cancer', StandardScaler().fit_transform(bc.data), bc.target, 2))

    # D10: Ecoli (bioinformatics, K=8)
    try:
        ecoli = fetch_openml(name='ecoli', version=1, as_frame=False, parser='auto')
        X = StandardScaler().fit_transform(ecoli.data.astype(float))
        y = LabelEncoder().fit_transform(ecoli.target)
        real.append(('D10: Ecoli', X, y, 8))
        print('  [OK] D10: Ecoli loaded')
    except Exception as e:
        print(f'  [WARN] D10 Ecoli failed: {e}')

    # D11: Dermatology (clinical bioinformatics, K=6)
    try:
        derm = fetch_openml(name='dermatology', version=1, as_frame=False, parser='auto')
        X = derm.data.astype(float)
        mask = ~np.isnan(X).any(axis=1)
        X, y_raw = X[mask], derm.target[mask]
        X = StandardScaler().fit_transform(X)
        y = LabelEncoder().fit_transform(y_raw)
        real.append(('D11: Dermatology', X, y, 6))
        print('  [OK] D11: Dermatology loaded')
    except Exception as e:
        print(f'  [WARN] D11 Dermatology failed: {e}')

    # D12: Pima Diabetes (healthcare ops, K=2)
    try:
        diab = fetch_openml(name='diabetes', version=1, as_frame=False, parser='auto')
        X = StandardScaler().fit_transform(diab.data.astype(float))
        y = LabelEncoder().fit_transform(diab.target)
        real.append(('D12: Pima Diabetes', X, y, 2))
        print('  [OK] D12: Pima Diabetes loaded')
    except Exception as e:
        print(f'  [WARN] D12 Pima Diabetes failed: {e}')

    # D13: Heart Disease (healthcare ops, K=2) — mixed numeric/categorical
    try:
        from sklearn.preprocessing import OrdinalEncoder
        heart = fetch_openml(name='heart-c', version=1, as_frame=True, parser='auto')
        df = heart.frame
        target_col = heart.target_names[0]
        X_df = df.drop(columns=[target_col])
        num_cols = X_df.select_dtypes(include='number').columns.tolist()
        cat_cols = X_df.select_dtypes(exclude='number').columns.tolist()
        X_num = X_df[num_cols].values.astype(float)
        X_cat = OrdinalEncoder().fit_transform(X_df[cat_cols]) if cat_cols else np.empty((len(X_df), 0))
        X_raw = np.hstack([X_num, X_cat])
        mask = ~np.isnan(X_raw).any(axis=1)
        X_raw = X_raw[mask]
        y_raw = df[target_col].values[mask]
        X = StandardScaler().fit_transform(X_raw)
        y = LabelEncoder().fit_transform(y_raw)
        real.append(('D13: Heart Disease', X, y, 2))
        print('  [OK] D13: Heart Disease loaded')
    except Exception as e:
        print(f'  [WARN] D13 Heart Disease failed: {e}')

    # D14: German Credit (fraud/financial tabular, K=2)
    try:
        credit = fetch_openml(name='credit-g', version=1, as_frame=True, parser='auto')
        from sklearn.preprocessing import OrdinalEncoder
        df = credit.frame
        X_df = df.drop(columns=[credit.target_names[0]])
        num_cols = X_df.select_dtypes(include='number').columns
        cat_cols = X_df.select_dtypes(exclude='number').columns
        X_num = X_df[num_cols].values.astype(float)
        X_cat = OrdinalEncoder().fit_transform(X_df[cat_cols]) if len(cat_cols) > 0 else np.empty((len(X_df),0))
        X = StandardScaler().fit_transform(np.hstack([X_num, X_cat]))
        y = LabelEncoder().fit_transform(credit.target)
        real.append(('D14: German Credit', X, y, 2))
        print('  [OK] D14: German Credit loaded')
    except Exception as e:
        print(f'  [WARN] D14 German Credit failed: {e}')

    return real


# -----------------------------------------------------------------------
# Single-seed run for one dataset
# -----------------------------------------------------------------------

def run_one(X, y, K, model_seed, hdbscan_mcs=10):
    results = {}

    magic = MAGIC(n_clusters=K, random_state=model_seed)
    results['MAGIC'] = compute_metrics(X, magic.fit_predict(X, y), y)['ari']

    km = KMeans(n_clusters=K, random_state=model_seed, n_init=10)
    results['K-means'] = compute_metrics(X, km.fit_predict(X), y)['ari']

    gmm = GaussianMixture(n_components=K, random_state=model_seed)
    results['GMM'] = compute_metrics(X, gmm.fit_predict(X), y)['ari']

    hdb = hdbscan.HDBSCAN(min_cluster_size=hdbscan_mcs)
    results['HDBSCAN'] = compute_metrics(X, hdb.fit_predict(X), y)['ari']

    return results


def hdbscan_mcs_for(tag):
    if 'D5' in tag or 'Breast' in tag or 'Diabetes' in tag:
        return 20
    if 'D6' in tag or 'D7' in tag or 'D8' in tag or 'Two Moons' in tag or 'Circle' in tag or 'Aniso' in tag:
        return 15
    if 'Ecoli' in tag:
        return 8
    if 'Dermatology' in tag:
        return 10
    if 'Heart' in tag:
        return 10
    if 'Credit' in tag:
        return 15
    return 10


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print('Loading real datasets...')
    real_datasets = load_real_datasets()

    # Accumulate results: {tag: {algo: [ari_seed0, ari_seed1, ...]}}
    all_results = {}

    print('\nRunning synthetic datasets (10 seeds each — data + model vary)...')
    for seed in SEEDS:
        for tag, X, y, K in build_synthetic(seed):
            if tag not in all_results:
                all_results[tag] = {'MAGIC':[], 'K-means':[], 'GMM':[], 'HDBSCAN':[]}
            mcs = hdbscan_mcs_for(tag)
            r = run_one(X, y, K, model_seed=seed, hdbscan_mcs=mcs)
            for algo, ari in r.items():
                all_results[tag][algo].append(ari)
        if (seed+1) % 5 == 0:
            print(f'  ... seed {seed+1}/10 done')

    print('\nRunning real datasets (10 model seeds, fixed data)...')
    for tag, X, y, K in real_datasets:
        if tag not in all_results:
            all_results[tag] = {'MAGIC':[], 'K-means':[], 'GMM':[], 'HDBSCAN':[]}
        mcs = hdbscan_mcs_for(tag)
        for seed in SEEDS:
            r = run_one(X, y, K, model_seed=seed, hdbscan_mcs=mcs)
            for algo, ari in r.items():
                all_results[tag][algo].append(ari)
        print(f'  [done] {tag}')

    # Print results table
    algos = ['MAGIC', 'K-means', 'GMM', 'HDBSCAN']
    W = 90
    print(f'\n\n{"="*W}')
    print('  MEAN ARI ACROSS 10 SEEDS')
    print('  Synthetic D1-D9: mean over 10 different dataset instances (data seed = model seed)')
    print('  Real D4,D5,D10-D14: fixed data, mean over 10 model initialization seeds')
    print(f'{"="*W}')
    print(f'{"Dataset":<34} {"MAGIC":>8} {"K-means":>8} {"GMM":>8} {"HDBSCAN":>9}  {"MAGIC-KM":>9}  {"MAGIC-GMM":>10}')
    print(f'{"-"*W}')

    dataset_order = [
        'D1: Separated Gaussians', 'D2: Unequal Density', 'D3: Crescents',
        'D4: UCI Wine', 'D5: Breast Cancer',
        'D6: Two Moons', 'D7: Concentric Circles', 'D8: Anisotropic Blobs',
        'D9: Variable-Density Blobs',
        'D10: Ecoli', 'D11: Dermatology', 'D12: Pima Diabetes',
        'D13: Heart Disease', 'D14: German Credit',

    ]

    print()
    print('  mean +/- std per dataset (same runs as the table above)')
    print(f'{"-"*W}')
    for tag in dataset_order:
        if tag not in all_results:
            continue
        r = all_results[tag]
        cells = ' '.join('%-16s' % ('%.3f+/-%.3f' % (float(np.mean(r[a])), float(np.std(r[a]))))
                         for a in algos)
        print(f'{tag:<30} {cells}')
    print(f'{"-"*W}')
    print()

    for tag in dataset_order:
        if tag not in all_results:
            continue
        r = all_results[tag]
        means = {a: float(np.mean(r[a])) for a in algos}
        best = max(means.values())
        def fmt(v, a):
            s = f'{v:.4f}'
            return f'*{s}' if abs(v - best) < 0.0005 else f' {s}'
        magic_km = means['MAGIC'] - means['K-means']
        magic_gmm = means['MAGIC'] - means['GMM']
        print(f'{tag:<34}'
              f' {fmt(means["MAGIC"],"MAGIC"):>9}'
              f' {fmt(means["K-means"],"K-means"):>9}'
              f' {fmt(means["GMM"],"GMM"):>9}'
              f' {fmt(means["HDBSCAN"],"HDBSCAN"):>9}'
              f'  {magic_km:>+9.4f}'
              f'  {magic_gmm:>+10.4f}')

    # Ablation: MAGIC variants on key real datasets
    ablation_tags = ['D2: Unequal Density', 'D3: Crescents', 'D4: UCI Wine',
                     'D5: Breast Cancer', 'D10: Ecoli', 'D11: Dermatology',
                     'D12: Pima Diabetes', 'D13: Heart Disease', 'D14: German Credit']

    print(f'\n\n{"="*W}')
    print('  ABLATION: MEAN ARI ACROSS 10 SEEDS')
    print(f'{"="*W}')
    print(f'{"Dataset":<34} {"Full":>8} {"-Density":>9} {"-Centroid":>10} {"Gauss-only":>11}')
    print(f'{"-"*W}')

    ablation_variants = [
        ('Full',        dict(alpha_g=1, alpha_d=1, alpha_c=1)),
        ('-Density',    dict(alpha_g=1, alpha_d=0, alpha_c=1)),
        ('-Centroid',   dict(alpha_g=1, alpha_d=1, alpha_c=0)),
        ('Gauss-only',  dict(alpha_g=1, alpha_d=0, alpha_c=0)),
    ]

    # Re-run ablation with multi-seed
    for tag in ablation_tags:
        if tag not in all_results:
            continue
        abl = {name: [] for name, _ in ablation_variants}

        # Synthetic: vary data seed
        if tag in ['D2: Unequal Density', 'D3: Crescents']:
            for seed in SEEDS:
                syn = {t: (X, y, K) for t, X, y, K in build_synthetic(seed)}
                if tag not in syn:
                    continue
                X, y, K = syn[tag]
                for name, kw in ablation_variants:
                    m = MAGIC(n_clusters=K, random_state=seed, **kw)
                    abl[name].append(compute_metrics(X, m.fit_predict(X,y), y)['ari'])
        else:
            # Real: fixed data, vary model seed
            real_map = {t: (X, y, K) for t, X, y, K in real_datasets}
            if tag not in real_map:
                continue
            X, y, K = real_map[tag]
            for seed in SEEDS:
                for name, kw in ablation_variants:
                    m = MAGIC(n_clusters=K, random_state=seed, **kw)
                    abl[name].append(compute_metrics(X, m.fit_predict(X,y), y)['ari'])

        means_abl = {name: float(np.mean(abl[name])) for name, _ in ablation_variants}
        base = means_abl['Full']
        deltas = {name: means_abl[name] - base for name, _ in ablation_variants[1:]}
        print(f'{tag:<34}'
              f' {base:>8.4f}'
              f' {deltas["-Density"]:>+9.4f}'
              f' {deltas["-Centroid"]:>+10.4f}'
              f' {deltas["Gauss-only"]:>+11.4f}')


if __name__ == '__main__':
    main()
