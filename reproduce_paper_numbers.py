"""Single source of truth for the camera-ready paper
"MAGIC: Multi-Affinity Gaussian Iterative Clustering".

Reads every number quoted in the camera-ready out of the frozen result files in
results/ and asserts each one matches the value printed on the page. Exit code 0
iff every checkable number matches, non-zero otherwise.

    python reproduce_paper_numbers.py          # standard library only, no install

Number families and their single source:
  1. Table 1, the five selected rows        -> results/multiseed_14datasets.txt
                                               results/baselines_dbscan.txt
  2. Table 2, all fourteen rows with std    -> the same two files
  3. Win and loss records, GMM margin       -> derived from the four-decimal block
  4. Ablation deltas                        -> the ten-seed ablation block
  5. HDBSCAN on D2: noise, sparse lost, ARI -> results/hdbscan_noise_d2.txt
  6. Appendix provenance: 0.441, 0.565,     -> results/hdbscan_mcs_provenance.txt
     0.560, rank 5.5 of 26, D10 22nd           and the table above
  7. Timing envelope, worst case            -> results/deployment_envelope.txt

A derived number is recomputed here from the frozen values rather than copied, so a
reader can see the arithmetic as well as the measurement.
"""
from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).parent
RES = HERE / 'results'
checks: list[tuple[bool, str, str, str]] = []


def check(label: str, got, paper) -> None:
    """Record one comparison between this repo and the printed page."""
    ok = str(got) == str(paper)
    checks.append((ok, label, str(got), str(paper)))


def read(name: str) -> str:
    return (RES / name).read_text(encoding='utf-8', errors='ignore')


# ---------------------------------------------------------------- parsing ----
MULTISEED = read('multiseed_14datasets.txt')
DBSCAN_TXT = read('baselines_dbscan.txt')
NOISE = read('hdbscan_noise_d2.txt')
MCS = read('hdbscan_mcs_provenance.txt')
ENVELOPE = read('deployment_envelope.txt')


def mean_std_rows() -> dict[str, tuple[str, ...]]:
    """The 'mean +/- std per dataset' block: MAGIC, K-means, GMM, HDBSCAN."""
    out = {}
    for m in re.finditer(
            r'^(D\d+): .*?(-?\d\.\d{3})\+/-(\d\.\d{3})\s+(-?\d\.\d{3})\+/-(\d\.\d{3})\s+'
            r'(-?\d\.\d{3})\+/-(\d\.\d{3})\s+(-?\d\.\d{3})\+/-(\d\.\d{3})',
            MULTISEED, re.M):
        out[m.group(1)] = m.groups()[1:]
    return out


def four_dp_rows() -> dict[str, tuple[float, ...]]:
    """The four-decimal block: MAGIC, K-means, GMM, HDBSCAN, and the two deltas."""
    out = {}
    for m in re.finditer(
            r'^(D\d+): [A-Za-z0-9 ()\-]+?\s+\*?(-?\d\.\d{4})\s+\*?(-?\d\.\d{4})\s+'
            r'\*?(-?\d\.\d{4})\s+\*?(-?\d\.\d{4})\s+([+-]\d\.\d{4})\s+([+-]\d\.\d{4})',
            MULTISEED, re.M):
        out[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    return out


def ablation_rows() -> dict[str, tuple[float, ...]]:
    """The ten-seed ablation block: Full, -Density, -Centroid, Gauss-only."""
    block = MULTISEED.split('ABLATION: MEAN ARI ACROSS 10 SEEDS')[1]
    out = {}
    for m in re.finditer(
            r'^(D\d+): [A-Za-z0-9 ()\-]+?\s+(-?\d\.\d{4})\s+([+-]\d\.\d{4})\s+'
            r'([+-]\d\.\d{4})\s+([+-]\d\.\d{4})', block, re.M):
        out[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    return out


def dbscan_rows() -> dict[str, str]:
    out = {}
    for m in re.finditer(r'^\s+(D\d+): [A-Za-z0-9 ()\-]+?\s+([+-]\d\.\d{4})', DBSCAN_TXT, re.M):
        out[m.group(1)] = '%.3f' % float(m.group(2))
    for m in re.finditer(r'^\s+(D\d+): [A-Za-z0-9 ()\-]+?\s+N/A', DBSCAN_TXT, re.M):
        out[m.group(1)] = 'N/A'
    return out


MS, FOUR, ABL, DB = mean_std_rows(), four_dp_rows(), ablation_rows(), dbscan_rows()

# --------------------------------------------------- 1. Table 1, five rows ----
# paper: Dataset | MAGIC | K-means | GMM | DBSCAN | HDBSCAN
TABLE1 = {
    'D2':  ('0.869', '0.678', '0.879', '0.346', '0.004'),
    'D8':  ('0.813', '0.732', '0.853', '0.349', '0.768'),
    'D9':  ('0.966', '0.898', '0.967', '0.680', '0.900'),
    'D10': ('0.642', '0.505', '0.649', '0.455', '0.038'),
    'D7':  ('-0.002', '-0.002', '-0.001', '0.537', '1.000'),
}
for d, (magic, km, gmm, db, hdb) in TABLE1.items():
    got = MS[d]
    check('Table 1 %s MAGIC' % d, got[0], magic)
    check('Table 1 %s K-means' % d, got[2], km)
    check('Table 1 %s GMM' % d, got[4], gmm)
    check('Table 1 %s HDBSCAN' % d, got[6], hdb)
    check('Table 1 %s DBSCAN' % d, DB[d], db)

# ------------------------------------------- 2. Table 2, all fourteen rows ----
TABLE2 = {
    'D1':  ('0.999', '0.003', '0.999', '0.003', '0.999', '0.003', '0.523', '1.000', '0.001'),
    'D2':  ('0.869', '0.023', '0.678', '0.025', '0.879', '0.025', '0.346', '0.004', '0.245'),
    'D3':  ('0.474', '0.024', '0.251', '0.015', '0.490', '0.019', '0.138', '0.989', '0.010'),
    'D4':  ('0.899', '0.005', '0.899', '0.005', '0.889', '0.016', '0.399', '0.233', '0.000'),
    'D5':  ('0.727', '0.003', '0.660', '0.008', '0.772', '0.003', 'N/A',   '0.000', '0.000'),
    'D6':  ('0.471', '0.012', '0.251', '0.010', '0.506', '0.011', '0.097', '1.000', '0.000'),
    'D7':  ('-0.002', '0.000', '-0.002', '0.000', '-0.001', '0.000', '0.537', '1.000', '0.000'),
    'D8':  ('0.813', '0.219', '0.732', '0.256', '0.853', '0.209', '0.349', '0.768', '0.239'),
    'D9':  ('0.966', '0.008', '0.898', '0.019', '0.967', '0.009', '0.680', '0.900', '0.042'),
    'D10': ('0.642', '0.002', '0.505', '0.011', '0.649', '0.010', '0.455', '0.038', '0.000'),
    'D11': ('0.710', '0.056', '0.726', '0.059', '0.729', '0.049', '0.401', '0.241', '0.000'),
    'D12': ('0.105', '0.002', '0.115', '0.001', '0.058', '0.027', '0.136', '0.000', '0.000'),
    'D13': ('0.199', '0.062', '0.400', '0.003', '0.188', '0.099', '0.024', '0.000', '0.000'),
    'D14': ('-0.029', '0.003', '-0.000', '0.000', '-0.019', '0.004', '0.055', '0.003', '0.000'),
}
for d, row in TABLE2.items():
    got = MS[d]
    for i, who in enumerate(('MAGIC', 'K-means', 'GMM', 'HDBSCAN')):
        src = i * 2 if i < 3 else 6
        paper_mean, paper_std = (row[0], row[1]) if i == 0 else (
            (row[2], row[3]) if i == 1 else ((row[4], row[5]) if i == 2 else (row[7], row[8])))
        check('Table 2 %s %s mean' % (d, who), got[src], paper_mean)
        check('Table 2 %s %s std' % (d, who), got[src + 1], paper_std)
    check('Table 2 %s DBSCAN' % d, DB[d], row[6])

# ------------------------------------- 3. win and loss records, GMM margin ----
ahead = sum(1 for v in FOUR.values() if v[4] > 0)
tied = sum(1 for v in FOUR.values() if v[4] == 0)
behind = sum(1 for v in FOUR.values() if v[4] < 0)
check('vs K-means, ahead', ahead, 7)
check('vs K-means, tied', tied, 3)
check('vs K-means, behind', behind, 4)

gmm_ahead = sum(1 for v in FOUR.values() if v[5] < 0)
gmm_tie = sum(1 for v in FOUR.values() if v[5] == 0)
check('GMM ahead of MAGIC on', gmm_ahead, 10)
check('exact ties with GMM', gmm_tie, 1)
margins = [-v[5] for v in FOUR.values() if v[5] < 0]
check('median GMM margin', '%.3f' % statistics.median(margins), '0.013')

# ----------------------------------------------------- 4. ablation deltas ----
check('ablation, remove centroid on D2', '%.3f' % abs(ABL['D2'][2]), '0.012')
check('ablation, remove centroid on D3', '%.3f' % ABL['D3'][2], '0.025')
check('ablation, remove density on D2', '%.3f' % ABL['D2'][1], '-0.002')

# -------------------------------------------------- 5. HDBSCAN on D2 ----------
noise = re.search(r'10-seed mean noise\s*:\s*(\d+)/500 \((\d+\.\d)%', NOISE)
sparse = re.search(r'10-seed mean sparse lost:\s*(\d+\.\d)%', NOISE)
ari = re.search(r'10-seed mean ARI\s*:\s*\+(\d\.\d{4}) \+/- (\d\.\d{4})', NOISE)
over = re.search(r'trials with ARI > 0\.5\s*:\s*(\d+)/10', NOISE)
check('D2 noise, mean points of 500', noise.group(1), '320')
check('D2 sparse cluster lost', sparse.group(1) + '%', '94.5%')
check('D2 mean ARI', '%.3f' % float(ari.group(1)), '0.004')
check('D2 ARI standard deviation', '%.3f' % float(ari.group(2)), '0.245')
check('D2 seeds clearing ARI 0.5', over.group(1), '1')

# --------------------------------------- 6. appendix provenance figures -------
chosen = re.search(r'at the values the paper uses\s*:\s*(\d\.\d{3})', MCS)
oracle = re.search(r'under a per-dataset ARI oracle:\s*(\d\.\d{3})', MCS)
rank = re.search(r'Median rank of the chosen value\s*:\s*(\d\.\d) of (\d+)', MCS)
d10 = re.search(r'D10: Ecoli.*?(\d+) of (\d+)', MCS)
check('HDBSCAN mean at chosen values', chosen.group(1), '0.441')
check('HDBSCAN mean under an oracle', oracle.group(1), '0.565')
check('median rank of the chosen value', rank.group(1), '5.5')
check('out of how many values', rank.group(2), '26')
check('D10 rank of the chosen value', d10.group(1), '22')
magic_mean = statistics.mean(float(MS[d][0]) for d in MS)
check('MAGIC mean across the fourteen', '%.3f' % magic_mean, '0.560')

# ----------------------------------------------------- 7. timing envelope ----
worst = re.search(r'worst case across the whole claimed envelope:\s*(\d\.\d{3}) s', ENVELOPE)
check('timing envelope, worst case', worst.group(1) + ' s', '0.063 s')
check('envelope covers n = 500 to 2000', bool(re.search(r'2000 pts', ENVELOPE)), 'True')
check('envelope covers d = 30', bool(re.search(r'30-D', ENVELOPE)), 'True')

# ------------------------------------------------------------- reporting ----
failed = [c for c in checks if not c[0]]
width = max(len(c[1]) for c in checks)
for ok, label, got, paper in checks:
    if not ok:
        print('MISMATCH  %-*s  repo %-9s  paper %s' % (width, label, got, paper))
print()
print('%d of %d numbers match the camera-ready.' % (len(checks) - len(failed), len(checks)))
if failed:
    print('%d do not. The paper and this repository disagree; the repository is the record.'
          % len(failed))
sys.exit(1 if failed else 0)
