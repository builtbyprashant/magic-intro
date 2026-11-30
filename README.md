# MAGIC: Multi-Affinity Gaussian Iterative Clustering

Frozen results and verification for the camera-ready paper *MAGIC: Multi-Affinity Gaussian
Iterative Clustering*, New in Machine Learning (NewInML) workshop, NeurIPS 2026.

One command checks every number in the paper against the measurements that produced it:

```bash
python reproduce_paper_numbers.py     # standard library only, no install
```

## What this is, in 30 seconds

Clustering methods disagree about what a cluster is. K-means wants spheres of equal variance.
A Gaussian mixture allows ellipses but commits to a distribution. Density-connectivity methods
such as DBSCAN and HDBSCAN need no cluster count, but they judge density against one global
standard, so a cluster that is real but sparse can be written off as noise when another cluster
nearby is denser.

MAGIC fuses three affinities, a Gaussian fit, a density compatibility judged against each
cluster's **own** density profile, and centroid proximity, under weights that adapt across
iterations. On the benchmark built for exactly that failure, a tight cluster of 400 points
beside a loose cluster of 100, HDBSCAN discards a mean 94.5% of the sparse cluster and scores
ARI 0.004; MAGIC scores 0.869. A Gaussian mixture handles that row too, at 0.879, so the
advantage there is over the density-connectivity methods, not over every baseline.

The paper is equally clear about where this does not win. Across fourteen datasets MAGIC is
ahead of K-means on seven, tied on three and behind on four, and behind a Gaussian mixture on
ten, though by a median of 0.013 ARI. On concentric circles MAGIC's three affinities are all
functions of distance to a centroid or fit to one ellipsoid, and both clusters there share a
centroid, so MAGIC, K-means and the Gaussian mixture all score about zero while HDBSCAN
recovers the structure exactly. Those numbers are in Table 2 and are checked here.

## Contents

- [What is in this repository](#what-is-in-this-repository)
- [Reproducing the paper's numbers](#reproducing-the-papers-numbers)
- [What the runners do, and what they need](#what-the-runners-do-and-what-they-need)
- [Repository layout](#repository-layout)
- [Scope and honest limits](#scope-and-honest-limits)
- [Citation and licence](#citation-and-licence)

## What is in this repository

Two things: the **frozen outputs** of the runs the paper reports, four of the five carrying
the command, the commit and the environment that produced them in their header, with
`hdbscan_mcs_provenance.txt` carrying its sweep description instead, and a **verification script**
that reads those outputs and asserts every number printed in the camera-ready matches.

The measurement scripts that produced the outputs are in `runners/`, so the method of
measurement is on the record. The clustering implementation itself is not published here; the
algorithm is specified in full by Equations 1 and 2 together with the centroid, fusion
and weight-update rules in Section 3 of the paper.

## Reproducing the paper's numbers

```bash
git clone https://github.com/builtbyprashant/magic-intro
cd magic-intro
python reproduce_paper_numbers.py
```

It prints one line per disagreement and a final count, and exits non-zero if anything fails.
174 of 174 numbers currently match. `PAPER_NUMBERS.md` maps each number in the paper to the
file it comes from and the arithmetic that derives it.

The script needs only the Python standard library. It does no clustering: it reads the frozen
measurements, recomputes every derived quantity (win and loss records, the median margin, the
ablation deltas, MAGIC's mean across the fourteen datasets) and compares the result with the
printed page.

## What the runners do, and what they need

| Runner | Produces | What it measures |
|---|---|---|
| `runners/run_multiseed.py` | `results/multiseed_14datasets.txt` | the fourteen-dataset table, ten seeds, and the ten-seed ablation |
| `runners/verify_paper_table.py` | `results/baselines_dbscan.txt` | DBSCAN under a fixed heuristic, ε at the median fifth-nearest-neighbour distance |
| `runners/verify_429_claim.py` | `results/hdbscan_noise_d2.txt` | how much of the sparse cluster HDBSCAN discards on D2, per seed |
| `runners/hdbscan_mcs_provenance.py` | `results/hdbscan_mcs_provenance.txt` | whether the chosen `min_cluster_size` values favour HDBSCAN, swept 5 to 30 |
| `runners/deployment_envelope_timing.py` | `results/deployment_envelope.txt` | convergence time across n = 500–2000 and d = 10–30 |

**These runners import the clustering library, which is not in this repository, so they will
not execute here.** They are included because the paper's claims depend on how each number was
measured, and reading the measurement code is the only way to check that. The frozen outputs
they produced are complete, and the verification script works entirely from those.

## Repository layout

```
magic-intro/
├── reproduce_paper_numbers.py   one command, 174 assertions against the camera-ready
├── PAPER_NUMBERS.md             every paper number mapped to its source and arithmetic
├── results/                     the frozen outputs, four of them with a command and commit header
│   ├── multiseed_14datasets.txt     the fourteen-dataset table, ten seeds, and the ablation
│   ├── baselines_dbscan.txt         DBSCAN under the stated heuristic
│   ├── hdbscan_noise_d2.txt         HDBSCAN's noise fraction on D2, per seed
│   ├── hdbscan_mcs_provenance.txt   the min_cluster_size sweep behind the appendix
│   └── deployment_envelope.txt      convergence times across the claimed envelope
├── runners/                     the scripts that produced those outputs, for reading
└── LICENSE
```

## Scope and honest limits

The paper is a four-page introduction to the method, not a full evaluation. What it does not
establish is stated in it and is worth repeating here.

MAGIC does not beat the baselines overall. A Gaussian mixture leads on ten of fourteen
datasets, D2 among them, though where it leads its margin has median 0.013 ARI. The case
for the method does not rest on accuracy, nor on the mixed-density regime alone: it rests on
an architecture that weights structurally heterogeneous affinities, which admits a connectivity
term no single-distribution model can represent, and on those weights being an output
available without labels at inference.

Concentric circles are a hard wall: all three affinities are functions of distance to a centroid
or fit to one ellipsoid, and both clusters there share a centroid.

The clinical framing in Section 5 is motivation, not measurement. The paper times the method
across the deployment envelope it describes; it does not measure detection lead time against
threshold alerts, and says so.

The ablation uses the same ten seeds as the main table. A single-run ablation with different
deltas exists and is **not** what the paper reports; see the note at the end of
`PAPER_NUMBERS.md`.

## Citation and licence

Please cite the camera-ready version. See `LICENSE`: this repository is public so that the
results can be checked and reproduced, and other uses need permission.
