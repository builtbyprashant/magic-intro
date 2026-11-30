# Where every camera-ready number comes from

This repository is the single source of truth for the paper *MAGIC: Multi-Affinity Gaussian
Iterative Clustering*. One command reads every number quoted in the camera-ready out of the
frozen result files here and asserts each matches the printed page:

```bash
python reproduce_paper_numbers.py     # exit 0 iff every number matches
```

At the last run: **174 of 174 numbers match.**

## Result numbers, checked against this repository

| Paper location | Number(s) | Source in this repo | How |
|---|---|---|---|
| Table 1, five selected rows | 25 cells | `results/multiseed_14datasets.txt`, `results/baselines_dbscan.txt` | ten-seed means, rounded once to three decimals |
| Table 2, all fourteen rows | 14 rows, mean and standard deviation for four methods plus DBSCAN | the same two files | as above |
| Abstract, intro | 0.869, 0.678, 0.004 | `multiseed_14datasets.txt` | the D2 row |
| Abstract, intro | 320 of 500 noise, 94.5% of the sparse cluster, ARI 0.004 ± 0.245, one seed of ten above 0.5 | `results/hdbscan_noise_d2.txt` | ten-seed means over the per-seed table in that file |
| Abstract, Section 4 | ahead of K-means on seven, tied on three, behind on four | `multiseed_14datasets.txt` | counted from the MAGIC−K-means column of the four-decimal block |
| Abstract, Section 4 | behind GMM on ten, one exact tie, median margin 0.013 | the same block | counted and median-ed from the MAGIC−GMM column |
| Abstract, contributions, Ablation, Conclusion | density: −0.002; centroid: −0.012 on D2, +0.025 on D3 | the ten-seed ablation block of `multiseed_14datasets.txt` | the same ten seeds as Table 1 |
| Section 5 | worst case 0.063 s across n = 500–2000, d = 10–30 | `results/deployment_envelope.txt` | ten seeds per configuration, process start-up excluded |
| Appendix | HDBSCAN 0.441 at the chosen settings, 0.565 under a per-dataset oracle | `results/hdbscan_mcs_provenance.txt` | sweep of `min_cluster_size` from 5 to 30 on all fourteen |
| Appendix | median rank 5.5 of 26, D10 at 22nd of 26 | the same file | rank of the chosen value within that sweep |
| Appendix | MAGIC's mean 0.560 across the fourteen | derived | mean of the MAGIC column of Table 2, recomputed by the script |

## What is not checked, and why

The per-dataset `min_cluster_size` values, the generator parameters and the preprocessing
rules in the appendix are **inputs**, not measured outputs: they describe how the runs were
configured. They appear in the headers of the frozen files and in `runners/`.

Citations to prior work are external and not reproducible from here.

## Two conventions worth knowing

**One rounding, then arithmetic on the rounded values.** Table cells are ten-seed means
rounded once to three decimals. Every difference, count and median quoted in the text is then
computed from those rounded values, so a reader holding only the paper can reproduce each of
them. `reproduce_paper_numbers.py` follows the same rule.

**Two ablation runs exist; the paper uses the ten-seed one.** `multiseed_14datasets.txt`
contains a ten-seed ablation whose base figures match Table 1. A separate single-run ablation
exists in the development repository and gives different deltas, including an opposite sign on
the density term. The paper, and this repository, use the ten-seed basis throughout, which is
why the Ablation paragraph says "over the same ten seeds as Table 1".
