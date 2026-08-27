# Cleaning Removes Disagreement, Not Error

Analysis code for *Cleaning Removes Disagreement, Not Error: Consensus Filtering
in Crowdsourced Urban Data* (UrbanAI '26).

Every number in the paper is produced by a script here. Both inputs are public —
Project Sidewalk's API for the labels, the platform's HuggingFace releases for
the label crops — so the audit is reproducible end to end without any private
data.

```bash
pip install -r requirements.txt
./run_all.sh                    # the audit, CPU only, ~30 min
```

## Layout

The package is split by what each part *does*. Five modules hold machinery that
more than one analysis needs; the rest are one analysis apiece. Nothing in
`audit/` prints unless asked to, and nothing decides its own file paths — the
scripts do both.

```
audit/
  paths.py       where things live
  keys.py        the city-scoped label key
  measures.py    split, unsure, and the quality filter rule
  twoway.py      the label-vs-reviewer additive fit
  resample.py    bootstraps and the matched-null permutation
  metrics.py     ECE, rank correlation, McNemar, Spearman-Brown
  fetch.py       pull the raw exports          -> Section 3
  table.py       build the analysis tables     -> Sections 3, 4
  effects.py     label vs reviewer             -> Section 5, Table 2
  reliability.py split-half vs matched null    -> Section 5.1, Table 3
  sequence.py    does more review help?        -> Section 6
  retention.py   what the filter removes       -> Section 7, Table 4
  spatial.py     is removal geographically even? -> Section 8
  features.py    features known at labelling time
  calibration.py four training regimes         -> Section 9, Table 5
  figures.py     Figures 1-3
  image/         the crop replication          -> Section 9.2, Table 6
scripts/         thin command-line entry points, numbered in run order
```

## What produces what

| Paper | Claim | Run |
|---|---|---|
| §3 | 811,368 labels, 177,599 reviewed, 746,975 reviews, 11,480 reviewers | `01_fetch.py`, `02_table.py` |
| §4 | 23,638 split (13.3%), 7,299 unsure (4.1%), ρ = 0.14 | `02_table.py` |
| §4, Table 1 | disagreement by label type | `02_table.py` |
| §5 | pooled 20.8% vs 14.3%; ρ = 0.83 city-scoped, 0.68 pooled | `03_effects.py` |
| §5, Table 2 | within-city variance split, 12/12 and 10/12 | `03_effects.py` |
| §5.1, Table 3 | split-half reliability against a matched null | `04_reliability.py` |
| §6 | +0.008 (8/11), −0.005 (3/11); the composition artefact | `05_sequence.py` |
| §7 | 54.5% / 8.6% / 6.8%; the 36.6% ambiguous middle | `06_retention.py` |
| §7, Table 4 | per-city breakdown, leave-one-city-out | `06_retention.py` |
| §8 | 284 regions, 3.3–7.6× overdispersion, 68 below expectation | `07_spatial.py` |
| §9, Table 5 | four training regimes | `08_calibration.py` |
| §9 | +17.9 / +21.9 / +30.4 across model families | `08_calibration.py` |
| §9.2, Table 6 | the same comparison on label crops | `image/03_experiment.py` |
| §9.2 | +7.6 [3.8, 12.5] and +20.2 [15.0, 24.3] | `image/04_stats.py` |
| Figs 1–3 | | `09_figures.py` |

Each script announces which section it is producing as it runs.

## The image half (needs a GPU)

```bash
export HF_TOKEN=...                  # avoids 429 rate limits on the crop pull
python scripts/image/01_targets.py
python scripts/image/02_crops.py --type nocurbramp   # and the other three
python scripts/image/03_experiment.py --epochs 12 --seeds 3
python scripts/image/04_stats.py
```

About 8.5 GB of crops across the four published label types.

## Two things worth knowing before you rerun

**The deployments are live.** Labels accumulate continuously, so a fresh
`01_fetch.py` returns a larger corpus than the paper's, which comes from a pull
dated 2026-08-05. Rerunning reproduces the *analysis*, not the exact counts.

**Ages are pinned to a fixed instant.** Two calibration features are "days
since", and `(now - t).days` floors, so building the table on a different day
shifts some labels one more day than others, reorders ties, and moves Table 5 in
the third decimal. `measures.AS_OF` holds the instant the paper's tables were
built. Pass `--as-of` to `02_table.py` if you have refetched newer data.

**`label_id` is unique only within a city.** Project Sidewalk assigns it per
deployment: 34,753 ids in this pull appear in two or more cities — id 8 is a
CurbRamp in Amsterdam, a CurbRamp in Newberg and a Crosswalk in Taipei. Every
label key here is `city:label_id`. `03_effects.py` deliberately fits both ways
and reports both, because the paper quotes the city-scoped ρ = 0.83 and the
pooled 0.68 as a contrast.

## Requirements

Python 3.10+. The audit half needs only the packages in `requirements.txt`. The
image half additionally needs `torch` and `torchvision` matched to your CUDA
version — install those first, from pytorch.org.
