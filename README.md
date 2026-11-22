# Survival of the Funded — reproduction

A reproducible Python rebuild of the empirical analysis in **"Survival of the Funded:
Econometric Analysis of Startup Longevity and Success"** (Daniel Keogh and Daniel K.N.
Johnson, *Journal of Entrepreneurship, Management and Innovation*, vol. 17 issue 4, 2021,
pp. 29–49, [doi:10.7341/20211742](https://doi.org/10.7341/20211742); from Keogh's senior
thesis, ~2017).

The thesis studies how startup **financing strategy** interacts with founder **human/social
capital** and firm **competitive advantages** to predict three outcomes — **survival**,
**revenue**, and **employment** — using the [Kauffman Firm Survey](https://www.kauffman.org/entrepreneurship/research/kauffman-firm-survey/)
(KFS), an 8-wave panel (2004 baseline → 2011) of ~4,900 U.S. firms founded in 2004.

## Methods reproduced

- **Cox proportional hazards** model of firm survival (thesis Tables II–III)
- **LIML instrumental-variables** regressions of revenue & employment, with survival
  predicted from the Cox model used as the instrument to correct selection bias
  (thesis Tables IV–VII)
- The thesis's interaction terms (human capital × competitive advantage, and human
  capital × financing)

## Data

Uses the **freely downloadable KFS public-use file**, the same file the thesis used: the
thesis's own data file, recovered from a 2017 email backup, has the same MD5 as the public
download (see [`docs/EXPERIMENTS_FINANCING.md`](docs/EXPERIMENTS_FINANCING.md)). The data
file is ~171 MB and is **not** committed.

```bash
mkdir -p data/raw
curl -L -o data/raw/KFS8_PublicUse.dta \
  "https://kauffman-firm-survey.s3-us-west-2.amazonaws.com/KFS8---PublicUse-101413---STATA.dta"
md5sum data/raw/KFS8_PublicUse.dta   # 3b92fb9e9848c2e399e13e3ba24f866e
```

## Quick start

```bash
uv sync                              # install dependencies (pandas, lifelines, linearmodels, ...)
uv run python src/run_all.py         # reproduction: build dataset + fit all models
uv run python src/run_extensions.py  # extensions: competing risks, MICE, team capital, ML
uv run python src/gpu_survival.py    # XGBoost-AFT + SHAP (after run_extensions)
uv run python src/visualize.py       # Plotly figures (after both pipelines)
# or step by step:
uv run python src/build_dataset.py paper     # or: competing_risks
uv run python src/survival_cox.py
uv run python src/liml_models.py
```

Result tables are written to `output/tables/*.csv`. A `competing_risks` run of
`build_dataset.py` or `run_all.py` overwrites the default `paper` dataset; rerun
`run_all.py` with no argument afterwards.

## Extensions

Beyond reproducing the paper, `src/run_extensions.py` adds four methodological
upgrades on the same data, and `src/gpu_survival.py` a fifth (full writeup in
[`docs/EXTENSIONS.md`](docs/EXTENSIONS.md)):

- **Competing risks** — model sale/merger as its own event instead of dropping it. This
  pulls the equity-financing hazards toward neutral (angels 1.31→1.05, VC 1.85→1.10),
  showing the thesis's M&A-dropping choice biased exactly the coefficients that were hard
  to reproduce.
- **Multiple imputation (MICE)** for the missing financing — changes little, ruling
  missingness out as the source of the discrepancy.
- **Team-level founder capital** (all founders, not just the primary) — a near-null:
  adds almost no predictive signal beyond the primary founder.
- **ML survival + Friedman's H-statistic** — flexible models (RSF, gradient-boosted Cox)
  modestly beat linear Cox, and data-driven interaction ranking shows two of the thesis's
  three hand-picked interactions (`ednet`, `indnet`) have ~zero interaction strength,
  while the data favours stacked competitive advantages and team-vs-primary experience.
- **XGBoost-AFT + exact SHAP interactions** — a fourth survival model plus an independent
  SHAP check of the interaction finding (trains on a GPU when there is one, else on CPU).

## Refresh on newer data

The KFS follows one 2004 cohort, and no public startup panel has replaced it.
[`docs/REFRESH_DATASETS.md`](docs/REFRESH_DATASETS.md) applies the same methods to three
newer public sources: Census Business Dynamics Statistics cohorts (a benchmark for the KFS
survival curve), SBA 7(a) startup loans (charge-off as the event) and SEC Regulation
Crowdfunding issuers (going dark, with a follow-on raise as the competing event). Scripts
are in `src/refresh/`.

## Repository layout

| Path | Purpose |
|---|---|
| `src/config.py` | KFS column names, wave structure, NAICS→industry map, interactions |
| `src/build_dataset.py` | Builds the firm-level analysis panel (survival + covariates) |
| `src/survival_cox.py` | Cox PH models (Tables II–III) |
| `src/liml_models.py` | LIML-IV revenue & employment models (Tables IV–VII) |
| `src/run_all.py` | Reproduction pipeline |
| `src/build_extended.py` | Extended dataset: competing-risks events + team capital |
| `src/competing_risks.py` | Cause-specific Cox + cumulative incidence |
| `src/imputation.py` | MICE + Rubin's-rules pooled Cox |
| `src/ml_survival.py` | RSF / gradient-boosted Cox + Friedman's H-statistic |
| `src/gpu_survival.py` | GPU XGBoost-AFT + exact SHAP interactions (CPU fallback) |
| `src/run_extensions.py` | Extensions pipeline |
| `src/experiments/` | Forensic experiments on the financing gap |
| `src/refresh/` | The methods on Census BDS, SBA 7(a) and SEC crowdfunding data |
| `docs/VARIABLE_MAPPING.md` | Thesis variable → KFS column crosswalk + construction rules |
| `docs/RESULTS_COMPARISON.md` | Side-by-side of reproduced vs. published results |
| `docs/EXPERIMENTS_FINANCING.md` | Investigation of the financing-coefficient gap |
| `docs/EXTENSIONS.md` | Competing risks, MICE, team capital, ML interactions |
| `docs/REFRESH_DATASETS.md` | The refresh on BDS, SBA and SEC crowdfunding data |
| `src/visualize.py` | Interactive Plotly figures → `output/figures/` |
| `docs/DanielKeogh_FinalThesis.pdf` | The thesis (gitignored, not distributed) |

Rules for coding agents working here are in [AGENTS.md](AGENTS.md) (`CLAUDE.md` imports it).

## Two survival definitions

`build_dataset.py` supports two codings of the (manufactured) survival variable:

- **`paper`** (default): terminal survey non-response counts as failure, matching the
  thesis text; only firms responding in the final wave are censored. The code means to
  drop firms with interior response gaps, but its check never fires, so none are dropped
  (see `docs/VARIABLE_MAPPING.md`).
- **`competing_risks`**: the KFS codebook convention — failure only on a stop code (out
  of business or temporarily stopped); non-response is right-censored.

## What reproduces, and what doesn't

Summary statistics, the survival/competitive-advantage/human-capital results, and the
revenue equation reproduce closely. The **financing** hazard ratios and several
interaction terms diverge from the published magnitudes. For the financing hazard ratios,
the data source is ruled out (the thesis used the same public-use file, byte for byte),
and no financing definition, survival coding or sample-cleaning filter tried here
reproduces them, so the most likely cause is a variable-construction or data-preparation
step in the thesis's hand-built SAS panel, whose code is lost. The full accounting is in
[`docs/RESULTS_COMPARISON.md`](docs/RESULTS_COMPARISON.md) and
[`docs/EXPERIMENTS_FINANCING.md`](docs/EXPERIMENTS_FINANCING.md).
