# survival-of-the-funded — agent notes

A Python rebuild of the user's paper "Survival of the Funded" (Keogh & Johnson,
JEMI 17(4), 2021; from the user's senior thesis, ~2017) on the Kauffman Firm
Survey (KFS) public-use file: Cox survival and LIML-IV revenue/employment
models, experiments on the financing-coefficient gap, and extensions
(competing risks, MICE, team capital, ML survival, XGBoost SHAP interactions).
`README.md` is the public write-up. Host-wide rules (dkbl1, git, ask-first
list) are in the user-level file, `~/repos/homelab-infra/docs/agents-global.md`;
this file adds the repo's own.

This repo is **public** on GitHub: no KFS microdata, private IP addresses,
account IDs or secrets in anything committed.

## Never do / ask first

- Never commit or re-host the KFS microdata or a row-level derivative
  (`data/`, any parquet): Kauffman grants no redistribution right, so link
  the official download instead. The thesis PDF, its extracted text and the
  codebook text stay out too (`docs/*.pdf`, `docs/thesis_text.txt`,
  `docs/*codebook*.txt`). Docs and commits carry aggregates only (hazard
  ratios, counts, concordance).
- The user decides public claims about the paper: README findings, what is
  settled or open, and the `paper` coding and sample rules every published
  number rests on. Propose a change with before/after numbers. There is no
  deploy, so commit and push only when asked. The GitHub description,
  visibility and license are theirs too.
- **CPU**: dkbl1 has hard-powered-off under bursty load, and the extensions
  default to every core (RSF `n_jobs=-1`, XGBoost, OpenBLAS). Run one script
  at a time, with the thread caps in *Commands*.
- dkbl1 has no CUDA GPU. `gpu_survival.py` runs on CPU there, fast enough at
  this size, though it prints `[cuda]`: xgboost's CUDA build warns "No
  visible GPU" and falls back instead of raising. Running it on dkbl2's GPU
  means a k8s Job clear of quant's windows: ask first.

## Commands

Python 3.12 (`.python-version`), uv. From a fresh clone, sync, download and
the four scripts take ~3 min; the experiments add ~1 min. Peak RSS ~300 MB.
Run from the repo root.

```bash
uv sync                                 # ~10 s; .venv is 1.3 GB, half of it xgboost's CUDA build
mkdir -p data/raw && curl -L -o data/raw/KFS8_PublicUse.dta "https://kauffman-firm-survey.s3-us-west-2.amazonaws.com/KFS8---PublicUse-101413---STATA.dta"
md5sum data/raw/KFS8_PublicUse.dta      # 3b92fb9e9848c2e399e13e3ba24f866e
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run python src/run_all.py            # ~5 s: analysis.parquet, cox_{A,B,C}_*.csv, liml_*.csv
PYTHONWARNINGS='ignore:X does not have valid feature names' uv run python src/run_extensions.py  # ~2.5 min
uv run python src/gpu_survival.py       # ~6 s, after run_extensions
uv run python src/visualize.py          # ~3 s, after both pipelines -> output/figures/*.html
```

- Chain the `export` into each command (`export … && uv run …`): an
  agent's shell drops it between calls. `LOKY_MAX_CPU_COUNT` caps the RSF and
  `OMP_NUM_THREADS` caps XGBoost. `OPENBLAS_NUM_THREADS=1` caps the venv's
  two OpenBLAS copies (without it `imputation.py` uses ~5 cores; the output
  is identical).
- The `PYTHONWARNINGS` filter drops 13,500 identical sklearn warnings from
  the H-statistic.
- Inputs: `analysis.parquet` feeds `survival_cox.py`, `liml_models.py` and
  the experiments. `extended.parquet` feeds `competing_risks.py`,
  `imputation.py`, `ml_survival.py`, `gpu_survival.py` and `visualize.py`.
  `competing_risks.py` and `gpu_survival.py` compare against `cox_A_main.csv`
  and `interaction_Hstat.csv`, skipping the comparison if it is missing.
  `visualize.py` also needs `cox_A_main.csv`, `cox_causespecific_failure.csv`
  and `interaction_Hstat.csv`, and fails without them.
- Experiments print to stdout and read the `paper` coding of
  `analysis.parquet`. Run each on its own:
  `uv run python src/experiments/financing_grid.py`,
  `uv run python src/experiments/cleaning_filters.py`,
  `uv run python src/experiments/timevarying_cox.py [cumulative|contemporaneous]`
  (cumulative, the default, takes ~50 s). Experiment 2 is `financing_grid.py`
  after `run_all.py competing_risks`. Experiments 3 and 6 have no script.
- No linter or formatter. The only tests are `tests/test_closure_stage1.py`,
  offline tests of the Reg CF closure-label scripts (no archive.org, RDAP or
  Anthropic call): `uv run pytest -q tests/test_closure_stage1.py`, ~5 s,
  with pytest as a dev dependency. Everywhere else the check is a
  before/after diff: copy `output/tables/` outside the repo, make the change,
  rerun the affected chain, `diff -r` the tables, and explain every moved
  number. Sample sizes, concordance and cumulative incidence only print, so
  compare the logs too.

### Refresh on newer data (`src/refresh/`, `docs/REFRESH_DATASETS.md`)

```bash
uv run python src/refresh/bds_benchmark.py   # ~3 s; after both KFS pipelines; fetches the BDS CSVs
uv run python src/refresh/sba_build.py       # ~30 s, 1.3 GB peak
uv run python src/refresh/sba_survival.py    # ~3 min, 2.8 GB peak
uv run python src/refresh/sba_ml.py          # ~2.5 min
uv run python src/refresh/regcf_build.py     # ~30 s
uv run python src/refresh/regcf_survival.py  # ~40 s
uv run python src/refresh/regcf_ml.py        # ~15 s
uv run python src/refresh/regcf_closure_stage0.py              # closure labels, stage 0 (done 2026-11-29): 50 CDX + RDAP lookups
uv run python src/refresh/regcf_closure_stage1.py --draw-only  # stage 1's draw, no network; fetch and labelling: see below
```

- **Closure labels** (does going dark mean closing?): stage 0
  (`docs/CLOSURE_LABELS_STAGE0.md`, result `..._STAGE0_RESULT.md`) and
  stage 1 (`docs/CLOSURE_LABELS_STAGE1.md`, frozen before any lookup; its
  *Run* section has the commands). Stage 1's scripts are
  `regcf_closure_stage1.py` (draw, Wayback CDX and captures, RDAP, rule
  labels; resumable from its cache under `data/raw/closure_stage1/`) and
  `regcf_closure_stage1_label.py` (Claude batch labels under a $10 ledger
  cap, scoring, the hand-audit sheet). The design and the scripts are frozen
  at the first lookup: change neither after it, except by a dated,
  user-approved fix disclosed in the result note (two were, on 2026-11-30).

- Same thread caps, one script at a time. The scripts import repo modules
  through `sys.path`, like `src/experiments/`.
- Inputs (download commands in `docs/REFRESH_DATASETS.md`):
  `data/raw/bds/`, `data/raw/sba/` (the quarterly SBA snapshot, as of
  2026-06-30), `data/raw/regcf/` (SEC crowdfunding zips) and
  `data/raw/edgar_index/` (EDGAR `master.gz`). sec.gov refuses requests
  whose User-Agent has no contact email: the user decides which address
  goes in it, so ask before fetching from sec.gov.
- `TermInMonths` in the SBA files is rewritten for loans that default and
  leaks the outcome (C = 0.90 on term alone): it is never a covariate,
  stratum or filter, and only dates early payoff and the overdue-`EXEMPT`
  bound.
- The SBA and SEC files are public domain but carry borrower and issuer
  names, so the no-row-level rule applies to them as to the KFS: aggregates
  only in docs and tables, never names, CIKs or addresses.

## Where it runs

- By hand in the uv venv on dkbl1 (CPU). No cluster, schedule or secrets.
  If a run ever becomes recurring or hours-long, it moves to the k8s-native
  shape in the global file.
- **Open, the user's call:** the closure-label stage 1 fetch runs 5 to 15
  hours of paced archive.org requests, and its labeller reads an Anthropic
  API key from a mode-600 file given with `--key-file`. Both are exceptions
  to the line above. The user ruled on 2026-11-29 that it runs once on dkbl1
  by hand (`docs/CLOSURE_LABELS_STAGE1.md`, *Approval and where it runs*);
  it ran 2026-11-29 to 11-30 and is scored: `docs/CLOSURE_LABELS_STAGE1_RESULT.md`.
- `data/raw/KFS8_PublicUse.dta` can be downloaded again, and
  `data/processed/` and `output/` regenerate from it. The host restic job
  covers the checkout except `.venv`. The thesis PDF is not on dkbl1.
  Parquet and CSV writes aren't atomic: after a power-off mid-run, rerun the
  chain from `run_all.py`.
- dkbl1 is headless: the user copies `output/figures/*.html` to the laptop,
  or an agent serves them for an SSH tunnel with
  `python3 -m http.server -b 127.0.0.1 -d output/figures 8000`. The pages
  load plotly.js from a CDN, so viewing needs a network connection.
- Remote: `git@github.com:dkeogh1/survival-of-the-funded.git` (public),
  branch `main`.

## Conventions

- **Two survival codings**: `paper` (the default) counts terminal
  non-response as failure, as the README says the thesis did;
  `competing_risks` censors it (KFS codebook convention). Both drop
  sold/merged firms, and the name has nothing to do with
  `src/competing_risks.py`. `build_dataset.py <coding>` and
  `run_all.py <coding>` overwrite the one `analysis.parquet`, and `run_all.py`
  the `cox_*`/`liml_*` tables too, which `competing_risks.py` and
  `visualize.py` take as the paper baseline. After any `competing_risks` run,
  rerun `run_all.py` with no argument. The extensions read `extended.parquet`
  instead: M&A as its own event, dropouts censored.
- **Settled, don't reopen without new evidence**: the financing hazard
  ratios don't reproduce. The thesis's data file is byte-identical (MD5) to
  the public file, which rules out the NORC confidential enclave, and none
  of the six experiments in `docs/EXPERIMENTS_FINANCING.md` reproduces them.
  The best remaining explanation is a step in the thesis's hand-built SAS
  panel, whose code is lost.
- **Open, the user's call** (a fix moves published numbers):
  - The competing-risks comparison (`docs/EXTENSIONS.md` 2a, README) changes
    three things against Model A: M&A as an event, dropouts censored, and
    `penalizer=0.1`. Most of the equity-hazard shift comes from the last two,
    not from the M&A treatment the docs credit.
  - The `paper` interior-gap test in `build_dataset.py` can never fire (it
    looks for an alive wave after the last alive wave), so no firm is
    dropped for a response gap, though the docstring says they are.
  - `team_any_nonwhite` is constant in the ML sample: absent owners' NaN race
    flags fill as "not white" (`build_extended.py`).
  - Status `460` (all 25 wave-7 cases carry `a10` = 4) and `450`, which
    Kauffman counts as out of business, are coded as non-response: 26 firms
    fail at their last alive wave under `paper` and are censored under
    `competing_risks` and in `extended.parquet`.
- Construction rules go in `docs/VARIABLE_MAPPING.md`, financing-gap
  evidence in `docs/EXPERIMENTS_FINANCING.md`, extension design and caveats in
  `docs/EXTENSIONS.md`. A change that moves a reproduced result updates its
  doc table and any README figure in the same commit. `output/` is
  gitignored, and the thesis values the scripts print beside each result are
  hardcoded, as is `gpu_survival.py`'s "compare" line, so the docs are the
  only tracked record.
- Seeds are fixed (`random_state=0`; MICE draw `m` uses `random_state=m`),
  and reruns on dkbl1 reproduce the docs with two exceptions.
  `interaction_Hstat.csv` can swap `feat_a` and `feat_b` within a pair
  (frozensets follow string hashing). `docs/EXTENSIONS.md` 4c quotes a GPU
  run, then the CPU numbers dkbl1 gets (C = 0.694 against 0.697).
- SHAP interactions come from XGBoost's `pred_interactions`, so `shap` and
  `numba` aren't dependencies. `scikit-survival` is pinned at 0.24.1, which
  holds scikit-learn below 1.7: bump them together.
- `src/` and `src/experiments/` have no `__init__.py`. Modules import each
  other by name (`import config as C`) and find data through `config.ROOT`.
  Not `-I` (it skips the script's directory) and not
  `python -m src.<module>` (it adds the cwd, not `src/`).
- A new extension gets a `src/` module, a section in `docs/EXTENSIONS.md` and
  a README line, and joins `run_extensions.py` unless it needs another
  script's tables, like `gpu_survival.py`. Analyses on other data sources go
  in `src/refresh/` and `docs/REFRESH_DATASETS.md` instead, outside
  `run_extensions.py`.

## Docs

- [README.md](README.md): the public write-up, data download, quick start,
  layout
- [docs/VARIABLE_MAPPING.md](docs/VARIABLE_MAPPING.md): thesis variable to
  KFS column crosswalk and the survival construction
- [docs/RESULTS_COMPARISON.md](docs/RESULTS_COMPARISON.md): reproduced vs
  published results
- [docs/EXPERIMENTS_FINANCING.md](docs/EXPERIMENTS_FINANCING.md): the
  financing-gap investigation and its conclusion
- [docs/REFRESH_DATASETS.md](docs/REFRESH_DATASETS.md): the paper's methods
  on Census BDS, SBA 7(a) loans and SEC Regulation Crowdfunding
- [docs/EXTENSIONS.md](docs/EXTENSIONS.md): competing risks, MICE, team
  capital, ML and SHAP interactions

This file wins where the docs disagree.
