# Refresh: the paper's methods on newer public data

The KFS followed one cohort, firms founded in 2004, to 2011, and no public startup panel
has replaced it: the Census Annual Business Survey has no public-use microdata, and the
Panel Study of Entrepreneurial Dynamics has no cohort after PSED II (screened 2005–06). So a straight "same
models, newer firms" rerun isn't possible. Three public sources each carry part of the
question, and `src/refresh/` applies the paper's methods to each:

| Source | Years | Unit | Event | What carries over |
|---|---|---|---|---|
| Census BDS | cohorts 1978–2022 | aggregate employer firms | firm no longer counted | benchmark for the KFS survival curve |
| SBA 7(a) loans | FY2010–2026 (+ FY2004–05) | loan, 105,621 startup loans | charge-off; payoff competing | Cox A/B/C, competing risks, ML + SHAP |
| SEC Regulation Crowdfunding + EDGAR index | 2016–2026 | issuer | going dark; follow-on raise competing | Cox A/B/C, competing risks, ML + SHAP (LIML tried, doesn't transfer) |

None of them has the paper's founder human capital, competitive advantage or IP
variables, so only the financing and firm-descriptor side of the models transfers. The
events are proxies, set out in each section. These are extensions on new data, not
changes to the reproduction: the KFS tables and the financing-gap conclusion
([EXPERIMENTS_FINANCING.md](EXPERIMENTS_FINANCING.md)) are untouched.

**What the refresh shows**, each with the caveats in its section:

- **The KFS cohort met a bad cycle.** Among all BDS employer cohorts since 1978, the 2004
  and 2005 cohorts rank 29th and 32nd of 41 in 5-year survival. Whether KFS employers did
  better or worse than their BDS cohort depends on the survival definition: the KFS
  curves straddle the BDS one.
- **Funded startups carry more risk than funded established firms.** Among SBA-backed
  loans approved in the same year, a startup's loan is charged off at 1.37 times the rate
  of an established firm's, and 1.33 times after loan, firm and lender controls, which
  explain only 9% of the gap. Franchising doesn't substitute for an operating history:
  the franchise penalty is a startup effect (1.46 for startups, 1.03 for others, at the
  mean log loan size).
- **For crowdfunded startups, the amount raised is the one financing signal that holds**,
  both in level and against the target. Each log point raised goes with a lower hazard of
  going dark (0.88; 0.86–0.90 across ten robustness variants) and a higher one of raising
  again (1.16). Security type (debt 1.44) is
  suggestive but tangled with portal filing habits, and pre-revenue status and team size
  are null.
- **Two of the paper's methods transfer poorly.** LIML-IV doesn't carry over: the SBA data
  have no later revenue or employment outcome, and on the crowdfunding data the
  paper-style instrument has the wrong first-stage sign and the "survived" effect is a
  filing effect. The pre-declared Model B/C-style interactions are null except the two
  franchise terms in the SBA data (franchise × startup 1.42, franchise × log amount 0.91).
- **Flexible models add little.** Random survival forests and boosted models gain at most
  about 0.02 in concordance over a linear Cox (C ≈ 0.70 in both SBA and crowdfunding, as
  in the KFS). A first SBA build reached 0.93 only because SBA rewrites the loan term
  after default, which leaks the outcome.

## Data and commands

Raw files go under `data/raw/` and, like the KFS file, are not committed (the SBA and SEC
files are public domain, but they carry borrower and issuer names). Run from the repo root
with the thread caps from AGENTS.md:

```bash
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run python src/refresh/bds_benchmark.py   # ~3 s; downloads the two BDS CSVs if missing
uv run python src/refresh/sba_build.py       # ~30 s, 1.3 GB peak
uv run python src/refresh/sba_survival.py    # ~3 min, 2.8 GB peak
uv run python src/refresh/sba_ml.py          # ~2.5 min, 1.5 GB peak
uv run python src/refresh/regcf_build.py     # ~30 s
uv run python src/refresh/regcf_survival.py  # ~40 s
uv run python src/refresh/regcf_ml.py        # ~15 s
```

- **BDS**: `bds2023_fa.csv` and `bds2023_sec_fa.csv` from
  <https://www2.census.gov/programs-surveys/bds/tables/time-series/2023/> (the script
  fetches them and warns if the MD5 differs from the 25 Sep 2025 vintage quoted here).
  `bds_benchmark.py` also reads `analysis.parquet`, `extended.parquet` and the raw KFS
  file, so run the KFS pipelines first, `run_all.py` with no argument: its "paper" series
  read whatever coding `analysis.parquet` last got.
- **SBA**: the three 7(a) files from
  <https://data.sba.gov/dataset/7a-504-foia>, snapshot as of 2026-06-30. SBA replaces the
  files each quarter under a new name, so a later snapshot moves the numbers (newer
  charge-offs, fewer `EXEMPT` loans); check a download against the MD5s below.

  ```bash
  mkdir -p data/raw/sba && for f in FY2000_FY2009 FY2010_FY2019 FY2020_Present; do curl -fL -o data/raw/sba/FOIA_7a_${f}_asof_260630.csv https://data.sba.gov/sites/default/files/uploaded_resources/FOIA_7a_${f}_asof_260630.csv; done
  ```

  | File | Bytes | MD5 |
  |---|---|---|
  | FY2000–09 | 318,425,094 | `42cad84ae01163956b6375d42fc0fb1d` |
  | FY2010–19 | 255,101,999 | `eaceed497cf01b82f282912fe4fad151` |
  | FY2020–present | 181,130,871 | `2710fec26c0229fafee1b28e7fff95df` |
- **SEC**: the quarterly Crowdfunding Offerings Data Sets
  (<https://www.sec.gov/dera/data/crowdfunding-offerings-data-sets>, `2016q2_cf.zip` to
  `2026q3_cf.zip`, 13 MB) into `data/raw/regcf/`, and the EDGAR full-index
  `master.gz` files, 2016 QTR2 to 2026 QTR4 (148 MB), into `data/raw/edgar_index/` as
  `<yyyy>q<n>_master.gz`. `regcf_build.py` cuts both sources at 2026-09-30. sec.gov refuses requests whose
  User-Agent lacks a contact email, and asks for no more than 10 requests a second:

  ```bash
  UA="your-name you@example.com"; mkdir -p data/raw/regcf data/raw/edgar_index; for y in $(seq 2016 2026); do for q in 1 2 3 4; do [ $y$q = 20161 ] && continue; curl -sS -A "$UA" -o data/raw/regcf/${y}q${q}_cf.zip -f https://www.sec.gov/files/dera/data/crowdfunding-offerings-data-sets/${y}q${q}_cf.zip; curl -sS -A "$UA" -o data/raw/edgar_index/${y}q${q}_master.gz -f https://www.sec.gov/Archives/edgar/full-index/$y/QTR$q/master.gz; sleep 1; done; done
  ```

  Quarters that don't exist yet fail with `-f` and leave no file. The build reads every
  file in both folders, so don't add EDGAR quarters before 2016 QTR2: they would add
  filings to the prior Form D lookback.

## Census BDS: the KFS 2004 cohort against every employer cohort since 1978

`src/refresh/bds_benchmark.py` sets the KFS survival curves beside the Census Business
Dynamics Statistics (BDS, 2023 release). Each March the BDS counts US private nonfarm employer
firms by firm age, so for a cohort c (age 0 in March c), firms at age a in March c+a over firms
at age 0 gives a survival curve for every cohort from 1978. The question is descriptive:
was the KFS cohort's survival typical, and where do recent cohorts sit? Three BDS ratios:

- **firms still counted** (the main ratio): an acquired firm drops out, and so does one
  with no employees in March.
- **1 − cumulative firm deaths / firms at age 0**: a death needs every establishment to
  close, so an acquisition is not a death.
- **employment retention**: employment at age a / employment at age 0.

**Which cohort.** BDS age 0 is the first March a firm has paid employees, so a KFS firm
that began during 2004 is in the 2004 cohort only if it already had an employee on 12
March 2004. Most KFS baseline employers belong to the 2005 cohort, and KFS follow-up k
(calendar year 2004+k) lines up with the 2005 cohort at age k. The 2005 cohort is the
comparison and 2004 its neighbour; their ages 3–5 run from March 2007 to March 2010.

**KFS side.** Firms with at least one employee at baseline (`c5`, which leaves out the
owners): 1,984 of 4,925 in the extended sample and 1,842 of 4,644 in the paper sample,
weighted by the baseline weight. Four definitions of survival: **failure only** (extended
coding, M&A and dropouts censored), **failure or M&A** (exit as an independent firm, like
the BDS main ratio), **paper coding** (nonresponse is failure, M&A dropped), and
**strict**: still operating with at least one employee at follow-up k, the closest to
what the BDS counts, shown under two treatments of nonresponse and temporary stops
(counted inactive, or left out of the denominator).

BDS cohort survival (firms still counted / firms at age 0):

| Cohorts | Age 1 | 2 | 3 | 4 | 5 | Employment retention, age 5 |
|---|---|---|---|---|---|---|
| 1978–89 mean | 0.741 | 0.624 | 0.544 | 0.486 | 0.441 | 0.790 |
| 1990–99 mean | 0.762 | 0.653 | 0.579 | 0.522 | 0.476 | 0.874 |
| 2000–09 mean | 0.761 | 0.649 | 0.572 | 0.514 | 0.467 | 0.795 |
| 2010–18 mean | 0.780 | 0.682 | 0.613 | 0.561 | 0.517 | 0.965 |
| 2004 | 0.769 | 0.666 | 0.587 | 0.515 | 0.454 | 0.755 |
| 2005 | 0.770 | 0.660 | 0.566 | 0.494 | 0.444 | 0.712 |
| 2018 | 0.784 | 0.684 | 0.624 | 0.586 | 0.541 | 1.003 |
| 2019 | 0.772 | 0.694 | 0.645 | 0.590 | | |
| 2020 | 0.774 | 0.708 | 0.638 | | | |
| 2021 | 0.754 | 0.656 | | | | |

Rank of the 2005 / 2004 cohorts (1 = highest) at ages 1–5: 14/16, 17/14, 27/17, 31/25,
32/29, out of 45 down to 41 cohorts. Median at age 5: 0.473.

KFS baseline employers (weighted) against BDS, by KFS follow-up t and BDS age:

| t / age | BDS 2005 | BDS 2004 | BDS 2005, 1 − deaths | KFS strict | KFS paper | KFS failure or M&A | KFS failure only |
|---|---|---|---|---|---|---|---|
| 1 | 0.770 | 0.769 | 0.815 | 0.659–0.763 | 0.886 | 0.929 | 0.939 |
| 2 | 0.660 | 0.666 | 0.704 | 0.558–0.676 | 0.777 | 0.835 | 0.854 |
| 3 | 0.566 | 0.587 | 0.616 | 0.431–0.547 | 0.681 | 0.749 | 0.777 |
| 4 | 0.494 | 0.515 | 0.543 | 0.379–0.473 | 0.586 | 0.656 | 0.692 |
| 5 | 0.444 | 0.454 | 0.490 | 0.337–0.408 | 0.512 | 0.590 | 0.633 |
| 7 | | | | 0.263–0.316 | 0.399 | 0.469 | 0.529 |

**Findings:**
- **The 2004 and 2005 cohorts were weak by age 5**: 0.454 (29th of 41) and 0.444 (32nd),
  against a median of 0.473 and a 2010–18 mean of 0.517. They also kept less of their
  employment: retention at age 5 was 0.755 (35th) and 0.712 (39th), against a median of
  0.847, so their survivors grew, but less than in other cohorts. Survival measured on the KFS cohort is survival through the 2008–09 recession.
- **The BDS curve falls inside the range the KFS definitions span.** Counted as in
  business, KFS employers are above every BDS cohort at t = 5 (failure or M&A 0.590
  against the highest still-counted ratio, 0.541 in 2018; failure only 0.633 against the
  highest 1 − deaths ratio, 0.570 in 2017). The strict series (0.337–0.408) is below every
  BDS cohort; it isn't a worst case, since counting firms of unknown status as active
  employers would raise it. The paper coding (0.512) is above 36 of 41.
- **Why they straddle it.** Being in business and having employees are far apart: 26.6% of
  baseline employers still in business at t = 5 reported no employees. The BDS stops
  counting such a firm unless an owner is on the payroll as a corporate officer, and the
  strict series misses them too, since `c5` leaves out the owners. So the BDS should fall
  between the strict and in-business curves; from t = 3 on it does, at t = 2 it sits
  inside the strict range, and at t = 1 just above its top (0.770 against 0.763). The comparison can't say whether
  KFS employers survived better or worse than the BDS cohort.
- **Industry mix explains none of it.** Reweighting BDS sector survival to the weighted
  KFS employer mix gives 0.444 for 2005 (national 0.444) and 0.452 for 2004 (0.454).
- **Recent cohorts.** The 2019 and 2020 cohorts, whose early ages span March 2020 to March
  2021, set the records: 2020 at age 2 (0.708), 2019 at ages 3 and 4 (0.645, 0.590). The
  2021 cohort is below the 2010–18 mean at age 1 (0.754 against 0.780).

**Caveats.** The still-counted ratio is net: acquired firms and firms with no March
employees drop out, and a firm built from older establishments can enter at a later age.
BDS counts are noise-infused and Census revises releases. BDS ages above 5 come in 5-year
bins, so the comparison stops at t = 5. The KFS weights are baseline weights, not adjusted
for later nonresponse. Under the paper coding, 300 of the 1,048 employer failures are
nonresponse: 243 dated at the last wave answered, and 57 that never answered after
baseline dated at t = 1, which the extended coding censors at t = 1.

Outputs: `output/tables/refresh_bds_*.csv` and `output/figures/refresh_bds_survival.html`.

## SBA 7(a) loans: survival of the debt-funded startup

The SBA publishes every 7(a) loan it has guaranteed. A loan is coded `BusinessAge` =
"Startup, Loan Funds will Open Business" when the money opens the business, which makes
this a newer, much larger cousin of the KFS financing question: among startups that got
a bank loan, which loan and firm traits go with the loan going bad?

**Sample.** Term loans (not lines of credit) approved FY2010 on that were disbursed:
charged off, paid in full, or active. SBA withholds the status of active loans as
`EXEMPT`; they are censored at the as-of date, 2026-06-30. Each borrower keeps its first
loan (matched on normalised name + ZIP, dropping 59,960 repeat loans), and the clock
starts at first disbursement. The sample is **511,742 loans, 105,621 of them startups**,
with 25,188 charge-offs (6,295 for startups). `BusinessAge` is harmonised to startup,
new, existing, change of ownership and unknown. The startup code is stable across the
FY2018 scheme change; the others aren't. Through FY2017 "new" means under 1 year and
"existing" 2 years or more (1–2-year-olds have no code); from FY2018 "new" is 2 years or
less. Change of ownership exists only from FY2018, and "new" falls to 1,260 loans in
FY2018 and 14 in FY2019.

**The loan term is not a covariate.** SBA rewrites `TermInMonths` for loans that default or are
modified: 4.7% of startup charge-offs carry a standard 60/84/120/180/240/300-month term,
against 65% of paid-in-full and active startup loans, and an XGBoost-AFT on the current
term alone reaches out-of-sample C = 0.902. A first build stratified on term and reported
ML concordance of 0.93; both were this leak. Term is now never a covariate, stratum or
filter, and every Cox model stratifies on approval FY only. It still dates the early-payoff
event and the overdue-`EXEMPT` bound below, where a maturity extended after default could
hide an overdue loan. A one-off audit of every other field
(blank, default, round or rule values by loan status within FY) found no other rewrite.
Charged-off loans are more often exactly $150,000 and less often collateralised, but
neither looks like a rewrite, though the audit can't rule out lenders updating the
collateral flag at liquidation.

**Events.** The event is SBA's charge-off, its final loss action, which comes years after
a loan stops paying. Paid in full (PIF) is censoring in the Cox models and the competing
event in the cumulative incidence. Neither is firm failure or success: a firm can close
and repay, or carry on after a charge-off, and PIF can be a refinance, a sale or a normal
maturity.

Cumulative incidence of charge-off (Aalen–Johansen, payoff competing; – = fewer than 100
loans at risk):

| Group | Approval FYs | N | 3 y | 5 y | 7 y | 10 y |
|---|---|---|---|---|---|---|
| Startup | 2010–26 | 105,621 | 0.019 | **0.048** | 0.070 | 0.086 |
| New | 2010–26 | 57,275 | 0.018 | 0.041 | 0.059 | 0.075 |
| Existing | 2010–26 | 283,696 | 0.014 | **0.034** | 0.052 | 0.066 |
| Change of ownership | 2018–26 | 39,818 | 0.005 | 0.020 | 0.037 | – |
| Existing | 2018–26 | 135,305 | 0.016 | 0.039 | 0.063 | – |
| Startup / existing | 2010–14 | 24,325 / 87,783 | 0.020 / 0.012 | 0.049 / 0.031 | 0.070 / 0.047 | 0.084 / 0.058 |
| Startup / existing | 2015–19 | 37,432 / 91,776 | 0.022 / 0.015 | 0.053 / 0.037 | 0.074 / 0.056 | 0.092 / 0.073 |
| Startup / existing | 2020–21 | 11,628 / 26,658 | 0.016 / 0.005 | 0.038 / 0.019 | – | – |
| Startup / existing | 2022–26 | 32,236 / 77,479 | 0.016 / 0.023 | – | – | – |
| Startup, SBA Express | 2010–26 | 14,014 | 0.015 | 0.036 | 0.048 | 0.054 |
| Startup, other Express | 2010–21 | 1,688 | 0.066 | 0.111 | 0.132 | 0.140 |
| Startup, PLP | 2010–26 | 62,917 | 0.018 | 0.047 | 0.070 | 0.088 |
| Startup, non-delegated | 2010–26 | 27,002 | 0.020 | 0.054 | 0.077 | 0.096 |
| Startup | 2004–05 | 1,898 | 0.061 | 0.130 | 0.188 | 0.218 |
| All loans | 2004–05 | 103,299 | 0.051 | 0.121 | 0.173 | 0.198 |

"Other Express" is Patriot, Community and Export Express; "non-delegated" is 7(a) General,
Small Loan Advantage, Community Advantage and the remaining methods.

- Startup loans charge off more than existing firms' loans in every cohort through FY2021.
  FY2022+ is the exception at 3 years (0.016 against 0.023), with an existing-firm figure
  above every earlier cohort's; these cohorts have the shortest follow-up and the most
  loans hidden in `EXEMPT`, so their 3-year figures aren't comparable.
- Payoff is common: 35–52% of loans are paid in full by year 5 and 75–89% by year 10
  across the FY2010–26 groups.
  Treating payoff as plain censoring (1 − KM) roughly doubles the 10-year startup figure
  (0.169 against 0.086).
- **FY2004–05**, the closest period match to the KFS cohort: 20.1% of startup loans were
  charged off by year 8, against 18.3% for all loans of those years. The period (loans
  that met the Great Recession) drives most of it, not startup status. `BusinessAge` is a
  placeholder code for most FY2004 loans, so 1,589 of the 1,898 startups are FY2005
  approvals, and interest rate is blank; these rows are descriptive only. The KFS
  P(failure by year 8) = 0.448 is a different event in a different population.

**Model A analogue: Cox on startup loans**, strata approval FY. Financing terms: log loan
amount, a ≤ $150k flag, an exactly-$150k flag, a 90%-guarantee flag, interest rate,
variable rate, collateral, SBA Express, other Express, delegated (PLP) lender. Firm: legal
form, franchise, log jobs supported, industry, region. Lender: log of its same-FY 7(a)
approvals. Guarantee share follows program rules (85% up to $150k, 75% above, 50% Express,
90% in the FY2010–11 and FY2021 relief windows), so it enters only as rule markers. N =
105,613, 6,295 events, C = 0.702 (in-sample, pairs within approval FY). A Schoenfeld test
on a 20k subsample rejects PH at p < 0.01 for 4 of 34 covariates (log amount, territory,
≤ $150k, PLP), so those HRs are averages over follow-up.

| Variable | Startups, charge-off | Pooled, charge-off | Startups, early payoff |
|---|---|---|---|
| log loan amount | 0.77 (0.74–0.80) | 0.82 (0.80–0.83) | 1.00 (0.99–1.01) |
| loan ≤ $150k | 1.07 (0.98–1.17) | 1.26 (1.20–1.32) | 1.11 (1.07–1.15) |
| loan exactly $150k | **1.74 (1.59–1.90)** | 1.60 (1.53–1.68) | 0.77 (0.74–0.81) |
| 90% guarantee | 0.92 (0.81–1.05) | 1.02 (0.97–1.08) | 0.96 (0.92–1.01) |
| interest rate, per pp | 1.31 (1.27–1.35) | 1.31 (1.30–1.33) | 0.98 (0.97–0.99) |
| variable rate | 1.24 (1.16–1.33) | 1.22 (1.18–1.26) | 1.01 (0.98–1.03) |
| collateral | 0.95 (0.87–1.04) | 0.87 (0.84–0.90) | 1.09 (1.06–1.13) |
| SBA Express | 0.56 (0.51–0.62) | 0.64 (0.61–0.67) | 1.23 (1.19–1.27) |
| other Express | 0.67 (0.57–0.79) | 0.59 (0.55–0.64) | 0.88 (0.82–0.95) |
| delegated (PLP) lender | 0.88 (0.82–0.94) | 0.75 (0.73–0.78) | 1.09 (1.07–1.12) |
| franchise | **1.42 (1.34–1.51)** | 1.24 (1.19–1.29) | 1.08 (1.05–1.10) |
| individual borrower (vs corporation) | 0.89 (0.80–0.99) | 0.91 (0.87–0.95) | 0.95 (0.92–0.99) |
| log1p jobs supported | 1.05 (1.01–1.08) | 1.07 (1.05–1.08) | 1.01 (1.00–1.03) |
| log lender volume | 1.05 (1.03–1.06) | 1.06 (1.05–1.07) | 0.98 (0.98–0.99) |

- **Rate.** Higher and variable rates go with more charge-offs. That most likely reflects
  lenders pricing risk into the rate within SBA's caps; the data can't separate it from an
  effect of the rate itself.
- **The $150k line.** $150,000 is the top of the 85%-guarantee tier. The share of all
  loans approved at exactly that amount rises unevenly, from 3.4% in FY2010–14 to 8.4% in
  FY2022+ (among startup loans 4.4% to 8.4%, peaking at 11.5% in FY2020–21). Those
  startup loans charge off at 1.74 times the rate of other startup loans and pay off early
  less often (0.77). Once they are marked, the ≤ $150k tier adds nothing for
  startups. A loan sized to a program line rather than to the project is a risk marker set
  at approval.
- **Express.** On approval FY alone, SBA Express startup loans charge off at 0.76
  (0.70–0.83) times the rate of non-delegated loans (PLP 0.89), and the other Express
  programs at 1.63 (1.42–1.87). Express loans are small and small non-Express loans charge
  off most, so conditioning on size lowers both: SBA Express to 0.56, other Express to 0.67.
  Part of SBA Express's lower incidence is faster payoff (52% of its startup loans paid by
  year 5, against 35–38% for the other groups). Why Express loans of a given size do
  better isn't something these data can say.
- **Franchise.** Franchise startups charge off at 1.42 times the rate of other startups.
- **Confounding.** The original term and the loan's purpose (real estate vs working
  capital) are unobserved, and the size, rate, Express and collateral HRs carry them.

**Pooled: are funded startups riskier than funded existing firms?** All 511,742 loans
(511,679 with complete covariates for the adjusted and bound columns), existing as
reference, strata approval FY:

| BusinessAge | HR, strata only | HR, + loan, firm, lender | HR, bound (overdue `EXEMPT` = charge-off) |
|---|---|---|---|
| startup | 1.37 (1.33–1.41) | **1.33 (1.29–1.38)** | 1.34 (1.30–1.38) |
| new | 1.19 (1.14–1.24) | 1.23 (1.17–1.28) | 1.22 (1.17–1.27) |
| change of ownership | 0.59 (0.55–0.64) | 0.90 (0.83–0.98) | 0.96 (0.89–1.03) |
| unknown | 1.29 (1.23–1.35) | 1.17 (1.12–1.23) | 1.17 (1.12–1.23) |

**Finding:** conditional on loan terms, a startup's loan is charged off at about 1.33
times the rate of an existing firm's loan approved in the same FY, and the observed loan,
firm and lender traits explain only 9% of the raw gap (log HR 0.314 → 0.285). Buying an
existing business has the lowest raw risk, but once loan terms are controlled most of
that advantage goes. Adjusted C = 0.721.

**Model B/C analogues: four pre-declared interactions** on the pooled sample (log amount
centred; main effects are for all non-startup loans):

| Term | HR (95% CI) | z |
|---|---|---|
| B: franchise × log amount | 0.91 (0.88–0.94) | −5.4 |
| B: franchise × startup | **1.42 (1.31–1.53)** | 8.9 |
| C: startup × log amount | 1.01 (0.99–1.04) | 1.1 |
| C: startup × collateral | 1.07 (0.98–1.16) | 1.4 |

**Finding:** the franchise penalty is a startup effect, and it shrinks for larger loans.
At the mean log loan size (about $250k) the franchise HR is 1.03 (0.97–1.09) for
non-startup loans and 1.46 (1.39–1.54) for startups. A franchise system doesn't stand in
for an operating history: if it did, franchising would help startups more than
established firms, and it hurts them more. Loan size and
collateral work the same way for startups and others.

**Competing exits.** A cause-specific Cox for early payoff (PIF more than a year before the
current maturity: 79% of startup payoffs) barely discriminates (C = 0.548 within FY). The
$150k flag, rate, SBA Express, PLP and lender volume push the two exits in opposite
directions (table above, third column); franchise loans are more likely to end both ways.

**Bound for withheld loans.** 2,500 `EXEMPT` loans (593 startups) are still active more
than a year past their current maturity, almost surely in default or liquidation.
Counting them as charged off raises the 10-year CIF from 0.086 to 0.095 for startups and
0.066 to 0.072 for existing firms, barely moves the 5-year figures (startups 0.048 to
0.049), and moves every HR in the Model A table by less than 0.05 (some industry dummies
move up to 0.17).

**ML and SHAP.** 30k training / 10k test startup loans (578 test charge-offs), 38 features,
no term:

| Model | C overall | C within approval FY |
|---|---|---|
| Cox, approval FY only | 0.530 | 0.500 |
| Cox (linear, ridge) | 0.685 | 0.691 |
| Random Survival Forest | 0.702 | 0.701 |
| Boosted Cox (XGBoost) | 0.699 | 0.696 |
| XGBoost-AFT | 0.707 | 0.703 |
| *Diagnostic: XGBoost-AFT on the current term alone* | *0.902* | *0.902* |

**Finding:** without the rewritten term, out-of-sample C is 0.68–0.71 (0.69–0.70 within
FY), close to the KFS's 0.684–0.697 ([EXTENSIONS.md](EXTENSIONS.md) 4a, 4c). The flexible
models add 0.014–0.022 overall and at most 0.012 within FY; by a Hanley–McNeil
approximation a C on 578 test events has a standard error near 0.01, so the gain is at the
edge of noise. The largest mean |SHAP| values are log amount, approval FY and rate, and
the three strongest exact SHAP interactions involve approval FY (rate × FY, log amount ×
FY, PLP × FY). A second XGBoost-AFT on 30k / 10k loans of all ages with the `BusinessAge`
dummies (42 features, 495 test charge-offs, C = 0.761, 0.741 within FY) ranks the pooled
pairs, and there Cox and SHAP disagree: franchise × startup (Cox z = 8.9) gets an
interaction of exactly zero, because the trees never use the two together (as for 510 of
861 pairs), while the Cox-null startup × size ranks 21st. The thesis's interactions and
the H-statistic disagreed the same way on the KFS.

**What doesn't transfer.** LIML-IV needs a later revenue or employment outcome, and there
is none: `JobsSupported` is the lender's unaudited estimate at approval. The founder,
competitive-advantage, IP and demographic covariates have no SBA counterpart.

**Caveats.**
- Every CIF is a lower bound: charge-off lags default by years, and SBA withholds the
  status of delinquent and in-liquidation loans. The HRs can be biased either way; the
  bound refits move them both up and down.
- Charge-off is a loss, not a default: a defaulted loan whose collateral repays it can
  close as paid in full, so the size and collateral HRs mix default with loss.
- Under CARES Act section 1112 and the 2020 Economic Aid Act, SBA paid principal and
  interest on most 7(a) loans for several months in 2020–21, delaying charge-offs for
  loans still outstanding then.
- Lender volume is a same-FY proxy measured on the loan's current assignee.
- These are bank-underwritten, guaranteed term loans, not a startup cohort, and borrower
  dedupe on name + ZIP is approximate.

Outputs: `output/tables/refresh_sba_*.csv`.

## SEC Regulation Crowdfunding: survival of the crowd-funded startup

Regulation Crowdfunding (Reg CF, since May 2016) lets a private firm sell securities to
the public through an online portal. The SEC's structured data carry each offering's
security type, target and portal, the issuer's date of incorporation, and revenue, employees,
assets and debt at the offering and in every annual report (Form C-AR). That makes it the
closest public match to the paper: financing type varies across firms, and later reports
give revenue and employment. `src/refresh/regcf_build.py` reads the 42 quarterly
Crowdfunding Offerings Data Sets (2016Q2–2026Q3) and the EDGAR full-index master files,
both cut at 2026-09-30.

**Sample.** The unit is the issuer, and its first original Form C is the index offering:
9,166 issuers, of which 4,498 (49.1%) are funded by that offering's own filings, 3,517
unknown, 887 withdrawn and 264 failed. Funding evidence is a C-U reporting a close or 100%
of the target (3,638 issuers), or else a C-AR for a fiscal year that ended after the first
Form C and before any second one (860 issuers, who enter the risk set at that C-AR: left
truncation). The main sample is **3,065 funded startups**, at most 5 years old at their
first Form C.

**Clock and events.** The clock starts at the offering close (the first closing C-U, else
the deadline, else one year before the first C-AR for 113 startups), and each issuer's first event counts, over a window that ends 12 months
before the data cutoff:

- **Failure proxy: going dark.** The issuer files nothing on EDGAR after its last filing,
  and its next annual report comes due. The event is dated at that missed due date (April
  29 or 30). Insider and holder reports and SEC letters never count as signs of life, nor
  do C-Us on the index offering filed more than 180 days after the close (mostly portal
  adjustments). A firm that sold securities
  must file a C-AR each year until a Rule 202(b) termination, but many simply stop, so
  this measures filing, not closing. Twenty terminations (C-TR) filed before any C-AR,
  most likely dissolution or repurchase, count as failures too.
- **Follow-on raise**, the competing success event in the role M&A plays in the KFS: a
  Form D, Form 1-A, S-1 or new Form C filed more than 30 days after the close.
- **Censored**: still filing, or a C-TR after at least one C-AR (reason unknown).

Startups: 1,507 failures, 705 follow-on raises, 853 censored (434 of them reporting exits).

| Startups, n = 3,065 | 1 y | 2 y | 3 y | 4 y |
|---|---|---|---|---|
| P(failure), Aalen–Johansen with delayed entry | 0.371 | 0.528 | 0.604 | 0.643 |
| P(follow-on raise) | 0.174 | 0.253 | 0.276 | 0.296 |
| At risk | 1,157 | 456 | 164 | 54 |

Five-year figures aren't possible (16 startups at risk). The first-year figure depends on
which fiscal year the first C-AR is taken to cover: the rule used (the year before the
close if the offering was open at that year end and closed before that year's report was
due) matches the year actually reported for 78.5% of the 1,881 C-U-funded issuers (all
ages) that file a C-AR after the close, against 60.9% for "always the close year", which gives 0.278 at 1 year. From 2 years on the two agree
within 0.006.

At 2 years, failure is 0.73 for debt offerings, 0.37–0.45 for common, preferred and SAFE,
and 0.48 for other securities (mostly LLC units and revenue share). It rises across cohorts (0.40, 0.53 and 0.63 for
2016–19, 2020–21 and 2022+), partly through composition: without the two debt portals,
whose share grows from 6% to 28%, it is 0.38, 0.43 and 0.53.

**Going dark is partly a portal effect.** The two debt portals, Mainvest and Honeycomb,
average 0.08 and 0.28 annual reports per funded issuer, and 82% and 68% of their
startups go dark first. Two of the eight largest portals stopped listing during the window (Mainvest in April
2024, SI in December 2022). Security type and portal are nearly collinear: 609 of the 829
debt-funded startups are on the two debt portals, and 639 of the 704 SAFEs on Republic
(OpenDeal) or Wefunder.

**Model A analogue** (Cox on startups, strata year of the first Form C, delayed entry).
Financing: security type (common the reference), log amount raised, log raised / target,
the portal's fee, prior debt at the offering (the `debtfin` analogue), a Form D in the 3
years before, and dummies for the top 8 intermediary brands. Human-capital proxies: the
number of people signing the Form C and whether one signs as founder. Firm: age, legal
form, Delaware incorporation, region, pre-revenue, log revenue (centred at the median
revenue firm, so pre-revenue compares with a typical revenue firm), employees, assets,
losses, cash share. There is no education, experience or industry field.
Concordance within strata is 0.690 (0.678 counting only pairs at risk at the same time).

| Covariate | HR (95% CI) | All ages | Funded via C-U | Intermediary strata | Calendar time |
|---|---|---|---|---|---|
| Debt (vs common) | 1.44 (1.06–1.97) | 1.36 | 1.50 | 1.40 | 1.40 |
| SAFE | 1.20 (0.92–1.57) | 1.11 | 1.25 | 1.21 | 1.17 |
| Preferred | 1.19 (0.89–1.59) | 1.11 | 1.22 | 1.19 | 1.03 |
| Log amount raised | 0.879 (0.817–0.946) | 0.875 | 0.861 | 0.863 | 0.876 |
| Log raised / target | 0.791 (0.721–0.867) | 0.782 | 0.795 | 0.805 | 0.782 |
| Pre-revenue (vs a median-revenue firm) | 1.03 (0.89–1.19) | 1.01 | 0.97 | 1.04 | 1.02 |
| Team size (signers) | 1.00 (0.94–1.06) | 1.01 | 1.00 | 0.97 | 1.00 |
| Prior Form D (3 years before) | 0.87 (0.71–1.05) | 0.85 | 0.93 | 0.83 | 0.90 |
| Prior debt (`debtfin`) | 1.00 (0.85–1.17) | 0.99 | 0.99 | 0.98 | 0.98 |

- **Amount raised holds in all ten robustness variants** (p ≤ 0.008); four are shown beside the main fit. Raising
  more against a fixed target gives HR 0.70 (0.65–0.74) per log point.
- **The debt HR is suggestive, not a finding.** It runs 1.31–1.50 across the variants,
  significant in nine of ten, and drops to 1.31 (p 0.11) without issuers whose C-Us run on
  past the close and to 1.32 when follow-on raisers are dropped. With portal dummies in
  the model it rests mostly on the 220 debt startups off the two debt portals.
- **Pre-revenue firms don't go dark more often than revenue firms**: 1.03 against the
  median revenue firm, 1.07 and 0.98 against the 25th and 75th percentiles. (An earlier
  draft got 1.57 by comparing pre-revenue firms with firms earning about $1.)
- Prior debt and team size are flat at 1.00. Model A also carries a flag for issuers
  whose raise is taken from the target; it marks all 476 left-truncated issuers and 139
  of the 2,589 C-U-funded ones, its HR of
  0.56 moves to 0.74 among C-U-funded issuers and 0.93 on calendar time, and it isn't a
  finding.
- A rank-time Schoenfeld test on the 2,589 C-U-funded startups flags no covariate at
  p < 0.01; identity time flags log amount raised (p 0.007) and non-US issuers (10 firms).

**Model B/C analogues.** Three interactions declared before fitting, all null: team size ×
equity 0.93 (0.82–1.06), pre-revenue × amount raised 1.01 (0.92–1.11), firm age × SAFE
0.99 (0.89–1.09).

**Competing risks.** Raising more pushes the two events apart, and it holds among issuers
funded via C-U and on calendar time:

| Covariate | Going dark HR | Follow-on HR | Via C-U: dark / follow-on | Calendar time: dark / follow-on |
|---|---|---|---|---|
| Log amount raised | 0.88 | 1.16 | 0.86 / 1.14 | 0.88 / 1.16 |
| Log raised / target | 0.79 | 1.28 | 0.80 / 1.31 | 0.78 / 1.28 |

Both events are filings (a follow-on is mostly a new Form C, 446 of 705, and any later
filing postpones going dark), so this says issuers that raise more keep reporting and
come back to raise again: an activity signal, not proof the firm survived. A prior Form D
predicts a follow-on raise (HR 1.25) but not failure; 61% of those issuers' follow-ons are
another Form D, against 27% for the rest. Dropping the follow-on raisers, as the thesis
dropped acquired firms, moves the debt HR from 1.44 to 1.32 (not significant) and
preferred from 1.19 to 1.08.

**LIML-IV does not transfer.** The outcomes are log revenue and employees in the last
fiscal year after the Form C's that ends inside each issuer's window, with revenue and
employees at the offering as the lags, as in `liml_models.py`. Neither instrument works:

- The thesis's instrument (Cox-predicted survival at the last event time), rebuilt the same
  way, has the wrong sign in the first stage (−0.39; F 4.3, partial R² 0.0012).
- A variant at each issuer's own horizon is stronger (F 20) but is identified only by
  follow-up length and the Cox functional form; its survival effect is not significant
  (revenue −0.98, z −0.53).
- Revenue is observed only for issuers that keep filing: 43% of startups have no later
  report, so their last revenue is their offering revenue. The OLS survival coefficient
  (0.78, z 5.2) falls to −0.03 (z −0.17) once an indicator for having filed is added. It
  is a filing effect.

**ML** (the 2,589 C-U-funded startups, 75/25 split, 327 test events):

| Model | C overall | C within year of first Form C |
|---|---|---|
| Year alone | 0.58 | 0.50 |
| Linear Cox | 0.713 | 0.688 |
| Random Survival Forest | 0.709 | 0.688 |
| Gradient-boosted Cox | 0.704 | 0.683 |
| XGBoost-AFT | 0.707 | 0.684 |

The flexible models add nothing over the linear Cox. XGBoost-AFT's largest SHAP features
are the amount raised, raised / target, cash share of assets and the cohort year. The
pre-declared interactions get no stable SHAP signal: team × equity is zero; pre-revenue ×
amount is zero as coded (the booster never splits on pre-revenue) but ranks 40 of 666 when
the first report is dated to the close year; and age × SAFE ranks 18 of 666 as coded and
falls to zero under that dating.

**What transfers, and what doesn't.** Survival analysis and competing risks carry over,
with a reporting proxy as the failure event; the amount raised, in level and against the
target, is the one financing signal that survives every check. Founder human capital, industry, the LIML selection
correction and any causal reading of the security-type or portal HRs do not.

**Caveats.**
- The date of going dark is a convention (see the first-year figures above); 31 startups
  go dark within 30 days of a close just before an April due date.
- About 3% of the C-ARs that do get filed arrive more than 12 months late, so a few issuers
  coded dark may yet file.
- 18 dark startups share their name with another CIK; for 7 of them that CIK starts filing
  around their last filing, which may be a re-registration rather than going dark.
- Offering revenue is often two fiscal years old for Form Cs filed in January or February,
  and the prior Form D lookback is complete only from 2019.
- Intermediaries are grouped by the first word of their name, which merges ten pairs of
  entities of the same firm (StartEngine's portal and broker-dealer, Republic's two
  OpenDeal entities and so on).

Outputs: `output/tables/refresh_regcf_*.csv`.

## What would take restricted data

- **Annual Business Survey + Longitudinal Business Database** (Census, in a Federal
  Statistical Research Data Center): startup capital sources, owner education and
  experience, and survival for 2017+ cohorts. The real KFS successor in content; needs an
  approved proposal, and only disclosure-reviewed aggregates leave the enclave.
- **Fed Small Business Credit Survey** restricted-use files (from the 2022 survey, by
  application): financing applications and outcomes by firm age, but each year is a new
  sample with no follow-up, so no survival.
- **UK Longitudinal Small Business Survey** (2015–2024 panel, via the UK Data Service): an
  international replication with finance questions.
