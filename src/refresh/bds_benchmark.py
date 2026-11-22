"""Refresh: Census BDS cohort survival as a benchmark for the KFS 2004 cohort.

The Business Dynamics Statistics (BDS, 2023 release) count US employer firms by
firm age each March. Firms of age a in year c+a over firms of age 0 in year c give a
survival ratio for every birth cohort from 1978, set here beside the KFS 2004 cohort:
  1. BDS ratios at ages 1-5: firms still counted (an acquired firm drops out),
     1 - cumulative firm deaths / firms at age 0 (acquisition is not a death), and
     employment retention
  2. KFS Kaplan-Meier at t = 1..7, all firms and firms with employees at baseline:
     paper coding, failure only and failure-or-M&A (extended coding), unweighted and
     with the baseline weight
  3. a strict KFS analogue of the BDS count: baseline employers still operating with
     >= 1 employee at follow-up k, with bounds for nonresponse
  4. BDS 2004/2005 sector survival reweighted to the KFS employer mix
  5. where the 2004/2005 cohorts and each KFS curve rank among all BDS cohorts
KFS follow-up k reports on calendar year 2004+k, so t = k sits nearest BDS age k of
the 2005 cohort (March 2005+k), the cohort where most KFS employers first have March
employment. The 2004 cohort (March 2004+k) is the neighbour.

Inputs: data/raw/bds/bds2023_{fa,sec_fa}.csv (downloaded if missing, MD5 checked
against the 25 Sep 2025 vintage), data/processed/{analysis,extended}.parquet, and the
baseline weight, NAICS and per-wave status and employees from the raw KFS file.
Writes output/tables/refresh_bds_*.csv and output/figures/refresh_bds_survival.html.

Run: uv run python src/refresh/bds_benchmark.py
"""
from __future__ import annotations
import hashlib
import sys
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyreadstat
from lifelines import KaplanMeierFitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
import build_dataset as B

BDS_URL = "https://www2.census.gov/programs-surveys/bds/tables/time-series/2023/"
BDS_RAW = C.ROOT / "data" / "raw" / "bds"
BDS_FILES = {"fa": "bds2023_fa.csv", "sec_fa": "bds2023_sec_fa.csv"}
BDS_MD5 = {"fa": "a0e256ce7e2065e71374f910db13d98b",       # Last-Modified 25 Sep 2025
           "sec_fa": "bb0027262576027b9b2adcbef4b4a8ca"}
NUM = ["firms", "emp", "firmdeath_firms"]
AGES = [1, 2, 3, 4, 5]                 # single-year BDS ages after 0
T_KFS = [1, 2, 3, 4, 5, 6, 7]
BDS_SECTORS = ["11", "21", "22", "23", "31-33", "42", "44-45", "48-49", "51", "52",
               "53", "54", "55", "56", "61", "62", "71", "72", "81"]
GROUPS = {"1978-1989": (1978, 1989), "1990-1999": (1990, 1999),
          "2000-2009": (2000, 2009), "2010-2018": (2010, 2018)}
SINGLE = [2004, 2005, 2018, 2019, 2020, 2021, 2022]
MATCH = [2004, 2005]                   # BDS cohorts set beside KFS
KFS_SERIES = ["kfs_active_all_w", "kfs_active_known_w", "kfs_active_known_w_ts",
              "kfs_paper_emp_w", "kfs_paper_emp", "kfs_paper_all_w", "kfs_exit_emp_w",
              "kfs_ext_emp_w"]
WEIGHT = "wgt_final_0"                 # KFS baseline weight
EMP0 = C.EMPLOYMENT[0]                 # c5_num_employees_0: "00".."24", "25+", blank
TABLES = C.OUTPUT / "tables"
FIG = C.OUTPUT / "figures"


# ------------------------------------------------------------------ BDS
def _fetch() -> None:
    """Download missing BDS CSVs; warn if one differs from the vintage the docs quote."""
    BDS_RAW.mkdir(parents=True, exist_ok=True)
    for key, name in BDS_FILES.items():
        path = BDS_RAW / name
        if not path.exists():
            print(f"downloading {BDS_URL}{name}")
            urllib.request.urlretrieve(BDS_URL + name, path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)
        if hashlib.md5(path.read_bytes()).hexdigest() != BDS_MD5[key]:
            print(f"  warning: {name} is not the 25 Sep 2025 vintage (Census revises "
                  "releases); numbers may differ from the docs")


def load_bds(key: str, by: list[str]) -> pd.DataFrame:
    """Single-year firm ages 0-5; suppression flags (X, D, S, N) become NaN."""
    df = pd.read_csv(BDS_RAW / BDS_FILES[key], usecols=["year", "fage"] + by + NUM,
                     dtype=str)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["year"] = df["year"].astype(int)
    label = df["fage"].str.split(") ", regex=False).str[1]     # "a) 0" -> "0"
    df["age"] = pd.to_numeric(label, errors="coerce")
    return df[df["age"].between(0, 5)].astype({"age": int}).drop(columns="fage")


def cohort_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """One row per (cohort, age 1-5) the release covers. Deaths at age k in year c+k
    are cohort-c firms that exited in their entirety in the year to March c+k."""
    base = (df[df["age"] == 0].rename(columns={"year": "cohort", "firms": "firms0",
                                               "emp": "emp0"})
            [by + ["cohort", "firms0", "emp0"]])
    out = (df[df["age"] >= 1].assign(cohort=lambda d: d["year"] - d["age"])
           .merge(base, on=by + ["cohort"]).sort_values(by + ["cohort", "age"])
           .reset_index(drop=True))
    out["deaths_cum"] = out.groupby(by + ["cohort"])["firmdeath_firms"].cumsum()
    out["surv_firms"] = out["firms"] / out["firms0"]
    out["surv_nodeath"] = 1 - out["deaths_cum"] / out["firms0"]
    out["emp_retention"] = out["emp"] / out["emp0"]
    counts = ["firms0", "firms", "deaths_cum", "emp0", "emp"]
    out[counts] = out[counts].round().astype("Int64")
    return out[by + ["cohort", "age", "year", "firms0", "firms", "surv_firms",
                     "deaths_cum", "surv_nodeath", "emp0", "emp", "emp_retention"]]


def cohort_summary(coh: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group means of cohort ratios (s1-s5 firms, er5 employment retention at age 5)
    and, per age, where the 2004/2005 cohorts rank among all cohorts (1 = highest)."""
    s, nd, er = (coh.pivot(index="cohort", columns="age", values=v)
                 for v in ("surv_firms", "surv_nodeath", "emp_retention"))
    spans = GROUPS | {str(c): (c, c) for c in SINGLE}
    summary = pd.DataFrame([{"group": g, "n_cohorts": len(s.loc[lo:hi]),
                             **{f"s{a}": s.loc[lo:hi, a].mean() for a in AGES},
                             "er5": er.loc[lo:hi, 5].mean()}
                            for g, (lo, hi) in spans.items()]).set_index("group")
    ranks = []
    for a in AGES:
        sa, ea = s[a].dropna(), er[a].dropna()
        rs, re_ = (x.rank(ascending=False, method="min") for x in (sa, ea))
        ranks.append({"age": a, "n_cohorts": len(sa),
                      **{f"rank_{c}": int(rs[c]) for c in MATCH},
                      "min": sa.min(), "min_cohort": sa.idxmin(), "median": sa.median(),
                      "max": sa.max(), "max_cohort": sa.idxmax(),
                      "nodeath_max": nd[a].max(), "nodeath_max_cohort": nd[a].idxmax(),
                      **{f"er_rank_{c}": int(re_[c]) for c in MATCH},
                      "er_median": ea.median()})
    return summary, pd.DataFrame(ranks).set_index("age")


def placement(coh: pd.DataFrame, side: pd.DataFrame, series: list[str]) -> pd.DataFrame:
    """Per age, the number of BDS cohorts with lower survival than each KFS curve."""
    wide = coh.pivot(index="cohort", columns="age", values="surv_firms")
    return pd.DataFrame({f"below_{name}": [int((wide[a].dropna() < side.loc[a, name]).sum())
                                           for a in AGES] for name in series},
                        index=pd.Index(AGES, name="age"))


# ------------------------------------------------------------------ KFS
def _bds_sector(naics2: str) -> str | None:
    for group in ("31-33", "44-45", "48-49"):
        lo, hi = group.split("-")
        if naics2.isdigit() and int(lo) <= int(naics2) <= int(hi):
            return group
    return naics2 if naics2 in BDS_SECTORS else None   # 92 is outside BDS scope


def _employees(col: pd.Series) -> pd.Series:
    """KFS employee counts are strings with wave-specific top codes ("25+",
    "26-60", "61+"): keep the leading number, blank -> NaN."""
    return pd.to_numeric(col.astype("string").str.extract(r"^\s*(\d+)")[0],
                         errors="coerce")


def kfs_baseline() -> pd.DataFrame:
    """Baseline weight, employees (c5, which leaves out the owners) and BDS sector."""
    raw, _ = pyreadstat.read_dta(str(C.RAW_DTA),
                                 usecols=["mprid", WEIGHT, EMP0, C.NAICS_COL])
    raw["emp0"] = _employees(raw[EMP0])
    raw["employer0"] = raw["emp0"].gt(0)
    naics2 = raw[C.NAICS_COL].astype("string").str.replace(r"\D", "", regex=True).str[:2]
    raw["sector"] = naics2.fillna("").map(_bds_sector)
    return raw[["mprid", WEIGHT, "emp0", "employer0", "sector"]]


def km(df: pd.DataFrame, event: pd.Series, label: str, weighted: bool) -> pd.DataFrame:
    kmf = KaplanMeierFitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")       # non-integer survey weights
        kmf.fit(df["duration"], event, weights=df[WEIGHT] if weighted else None,
                label=label)
    s = kmf.survival_function_at_times(T_KFS).values
    ci = kmf.confidence_interval_.reindex(T_KFS, method="ffill").values
    print(f"=== KM {label}: N={len(df)}, events={int(event.sum())}"
          f"{' (weighted)' if weighted else ''} ===  "
          + "  ".join(f"S({t})={v:.3f}" for t, v in zip(T_KFS, s)))
    return pd.DataFrame({"series": label, "t": T_KFS, "n": len(df),
                         "events": int(event.sum()), "weighted": weighted,
                         "survival": s,
                         "ci_lower": np.nan if weighted else ci[:, 0],
                         "ci_upper": np.nan if weighted else ci[:, 1]})


def kfs_curves(paper: pd.DataFrame, ext: pd.DataFrame) -> pd.DataFrame:
    out = []
    for sample, p, e in [("all", paper, ext),
                         ("emp", paper[paper["employer0"]], ext[ext["employer0"]])]:
        for w in (False, True):
            sfx = "_w" if w else ""
            out.append(km(p, p["event"], f"kfs_paper_{sample}{sfx}", w))
            out.append(km(e, e["event_type"].eq(1).astype(int),
                          f"kfs_ext_{sample}{sfx}", w))
            if sample == "emp":   # failure or sale/merger: exit as an independent firm
                out.append(km(e, e["event_type"].isin([1, 2]).astype(int),
                              f"kfs_exit_{sample}{sfx}", w))
    return pd.concat(out, ignore_index=True)


def kfs_waves(ext: pd.DataFrame) -> pd.DataFrame:
    """Per follow-up k: build_dataset's wave state, a temporary-stop flag (status
    431, not sold/merged) and the employee count, for every extended-sample firm."""
    cols = (["mprid"] + [C.STATUS[k] for k in T_KFS] + C.OUT_OF_BUSINESS
            + [C.EMPLOYMENT[k] for k in T_KFS])
    raw, _ = pyreadstat.read_dta(str(C.RAW_DTA), usecols=cols)
    d = ext[["mprid"]].merge(raw, on="mprid", how="left", validate="1:1")
    out = {"mprid": d["mprid"]}
    for k in T_KFS:
        status, a10 = B._num(d, C.STATUS[k]), B._num(d, C.OUT_OF_BUSINESS[k - 1])
        state = pd.Series([B._classify_wave(st, a) for st, a in zip(status, a10)],
                          index=d.index)
        out[f"state_{k}"] = state
        out[f"temp_{k}"] = status.eq(C.TEMP_STOP_CODE) & state.eq("out_of_business")
        out[f"emp_{k}"] = _employees(d[C.EMPLOYMENT[k]])
    waves = pd.DataFrame(out)
    states = waves[[f"state_{k}" for k in T_KFS]]
    waves["last_alive"] = (states.eq("alive") * np.array(T_KFS)).max(axis=1)
    return waves


def kfs_employer_active(ext: pd.DataFrame, waves: pd.DataFrame) -> pd.DataFrame:
    """Strict KFS analogue of the BDS count: of the firms with employees at baseline,
    the weighted share operating with >= 1 employee at follow-up k. c5 leaves out the
    owners, so an owner-only corporation (a BDS employer if it pays its officers)
    counts as inactive. Zero employees is not absorbing; out of business and
    sold/merged are. 'known' leaves out firms that did not respond at k or gave no
    employee count, 'all' counts them inactive. '_ts' counts a temporary stop (431)
    as inactive at k only: BDS does not count an establishment's year without
    employment as a closing."""
    d = ext.loc[ext["employer0"], ["mprid", WEIGHT]].merge(waves, on="mprid",
                                                          validate="1:1")
    w = d[WEIGHT]
    gone = gone_ts = pd.Series(False, index=d.index)
    rows = []
    for k in T_KFS:
        state, temp, emp = d[f"state_{k}"], d[f"temp_{k}"], d[f"emp_{k}"]
        exit_k = state.isin(["out_of_business", "sold_merged"])
        gone, gone_ts = gone | exit_k, gone_ts | (exit_k & ~temp)
        alive, alive_ts = state.eq("alive") & ~gone, state.eq("alive") & ~gone_ts
        active, active_ts = alive & emp.gt(0), alive_ts & emp.gt(0)
        known = gone | (alive & emp.notna())
        known_ts = gone_ts | temp | (alive_ts & emp.notna())
        rows.append({"t": k, "n": len(d), "n_known": int(known.sum()),
                     "n_active": int(active.sum()),
                     "active_all_w": w[active].sum() / w.sum(),
                     "active_known_w": w[active].sum() / w[known].sum(),
                     "active_known_w_ts": w[active_ts].sum() / w[known_ts].sum(),
                     "alive_zero_emp_w": (w[alive & emp.eq(0)].sum()
                                          / w[alive & emp.notna()].sum())})
    out = pd.DataFrame(rows).set_index("t")
    print(f"\n=== KFS employers at baseline still operating with >= 1 employee "
          f"(N={len(d)}) ===")
    print(out.round(3).to_string())
    return out


def sector_mix(ext: pd.DataFrame, sec: pd.DataFrame) -> pd.DataFrame:
    emp = ext[ext["employer0"] & ext["sector"].notna()]
    mix = pd.DataFrame({
        "kfs_emp_share": emp["sector"].value_counts(normalize=True),
        "kfs_emp_wshare": emp.groupby("sector")[WEIGHT].sum() / emp[WEIGHT].sum(),
    }).reindex(BDS_SECTORS).fillna(0.0)
    for c in MATCH:
        sub = sec[sec["cohort"] == c]
        firms0 = sub[sub["age"] == 1].set_index("sector")["firms0"]
        mix[f"bds_{c}_share"] = firms0 / firms0.sum()
        mix[f"bds_{c}_s5"] = sub[sub["age"] == 5].set_index("sector")["surv_firms"]
    mix.index.name = "sector"
    return mix


def reweight(sec: pd.DataFrame, cohort: int, shares: pd.Series) -> pd.Series:
    s = sec[sec["cohort"] == cohort].pivot(index="age", columns="sector",
                                           values="surv_firms")
    w = shares.reindex(s.columns).fillna(0.0)
    if s.loc[:, w > 0].isna().any().any():
        print(f"  warning: suppressed sector cells in BDS cohort {cohort}")
    return s.mul(w / w.sum(), axis=1).sum(axis=1)


# ------------------------------------------------------------------ figure
def figure(coh: pd.DataFrame, side: pd.DataFrame) -> None:
    # visualize.py's hues, with a more saturated blue; dash separates series per hue
    palette = {"bds": "#2f6fa8", "paper": "#e76f51", "ext": "#2a9d8f",
               "covid": "#e9c46a"}
    wide = coh.pivot(index="cohort", columns="age", values="surv_firms")
    f1 = go.Figure()
    for a, dash in [(1, "dot"), (3, "dash"), (5, "solid")]:
        f1.add_trace(go.Scatter(x=wide.index, y=wide[a] * 100, name=f"to age {a}",
                                mode="lines", line=dict(width=2, dash=dash,
                                                        color=palette["bds"]),
                                hovertemplate="%{y:.1f}%"))
    for c in MATCH:
        f1.add_trace(go.Scatter(x=[c], y=[wide.loc[c, 5] * 100], mode="markers+text",
                                text=[f"{c}"], textposition="top center",
                                marker=dict(size=9, color=palette["paper"]),
                                showlegend=False, hoverinfo="skip"))
    # Mar 2020-Mar 2021 is age 1->2 for 2019, age 0->1 for 2020, the birth year for 2021
    f1.add_vrect(x0=2018.5, x1=2021.5, fillcolor=palette["covid"], opacity=0.2,
                 line_width=0, annotation_text="2019-21: Mar 2020-Mar 2021 in ages 0-2",
                 annotation_position="top left")
    f1.update_layout(title="BDS employer-firm cohorts: share still counted at age a",
                     xaxis_title="Cohort (year at firm age 0)",
                     yaxis_title="Firms at age a / firms at age 0 (%)", height=460,
                     hovermode="x unified", template="plotly_white")

    f2 = go.Figure()
    curves = [("bds_2005", "BDS 2005 cohort", palette["bds"], "solid"),
              ("bds_2004", "BDS 2004 cohort", palette["bds"], "dash"),
              ("bds_2010_2018", "BDS 2010-18 mean", palette["bds"], "dot"),
              ("kfs_paper_emp_w", "KFS employers, paper coding (weighted)",
               palette["paper"], "solid"),
              ("kfs_exit_emp_w", "KFS employers, failure or M&A (weighted)",
               palette["ext"], "solid"),
              ("kfs_active_known_w", "KFS employers, operating with >= 1 employee "
               "(strict, weighted)", palette["ext"], "dash"),
              ("kfs_paper_all_w", "KFS all firms, paper coding (weighted)",
               palette["paper"], "dot")]
    for col, name, color, dash in curves:
        y = np.array([1.0] + side[col].tolist(), dtype=float) * 100
        f2.add_trace(go.Scatter(x=[0] + T_KFS, y=y, name=name, mode="lines+markers",
                                connectgaps=False, line=dict(width=2, dash=dash,
                                                             color=color),
                                marker=dict(size=8), hovertemplate="%{y:.1f}%"))
    f2.update_layout(title="KFS 2004 cohort against BDS employer-firm cohorts",
                     xaxis_title="Years (BDS firm age; KFS follow-up wave)",
                     yaxis_title="Surviving (%)", yaxis_range=[0, 100], height=500,
                     hovermode="x unified", template="plotly_white")

    FIG.mkdir(parents=True, exist_ok=True)
    page = ("<!doctype html><html><head><meta charset='utf-8'>"
            "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
            "<title>BDS cohort survival benchmark</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:1100px;"
            "margin:2rem auto;padding:0 1rem;color:#222}</style></head><body>"
            + f1.to_html(full_html=False, include_plotlyjs=False)
            + f2.to_html(full_html=False, include_plotlyjs=False)
            + "</body></html>")
    (FIG / "refresh_bds_survival.html").write_text(page)
    print("wrote output/figures/refresh_bds_survival.html")


# ------------------------------------------------------------------ main
def main() -> None:
    _fetch()
    coh = cohort_table(load_bds("fa", []), [])
    sec = cohort_table(load_bds("sec_fa", ["sector"]), ["sector"])
    summary, ranks = cohort_summary(coh)
    print(f"=== BDS firms still counted at age a / firms at age 0, cohorts "
          f"{coh.cohort.min()}-{coh.cohort.max()} (group = mean of cohorts) ===")
    print(summary.round(3).to_string())

    base = kfs_baseline()
    paper = pd.read_parquet(C.PROCESSED / "analysis.parquet",
                            columns=["mprid", "duration", "event"]).merge(
        base, on="mprid", how="left", validate="1:1")
    ext = pd.read_parquet(C.PROCESSED / "extended.parquet",
                          columns=["mprid", "duration", "event_type"]).merge(
        base, on="mprid", how="left", validate="1:1")
    waves = kfs_waves(ext)
    att = paper[paper["employer0"]].merge(ext[["mprid", "event_type"]], on="mprid",
                                          validate="1:1")
    att = att[att["event"].eq(1) & att["event_type"].eq(0)]
    lost = waves.loc[waves["last_alive"].eq(0), "mprid"]
    print(f"\nKFS: paper N={len(paper)}, extended N={len(ext)}; employees at baseline: "
          f"{int(paper.employer0.sum())} (paper), {int(ext.employer0.sum())} "
          f"({ext.employer0.mean():.1%}, extended); employee count blank for "
          f"{int(ext.emp0.isna().sum())}")
    print(f"  employers: {len(att)} of {int(paper.loc[paper.employer0, 'event'].sum())} "
          f"paper failures are nonresponse, dated at the last wave answered; "
          f"{int(att.mprid.isin(lost).sum())} never answered after baseline "
          f"(extended: censored at t=1)")
    curves = kfs_curves(paper, ext)
    active = kfs_employer_active(ext, waves)
    mix = sector_mix(ext, sec)
    print("\n=== Sector mix: KFS employer firms vs BDS age-0 firms ===")
    print(mix.round(3).to_string())

    wide = coh.pivot(index="age", columns="cohort", values="surv_firms")
    nodeath = coh.pivot(index="age", columns="cohort", values="surv_nodeath")
    side = pd.DataFrame(index=pd.Index(T_KFS, name="t"))
    for c in MATCH:
        side[f"bds_{c}"], side[f"bds_{c}_nodeath"] = wide[c], nodeath[c]
        side[f"bds_{c}_kfsmix"] = reweight(sec, c, mix["kfs_emp_wshare"])
    side["bds_2010_2018"] = wide.loc[:, 2010:2018].mean(axis=1)
    kfs_wide = curves.pivot(index="t", columns="series", values="survival")
    side = side.join(kfs_wide[sorted(kfs_wide.columns)])
    for c in ["active_all_w", "active_known_w", "active_known_w_ts"]:
        side[f"kfs_{c}"] = active[c]
    print("\n=== BDS vs KFS survival (KFS weighted employers unless marked) ===")
    print(side[[f"bds_{c}{s}" for c in MATCH for s in ("", "_nodeath", "_kfsmix")]
               + ["bds_2010_2018", "kfs_paper_emp_w", "kfs_ext_emp_w", "kfs_exit_emp_w",
                  "kfs_active_all_w", "kfs_active_known_w", "kfs_active_known_w_ts",
                  "kfs_paper_all_w"]].round(3).to_string())

    below = placement(coh, side, KFS_SERIES)
    print("\n=== Where the 2004/2005 cohorts rank among BDS cohorts (1 = highest) ===")
    print(ranks.round(3).to_string())
    print("\n=== BDS cohorts with lower survival than each KFS curve ===")
    print(below.T.to_string())
    s5 = wide.loc[5].dropna()
    for c in KFS_SERIES:
        above = s5[s5 > side.loc[5, c]].index.tolist()
        if 0 < len(above) < 10:
            print(f"  age 5, {c} = {side.loc[5, c]:.3f}: BDS cohorts above it: "
                  f"{', '.join(map(str, above))}")
    ranks = ranks.join(below)

    TABLES.mkdir(parents=True, exist_ok=True)
    for name, df, idx in [("cohort_survival", coh, False), ("cohort_summary", summary, True),
                          ("cohort_rank", ranks, True), ("kfs_km", curves, False),
                          ("kfs_active", active, True), ("industry_mix", mix, True),
                          ("vs_kfs", side, True)]:
        df.round(4).to_csv(TABLES / f"refresh_bds_{name}.csv", index=idx)
    print("wrote output/tables/refresh_bds_{cohort_survival,cohort_summary,cohort_rank,"
          "kfs_km,kfs_active,industry_mix,vs_kfs}.csv")
    figure(coh, side)


if __name__ == "__main__":
    main()
