"""Survival of the crowd-funded startup: CIF, Cox, competing risks and LIML-IV on Reg CF issuers.

Mirrors survival_cox.py, competing_risks.py and liml_models.py on refresh_regcf.parquet
(regcf_build.py). The sample is funded first offerings by issuers at most 5 years old at
their first Form C (all ages is a robustness check). The failure proxy is going dark or a
C-TR before any annual report; a follow-on raise competes. Issuers funded only through a
C-AR enter the risk set late (left truncation) everywhere but the PH test and the "entry
ignored" variant.
  curves  Aalen-Johansen CIF of failure and of follow-on raise, and 1 - KM, at 1-5 years
  cox     Model A analogue (strata = year of the first Form C), Schoenfeld PH test,
          robustness variants, Model B/C analogues with three pre-declared interactions,
          and cause-specific Cox for the follow-on raise
  liml    revenue and employment in the last observed fiscal year on `survived`,
          instrumented by Cox-predicted survival as in liml_models.cox_instrument()
There is no industry field and no founder education or experience: human capital is the
number of people signing the Form C and a founder-title flag. lifelines' concordance for a
stratified fit counts pairs within strata only and ignores delayed entry; an entry-aware C
is logged beside it (refresh_regcf_cox_fit.csv).

Run: uv run python src/refresh/regcf_survival.py [all|curves|cox|liml]
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from linearmodels.iv import IVLIML

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
import regcf_build as B

# oversub is left out: 98.8% of startups accept oversubscription
FINANCING = B.SECURITY_DUMMIES + ["log_raised", "log_raised_ratio", "raised_from_target",
                                  "fee_pct", "debtfin", "prior_regd"]
HUMAN_CAP = ["team_size", "founder_signer"]
# log_rev_c is log revenue centred at the median revenue firm (0 if pre-revenue), so
# prerev compares a pre-revenue firm with a median-revenue firm, not one earning $1
FIRM = ["age_years", "llc", "legal_other", "delaware"] + B.REGION_DUMMIES \
    + ["prerev", "log_rev_c", "log_emp", "log_assets", "neg_income", "cash_share"]
STRATA = ["offer_year"]
CAL_ORIGIN = pd.Timestamp("2016-01-01")      # calendar-time robustness: years since then
HORIZONS = [1, 2, 3, 4, 5]
MIN_AT_RISK = 30             # CIF at a horizon only if this many issuers are still at risk
MIN_EVENTS = 5               # binary covariates need this many events among their 1s
INTERACTIONS = {             # pre-declared, not searched: name -> (a, b)
    "team_x_equity":   ("team_size_c", "equity"),       # B: capability x financing
    "prerev_x_amount": ("prerev", "log_raised_c"),      # B: capability x financing
    "age_x_safe":      ("age_years_c", "sec_safe"),     # C: firm experience x financing
}
DEBT_PORTALS = ["mainvest", "honeycomb"]
TABLES = C.OUTPUT / "tables"
FIT_LOG: list[dict] = []     # N, events and concordance of every Cox fit printed


def load(all_ages: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(C.PROCESSED / "refresh_regcf.parquet")
    keep = df.status.eq("funded") & df.in_window.eq(1) & df.valid.eq(1)
    df = df[keep & (all_ages | df.startup.eq(1))].copy()
    df["event_dark"] = df["event_type"].eq(1).astype(int)
    df["event_followon"] = df["event_type"].eq(2).astype(int)
    df["cause"] = np.select([df.event.eq(1), df.event_followon.eq(1)], [1, 2], 0)
    df["cause_alt"] = np.select([df.event_alt.eq(1), df.event_type_alt.eq(2)], [1, 2], 0)
    rev_median = df.loc[df.prerev.eq(0), "log_rev"].median()
    df["log_rev_c"] = (df["log_rev"] - rev_median) * (1 - df["prerev"])
    df["cal_end"] = (df.end_date - CAL_ORIGIN).dt.days / 365.25
    df["cal_entry"] = (np.maximum(df.entry_date, df.origin) - CAL_ORIGIN).dt.days / 365.25
    df["horizon"] = (B.OBS_END - df.origin).dt.days / 365.25      # follow-up available
    for c in ["team_size", "log_raised", "age_years"]:
        df[f"{c}_c"] = df[c] - df[c].mean()
    for name, (a, b) in INTERACTIONS.items():
        df[name] = df[a] * df[b]
    return df


def main_covars(df: pd.DataFrame) -> list[str]:
    return FINANCING + [c for c in df.columns if c.startswith("plat_")] + HUMAN_CAP + FIRM


def usable(d: pd.DataFrame, covars: list[str], event: str) -> list[str]:
    """Covariates that vary, less dummies with almost no events among their 1s (their
    coefficient diverges; those issuers stay in the reference group)."""
    nz = [c for c in covars if d[c].nunique() > 1]
    return [c for c in nz if not (d[c].isin([0, 1]).all()
                                  and d.loc[d[c].eq(1), event].sum() < MIN_EVENTS)]


def fit(df: pd.DataFrame, covars: list[str], label: str, strata: list[str] = STRATA,
        event: str = "event", entry: bool = True, quiet: bool = False
        ) -> tuple[pd.DataFrame, CoxPHFitter, pd.DataFrame]:
    ent = ["entry"] if entry else []
    d = df[["duration", event] + ent + covars + strata].dropna()
    use = usable(d, covars, event)
    d = d[["duration", event] + ent + use + strata]
    cph = CoxPHFitter().fit(d, "duration", event, entry_col="entry" if entry else None,
                            strata=strata or None)
    if not quiet:
        c_ent = concordance_entry(cph, d, event, strata, entry)
        FIT_LOG.append({"model": label, "n": d.shape[0], "events": int(d[event].sum()),
                        "concordance": cph.concordance_index_, "concordance_entry": c_ent})
        dropped = [c for c in covars if c not in use]
        print(f"\n=== {label}: N={d.shape[0]}, events={int(d[event].sum())}, C within strata="
              f"{cph.concordance_index_:.3f} (pairs at risk together: {c_ent:.3f}) ==="
              + (f"\n  dropped: {', '.join(dropped)}" if dropped else ""))
    s = cph.summary
    out = pd.DataFrame({
        "hazard_ratio": np.exp(s["coef"]),
        "hr_lower_95": np.exp(s["coef lower 95%"]),
        "hr_upper_95": np.exp(s["coef upper 95%"]),
        "coef": s["coef"],
        "se": s["se(coef)"],
        "z": s["z"],
        "p": s["p"],
    })
    out.index.name = "variable"
    return out.round(4), cph, d


def show(res: pd.DataFrame, rows: list[str]) -> None:
    print(res.loc[[r for r in rows if r in res.index],
                  ["hazard_ratio", "hr_lower_95", "hr_upper_95", "z", "p"]].to_string())


def lincom(cph: CoxPHFitter, w: dict[str, float]) -> str:
    """HR (95% CI) of a weighted sum of coefficients."""
    w = pd.Series(w)
    b = float(cph.params_[w.index] @ w)
    V = cph.variance_matrix_.loc[w.index, w.index].to_numpy()
    se = float(np.sqrt(w.to_numpy() @ V @ w.to_numpy()))
    return f"{np.exp(b):.3f} ({np.exp(b - 1.96 * se):.3f}-{np.exp(b + 1.96 * se):.3f})"


def concordance_entry(cph: CoxPHFitter, d: pd.DataFrame, event: str, strata: list[str],
                      entry: bool) -> float:
    """Harrell's C within strata, counting a pair only if the longer-lived issuer had
    entered the risk set when the other failed."""
    lp = d[cph.params_.index].to_numpy() @ cph.params_.to_numpy()
    t, e = d["duration"].to_numpy(), d[event].to_numpy().astype(bool)
    en = d["entry"].to_numpy() if entry else np.zeros(len(d))
    g = d[strata].astype(str).agg("|".join, axis=1).to_numpy() if strata else np.zeros(len(d))
    conc = disc = tie = 0
    for s in np.unique(g):
        m = g == s
        ts, ens, lps = t[m], en[m], lp[m]
        i = np.flatnonzero(e[m])
        comp = (ts[None, :] > ts[i, None]) & (ens[None, :] < ts[i, None])
        diff = lps[i, None] - lps[None, :]
        conc += int((comp & (diff > 0)).sum())
        disc += int((comp & (diff < 0)).sum())
        tie += int((comp & (diff == 0)).sum())
    return (conc + 0.5 * tie) / (conc + disc + tie)


# ------------------------------------------------------------------ curves
def aalen_johansen(t: np.ndarray, cause: np.ndarray, entry: np.ndarray) -> dict:
    """Discrete-time Aalen-Johansen CIFs and 1 - KM with delayed entry (at risk at u:
    entry < u <= t), ties handled exactly."""
    ts, es = np.sort(t), np.sort(entry)
    ut = np.unique(t[cause > 0])
    at_risk = np.searchsorted(es, ut, side="left") - np.searchsorted(ts, ut, side="left")
    d1 = pd.Series(t[cause == 1]).value_counts().reindex(ut, fill_value=0).to_numpy()
    d2 = pd.Series(t[cause == 2]).value_counts().reindex(ut, fill_value=0).to_numpy()
    surv = np.cumprod(1 - (d1 + d2) / at_risk)
    s_prev = np.concatenate([[1.0], surv[:-1]])
    return {"time": ut, "ts": ts, "es": es,
            "cif1": np.cumsum(s_prev * d1 / at_risk),
            "cif2": np.cumsum(s_prev * d2 / at_risk),
            "km1": 1 - np.cumprod(1 - d1 / at_risk)}


def n_at_risk(curve: dict, h: float) -> int:
    return int(np.searchsorted(curve["es"], h, side="left")
               - np.searchsorted(curve["ts"], h, side="left"))


def at(curve: dict, key: str, h: float) -> float:
    if n_at_risk(curve, h) < MIN_AT_RISK:
        return np.nan
    i = np.searchsorted(curve["time"], h, side="right")
    return float(curve[key][i - 1]) if i > 0 else 0.0


def curves(df: pd.DataFrame, all_df: pd.DataFrame) -> None:
    bands = ["2016-19", "2020-21", "2022+"]
    nd = df[~df.platform.isin(DEBT_PORTALS)]      # their share grows over the cohorts
    groups = [("all", "startups", df), ("all", "all ages", all_df)]
    groups += [("security", g, df[df.security.eq(g)]) for g in
               ["common", "preferred", "safe", "convertible", "debt", "other"]]
    groups += [("cohort_band", g, df[df.cohort_band.eq(g)]) for g in bands]
    groups += [("platform", g, df[df.platform.eq(g)]) for g in df.platform.value_counts().index]
    groups += [("funded_via", g, df[df.funded_via.eq(g)]) for g in ["c_u", "c_ar"]]
    groups += [("coissuer", str(g), df[df.coissuer.eq(g)]) for g in [0, 1]]
    groups += [("cohort_band_no_debt_portals", g, nd[nd.cohort_band.eq(g)]) for g in bands]
    groups += [("dark_only", "startups", df.assign(cause=df.cause.mask(df.event_type.eq(3), 0))),
               ("first_due_close_year", "startups",
                df.assign(duration=df.duration_alt, cause=df.cause_alt))]
    print("\n  debt-portal share by cohort band: " + ", ".join(
        f"{k} {v:.3f}" for k, v in df.platform.isin(DEBT_PORTALS).groupby(df.cohort_band)
        .mean().items()))
    rows = []
    for gtype, g, d in groups:
        cv = aalen_johansen(d["duration"].to_numpy(), d["cause"].to_numpy(),
                            d["entry"].to_numpy())
        r = {"group_type": gtype, "group": g, "n": len(d), "fail": int(d.cause.eq(1).sum()),
             "followon": int(d.cause.eq(2).sum()), "censored": int(d.cause.eq(0).sum()),
             "left_truncated": int(d.entry.gt(0).sum())}
        r.update({f"cif_fail_{h}y": at(cv, "cif1", h) for h in HORIZONS})
        r.update({f"cif_followon_{h}y": at(cv, "cif2", h) for h in HORIZONS})
        r.update({f"km_fail_{h}y": at(cv, "km1", h) for h in HORIZONS})
        r.update({f"at_risk_{h}y": n_at_risk(cv, h) for h in HORIZONS})
        rows.append(r)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(TABLES / "refresh_regcf_cif.csv", index=False)
    print("\n=== Failure (dark or early C-TR) cumulative incidence, follow-on competing ===")
    print(out[["group_type", "group", "n", "fail", "followon", "censored", "left_truncated"]
              + [f"cif_fail_{h}y" for h in HORIZONS]].to_string(index=False))
    print("\n=== Follow-on raise CIF and issuers at risk ===")
    print(out[["group_type", "group"] + [f"cif_followon_{h}y" for h in HORIZONS]
              + [f"at_risk_{h}y" for h in HORIZONS]].to_string(index=False))


# ------------------------------------------------------------------ Cox
def ph_check(df: pd.DataFrame, covars: list[str]) -> None:
    """Schoenfeld test on the issuers funded through a C-U: lifelines has no residuals
    with delayed entry."""
    _, cph, d = fit(df[df.funded_via.eq("c_u")], covars, "PH check", entry=False, quiet=True)
    tests = {tt: proportional_hazard_test(cph, d, time_transform=tt).summary
             for tt in ["rank", "identity"]}
    out = pd.DataFrame({f"{s}_{tt}": tests[tt][col] for tt in tests
                        for s, col in [("chi2", "test_statistic"), ("p", "p")]})
    out.index.name = "variable"
    out = out.sort_values("chi2_rank", ascending=False).round(4)
    out.to_csv(TABLES / "refresh_regcf_ph_test.csv")
    print(f"\n=== Schoenfeld PH test, C-U-funded startups (N={len(d)}) ===")
    for tt in tests:
        p = out[f"p_{tt}"]
        print(f"  {tt} time, p < 0.01: " + (", ".join(
            f"{v} ({p[v]:.4f})" for v in p.index[p < 0.01]) or "none"))


def cox_models(df: pd.DataFrame, all_df: pd.DataFrame) -> None:
    main = main_covars(df)
    key = FINANCING + [c for c in main if c.startswith("plat_")] + HUMAN_CAP \
        + ["age_years", "prerev", "log_rev_c", "log_emp", "delaware"]
    print("\n  security x intermediary (startups):")
    print(pd.crosstab(df.security, df.platform).to_string())
    rft = df.groupby("funded_via")["raised_from_target"].agg(["sum", "size"])
    print("  amount taken from the target (raised_from_target), by funding evidence: "
          + ", ".join(f"{k} {int(r['sum'])} of {int(r['size'])}" for k, r in rft.iterrows()))
    ph_check(df, main)

    res_a, cph_a, _ = fit(df, main,
                          "Model A analogue: failure, startups (strata first Form C year)")
    res_a.to_csv(TABLES / "refresh_regcf_cox_A.csv")
    show(res_a, key)
    rev = df.loc[df.prerev.eq(0), "log_rev"]
    print("  pre-revenue vs a revenue firm at the median / p25 / p75: HR " + " / ".join(
        lincom(cph_a, {"prerev": 1.0, "log_rev_c": -(v - rev.median())})
        for v in [rev.median(), *rev.quantile([.25, .75])]))
    print(f"  log amount raised at a fixed target (log_raised + log_raised_ratio): HR "
          f"{lincom(cph_a, {'log_raised': 1.0, 'log_raised_ratio': 1.0})}")
    # dark events fall on Apr 29-30 due dates, so the dating rule can tie time since close
    # to the close month: add the close's day of year (0-1) to Model A
    doy = df.assign(close_doy=df.origin.dt.dayofyear / 365.25)
    alt = doy.assign(duration=doy.duration_alt, event=doy.event_alt)
    for tag, d in [("as coded", doy), ("first report always due for the close year", alt)]:
        r = fit(d, main + ["close_doy"], tag, quiet=True)[0].loc["close_doy"]
        print(f"  close day of year, {tag}: HR {r.hazard_ratio:.3f} (p {r.p:.4f})")

    # robustness: one changed choice each
    cu_df = df[df.funded_via.eq("c_u")]
    cal = df.assign(duration=df.cal_end, entry=df.cal_entry)
    variants = {
        "all ages": (all_df, main, {}),
        "dark only (early C-TR censored)": (df, main, {"event": "event_dark"}),
        "C-U funded only (no left truncation)": (cu_df, main, {}),
        "entry ignored (immortal time kept)": (df, main, {"entry": False}),
        "strata year + intermediary": (df, FINANCING + HUMAN_CAP + FIRM,
                                       {"strata": STRATA + ["platform"]}),
        "first report due for the close year": (
            df.assign(duration=df.duration_alt, event=df.event_alt), main, {}),
        "calendar time": (cal, main, {}),
        "calendar time, C-U funded only": (cal[cal.funded_via.eq("c_u")], main, {}),
        "no crowdfunding-vehicle (co-issuer) offerings": (df[df.coissuer.eq(0)], main, {}),
        f"no index-offering C-U > {B.CLOSE_WINDOW} days after the close": (
            df[df.cu_after_close.eq(0)], main, {}),
    }
    rob = {"A (main)": res_a}
    for label, (d, cov, kw) in variants.items():
        rob[label] = fit(d, cov, f"Robustness: {label}", **kw)[0]
    print("\n=== Model A hazard ratios across robustness variants ===")
    print(pd.DataFrame({k: v["hazard_ratio"] for k, v in rob.items()}).reindex(key)
          .round(3).T.to_string())
    pd.concat(rob, names=["model"]).to_csv(TABLES / "refresh_regcf_cox_A_robust.csv")

    for tag, label, terms in [
            ("B", "Model B analogue (+ team size x equity, pre-revenue x amount raised)",
             ["team_x_equity", "prerev_x_amount"]),
            ("C", "Model C analogue (+ firm age x SAFE)", ["age_x_safe"])]:
        res = fit(df, main + terms, label)[0]
        res.to_csv(TABLES / f"refresh_regcf_cox_{tag}.csv")
        show(res, terms)

    # competing risks: follow-on raise as its own event, and the thesis's choice of
    # dropping the competing exit instead of censoring it
    fo = {"event": "event_followon"}
    res_f = fit(df, main, "Cause-specific Cox: follow-on raise (failure censored)", **fo)[0]
    res_fu = fit(cu_df, main, "Cause-specific Cox: follow-on raise, C-U funded only", **fo)[0]
    res_fc = fit(cal, main, "Cause-specific Cox: follow-on raise, calendar time", **fo)[0]
    res_d = fit(df[df.event_followon.eq(0)], main,
                "Failure with follow-on raisers dropped (the thesis's M&A treatment)")[0]
    fits = {"failure": res_a, "failure_followon_dropped": res_d, "followon": res_f,
            "failure_cu_only": rob["C-U funded only (no left truncation)"],
            "failure_calendar": rob["calendar time"], "followon_cu_only": res_fu,
            "followon_calendar": res_fc}
    cr = pd.DataFrame({f"{s}_{k}": r[col] for k, r in fits.items()
                       for s, col in [("HR", "hazard_ratio"), ("z", "z")]}).reindex(key)
    sig = cr["z_failure"].abs().gt(1.96) & cr["z_followon"].abs().gt(1.96)
    cr["opposite_both_sig"] = sig & (np.sign(cr["z_failure"]) != np.sign(cr["z_followon"]))
    keeps = [(cr[f"z_{k}"].abs().gt(1.96) & (np.sign(cr[f"z_{k}"]) == np.sign(cr[f"z_{ref}"])))
             for k, ref in [("failure_cu_only", "failure"), ("failure_calendar", "failure"),
                            ("followon_cu_only", "followon"), ("followon_calendar", "followon")]]
    cr["opposite_holds_cu_only_and_calendar"] = cr["opposite_both_sig"] & np.logical_and.reduce(
        keeps)
    cr.round(4).to_csv(TABLES / "refresh_regcf_cox_competing.csv")
    print("\n=== Failure vs follow-on hazards, and failure with follow-on raisers dropped ===")
    print(cr.filter(like="HR_").round(3).to_string())
    print("  follow-on form by prior Form D: " + "; ".join(
        f"prior_regd={k}: D share {g.followon_form.eq('D').mean():.2f} of {len(g)}"
        for k, g in df[df.event_followon.eq(1)].groupby("prior_regd")))
    pd.DataFrame(FIT_LOG).round(4).to_csv(TABLES / "refresh_regcf_cox_fit.csv", index=False)


# ------------------------------------------------------------------ LIML
def cox_instrument(df: pd.DataFrame, covars: list[str]) -> pd.DataFrame:
    """Cox-predicted survival per issuer, as liml_models.cox_instrument(): an unstratified
    Cox, S at the last time in the data. Also S at the issuer's own horizon: every KFS firm
    was followed to t = 8, but here follow-up varies by cohort."""
    d = df[["duration", "event", "entry"] + covars].dropna()
    use = usable(d, covars, "event")
    cph = CoxPHFitter().fit(d[["duration", "event", "entry"] + use], "duration", "event",
                            entry_col="entry")
    surv = cph.predict_survival_function(d[use])      # rows = times, cols = issuers
    idx = np.clip(np.searchsorted(surv.index.to_numpy(), df.loc[d.index, "horizon"].to_numpy(),
                                  side="right") - 1, 0, len(surv) - 1)
    return pd.DataFrame({"cox_survprob": surv.iloc[-1].to_numpy(),
                         "cox_survprob_own": surv.to_numpy()[idx, np.arange(surv.shape[1])]},
                        index=d.index)


def run_liml(df: pd.DataFrame, outcome: str, lag: str, exog: list[str], label: str,
             instrument: str) -> tuple[pd.DataFrame, dict]:
    d = df.assign(survived=(df["event"] == 0).astype(float))
    d = d[[outcome, lag, "survived", instrument] + exog].apply(
        pd.to_numeric, errors="coerce").dropna()
    dep, endog, instr = d[outcome], d[["survived"]], d[[instrument]]
    ex = d[[lag] + [c for c in exog if d[c].nunique() > 1]].assign(const=1.0)
    mod = IVLIML(dep, ex, endog, instr).fit(cov_type="robust")
    fs = mod.first_stage.diagnostics.loc["survived"]
    fs_ols = mod.first_stage.individual["survived"]
    fs_b, fs_t = fs_ols.params[instrument], fs_ols.tstats[instrument]
    ols = sm.OLS(dep, pd.concat([endog, ex], axis=1)).fit(cov_type="HC1")
    print(f"  {label}: N={d.shape[0]}, survived {mod.params['survived']:.3f} "
          f"(z {mod.tstats['survived']:.2f}); first stage {fs_b:.3f} (t {fs_t:.2f}), partial R2 "
          f"{fs['partial.rsquared']:.4f}, F {fs['f.stat']:.1f}; OLS survived "
          f"{ols.params['survived']:.3f} (z {ols.tvalues['survived']:.2f})")
    out = pd.DataFrame({"coef": mod.params, "se": mod.std_errors,
                        "z": mod.tstats, "p": mod.pvalues})
    out.index.name = "variable"
    diag = {"model": label, "instrument": instrument, "n": d.shape[0],
            "r2": mod.rsquared, "survived_share": d["survived"].mean(),
            "survived_coef": mod.params["survived"], "survived_z": mod.tstats["survived"],
            "first_stage_coef": fs_b, "first_stage_t": fs_t,
            "first_stage_partial_r2": fs["partial.rsquared"],
            "first_stage_F": fs["f.stat"], "ols_survived_coef": ols.params["survived"],
            "ols_survived_z": ols.tvalues["survived"]}
    return out.round(4), diag


def liml(df: pd.DataFrame) -> None:
    years = pd.get_dummies(df["offer_year"], prefix="y", drop_first=True, dtype=float)
    df = df.join(years)
    main = main_covars(df)
    df = df.join(cox_instrument(df, main + list(years.columns))).dropna(subset=["cox_survprob"])
    base = [c for c in main if c not in ("log_rev_c", "log_emp")] + list(years.columns)
    reps = df[df.has_report.eq(1)]
    print(f"\n=== LIML-IV: issuers with a later C-AR inside their window {len(reps):,} of "
          f"{len(df):,} (the rest keep their revenue at the offering) ===")
    res, diags = {}, []
    for tag, d, exog, ins in [
            ("main", df, base, "cox_survprob"),
            ("interactions", df, base + list(INTERACTIONS), "cox_survprob"),
            ("main, own-horizon instrument", df, base, "cox_survprob_own"),
            ("own-horizon instrument, follow-up length controlled", df, base + ["horizon"],
             "cox_survprob_own"),
            ("main, issuers with a C-AR", reps, base, "cox_survprob")]:
        for name, y in [("Revenue", "rev"), ("Employment", "emp")]:
            label = f"{name} ({tag})"
            res[label], g = run_liml(d, f"{y}_last", f"{y}_first", exog, label, ins)
            diags.append(g)
    # how much of the OLS survived coefficient is having filed at all
    xo = sm.add_constant(df[["rev_first"] + base].astype(float)).assign(
        survived=df.event.eq(0).astype(float), has_report=df.has_report.astype(float))
    xo = xo.loc[:, xo.std().gt(0) | (xo.columns == "const")]
    o = sm.OLS(df.rev_last, xo).fit(cov_type="HC1")
    print(f"  OLS revenue with has_report as a control: survived {o.params['survived']:.3f} "
          f"(z {o.tvalues['survived']:.2f}), has_report {o.params['has_report']:.3f} "
          f"(z {o.tvalues['has_report']:.2f})")
    pd.concat(res, names=["model"]).to_csv(TABLES / "refresh_regcf_liml.csv")
    pd.DataFrame(diags).round(4).to_csv(TABLES / "refresh_regcf_liml_first_stage.csv",
                                        index=False)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    df, all_df = load(), load(all_ages=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    print(f"Startups (age <= 5): {len(df):,} issuers, {int(df.event.sum()):,} failures "
          f"({int(df.event_dark.sum()):,} dark, {int(df.event_type.eq(3).sum())} early C-TR), "
          f"{int(df.event_followon.sum()):,} follow-on raises, "
          f"{int(df.reporting_exit.sum()):,} reporting exits (censored); "
          f"{int(df.entry.gt(0).sum()):,} left-truncated. All ages: {len(all_df):,}")
    if mode in ("all", "curves"):
        curves(df, all_df)
    if mode in ("all", "cox"):
        cox_models(df, all_df)
    if mode in ("all", "liml"):
        liml(df)


if __name__ == "__main__":
    main()
