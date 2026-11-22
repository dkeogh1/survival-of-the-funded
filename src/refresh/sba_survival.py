"""Survival of the debt-funded startup: Cox models and cumulative incidence on SBA 7(a) loans.

Mirrors survival_cox.py and competing_risks.py on refresh_sba.parquet (sba_build.py). The
event is SBA's charge-off of the loan; payment in full censors in the cause-specific Cox
models and competes in the cumulative incidence.
  curves   Aalen-Johansen CIF of charge-off and 1 - KM by BusinessAge group (all FYs, and
           FY2018+ under one coding scheme), cohort band, startup processing method and
           FY2004-05 (a period match for the KFS 2004 cohort), plus a bound with overdue
           EXEMPT loans counted as charged off
  startup  Model A analogue on startup loans after a processing-method-only fit, a
           Schoenfeld PH test on a 20k subsample, and a cause-specific Cox for early payoff
  pooled   all loans with BusinessAge dummies (existing = reference), Model B/C analogues
           with four pre-declared interactions, and the overdue-EXEMPT bound
Every Cox model is stratified on approval FY, and lifelines' concordance then counts pairs
within FY only, in-sample. The loan term is not used: SBA rewrites it after default
(sba_build.py). LIML-IV does not transfer: there is no later revenue or employment outcome.

Run: uv run python src/refresh/sba_survival.py [all|curves|startup|pooled]
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
import sba_build as B

FIN_TERMS = ["log_amount", "small_loan", "at_150k", "guar_90", "rate", "variable_rate",
             "collateral", "express", "express_other", "plp"]
FIRM = ["franchise", "btype_individual", "btype_partnership", "log_jobs"] + B.INDUSTRY \
    + B.REGION_DUMMIES
LENDER = ["log_lender_vol"]
MAIN = FIN_TERMS + FIRM + LENDER
KEY = FIN_TERMS + ["franchise", "btype_individual", "log_jobs", "log_lender_vol"]
AGES = ["startup", "new", "existing", "change_of_ownership", "unknown"]
HORIZONS = [1, 3, 5, 7, 8, 10]
MIN_AT_RISK = 100        # CIF at a horizon only while this many loans are at risk
MIN_EVENTS = 5           # a dummy with fewer events among its 1s is dropped (it diverges)
INTERACTIONS = {         # pre-declared, not searched: name -> (a, b)
    "fran_x_amount":    ("franchise", "log_amount_c"),    # B: capability x financing
    "fran_x_startup":   ("franchise", "bz_startup"),      # B: capability x experience
    "startup_x_amount": ("bz_startup", "log_amount_c"),   # C: financing x experience
    "startup_x_collat": ("bz_startup", "collateral"),     # C: financing x experience
}
TABLES = C.OUTPUT / "tables"


def fit(df: pd.DataFrame, covars: list[str], label: str,
        event: str = "event") -> tuple[pd.DataFrame, CoxPHFitter, pd.DataFrame]:
    d = df[["duration", event] + covars + ["approval_fy"]].dropna()
    nz = [c for c in covars if d[c].nunique() > 1]
    sparse = [c for c in nz if d[c].isin([0, 1]).all()
              and d.loc[d[c].eq(1), event].sum() < MIN_EVENTS]
    d = d[["duration", event] + [c for c in nz if c not in sparse] + ["approval_fy"]]
    cph = CoxPHFitter().fit(d, "duration", event, strata=["approval_fy"])
    print(f"\n=== {label}: N={len(d)}, events={int(d[event].sum())}, "
          f"C within FY={cph.concordance_index_:.3f} ===")
    if sparse:
        print(f"  dropped (< {MIN_EVENTS} events among 1s): {', '.join(sparse)}")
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


def lincom(cph: CoxPHFitter, terms: list[str]) -> str:
    """HR (95% CI) of a sum of coefficients, e.g. a main effect + its interaction."""
    b = float(cph.params_[terms].sum())
    se = float(np.sqrt(cph.variance_matrix_.loc[terms, terms].to_numpy().sum()))
    return f"{np.exp(b):.3f} ({np.exp(b - 1.96 * se):.3f}-{np.exp(b + 1.96 * se):.3f})"


def aalen_johansen(t: np.ndarray, etype: np.ndarray) -> dict[str, np.ndarray]:
    """Exact discrete-time Aalen-Johansen CIFs (ties handled, no jitter) and 1 - KM."""
    order = np.argsort(t, kind="mergesort")
    t, e = t[order], etype[order]
    ut, idx = np.unique(t, return_index=True)
    at_risk = len(t) - idx
    d_any = np.add.reduceat((e > 0).astype(float), idx)
    d1 = np.add.reduceat((e == 1).astype(float), idx)
    d2 = np.add.reduceat((e == 2).astype(float), idx)
    surv = np.cumprod(1 - d_any / at_risk)
    s_prev = np.concatenate([[1.0], surv[:-1]])
    return {"time": ut, "at_risk": at_risk,
            "cif_chgoff": np.cumsum(s_prev * d1 / at_risk),
            "cif_pif": np.cumsum(s_prev * d2 / at_risk),
            "km_chgoff": 1 - np.cumprod(1 - d1 / at_risk)}


def at(curve: dict, key: str, h: float) -> float:
    i = np.searchsorted(curve["time"], h, side="right")
    if i >= len(curve["time"]) or curve["at_risk"][i] < MIN_AT_RISK:
        return np.nan
    return float(curve[key][i - 1]) if i > 0 else 0.0


def curves(df: pd.DataFrame) -> None:
    main, old = df[df.window.eq("main")], df[df.window.eq("fy2004_05")]
    post = main[main.approval_fy.ge(2018)]
    st = main[main.bizage.eq("startup")]
    prog = np.select([st.express.eq(1), st.express_other.eq(1), st.plp.eq(1)],
                     ["express", "express_other", "plp"], "other")
    bound = main.assign(event_type=main.event_type.mask(main.exempt_overdue.eq(1), 1))
    groups = ([("bizage", g, main[main.bizage.eq(g)]) for g in AGES]
              + [("bizage_fy2018+", g, post[post.bizage.eq(g)]) for g in AGES]
              + [(f"cohort_{g}", lab, main[main.cohort_band.eq(lab) & main.bizage.eq(g)])
                 for lab in ["2010-14", "2015-19", "2020-21", "2022+"]
                 for g in ["startup", "existing"]]
              + [("program_startup", g, st[prog == g])
                 for g in ["express", "express_other", "plp", "other"]]
              + [("fy2004_05", g, old[old.bizage.eq(g)])
                 for g in ["startup", "new", "existing", "unknown"]]
              + [("fy2004_05", "all", old)]
              + [("bound_overdue_exempt", g, bound[bound.bizage.eq(g)])
                 for g in ["startup", "existing"]])
    rows = []
    for gtype, g, d in groups:
        e = d["event_type"]
        cv = aalen_johansen(d["duration"].to_numpy(), e.to_numpy())
        r = {"group_type": gtype, "group": g,
             "fy_range": f"{d.approval_fy.min()}-{d.approval_fy.max()}", "n": len(d),
             "chgoff": int(e.eq(1).sum()), "pif": int(e.eq(2).sum()),
             "active": int(e.eq(0).sum())}
        for key in ["cif_chgoff", "cif_pif", "km_chgoff"]:
            r.update({f"{key}_{h}y": at(cv, key, h) for h in HORIZONS})
        rows.append(r)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(TABLES / "refresh_sba_cif.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== Charge-off cumulative incidence (Aalen-Johansen, payoff competing) ===")
    print(out[["group_type", "group", "fy_range", "n", "chgoff", "pif"]
              + [f"cif_chgoff_{h}y" for h in HORIZONS]].to_string(index=False))


def startup_models(df: pd.DataFrame) -> None:
    st = df[df.window.eq("main") & df.bizage.eq("startup")]
    _, cph, d = fit(st.dropna(subset=MAIN).sample(20000, random_state=0), MAIN,
                    "PH check, 20k startup subsample")
    t = proportional_hazard_test(cph, d, time_transform="rank").summary
    ph = pd.DataFrame({"chi2": t["test_statistic"], "p": t["p"]})
    ph.index.name = "variable"
    ph = ph.sort_values("chi2", ascending=False).round(4)
    ph.to_csv(TABLES / "refresh_sba_ph_test.csv")
    rej = ph[ph["p"] < 0.01]
    print(f"  Schoenfeld PH test (rank time) p < 0.01 for {len(rej)} of {len(ph)}: "
          + ", ".join(f"{k} (chi2 {v:.1f})" for k, v in rej["chi2"].items()))

    prog = ["express", "express_other", "plp"]
    show(fit(st, prog, "Processing method only: startup loans, charge-off")[0], prog)
    res_a = fit(st, MAIN, "Model A analogue: startup loans, charge-off")[0]
    res_a.to_csv(TABLES / "refresh_sba_cox_startup.csv")
    show(res_a, KEY)

    print(f"\n  early payoffs among startup PIF: {int(st.payoff_early.sum()):,} of "
          f"{int(st.event_type.eq(2).sum()):,}")
    res_p = fit(st, MAIN, "Cause-specific Cox: early payoff, startup loans",
                event="payoff_early")[0]
    res_p.to_csv(TABLES / "refresh_sba_cox_cs_payoff.csv")
    cmp = pd.DataFrame({"HR_chargeoff": res_a["hazard_ratio"], "z_chargeoff": res_a["z"],
                        "HR_early_payoff": res_p["hazard_ratio"], "z_early_payoff": res_p["z"]}
                       ).reindex(KEY)
    z1, z2 = cmp["z_chargeoff"], cmp["z_early_payoff"]
    cmp["opposite_both_sig"] = (z1.abs().gt(1.96) & z2.abs().gt(1.96)
                                & (np.sign(z1) != np.sign(z2)))
    print("\n=== Startup hazards: charge-off vs early payoff ===")
    print(cmp.round(3).to_string())


def pooled_models(df: pd.DataFrame) -> None:
    d = df[df.window.eq("main")].copy()
    res_u = fit(d, B.BIZAGE_DUMMIES, "Pooled, BusinessAge only")[0]
    res_u.to_csv(TABLES / "refresh_sba_cox_pooled_unadj.csv")
    show(res_u, B.BIZAGE_DUMMIES)
    res_p = fit(d, B.BIZAGE_DUMMIES + MAIN, "Pooled, BusinessAge + loan, firm, lender")[0]
    res_p.to_csv(TABLES / "refresh_sba_cox_pooled.csv")
    show(res_p, B.BIZAGE_DUMMIES + KEY)
    b0, b1 = res_u.loc["bz_startup", "coef"], res_p.loc["bz_startup", "coef"]
    print(f"  startup log HR {b0:.3f} -> {b1:.3f}: covariates explain {1 - b1 / b0:.1%}")

    # Model B/C analogues; the main effects are for all non-startup loans
    d["log_amount_c"] = d["log_amount"] - d["log_amount"].mean()
    for name, (a, b) in INTERACTIONS.items():
        d[name] = d[a] * d[b]
    for tag, terms, combos in [
            ("B_capability", ["fran_x_amount", "fran_x_startup"],
             [("franchise", "fran_x_startup")]),
            ("C_fin_x_age", ["startup_x_amount", "startup_x_collat"],
             [("collateral", "startup_x_collat"), ("log_amount", "startup_x_amount")])]:
        res, cph, _ = fit(d, B.BIZAGE_DUMMIES + MAIN + terms,
                          f"Model {tag[0]} analogue: + {', '.join(terms)}")
        res.to_csv(TABLES / f"refresh_sba_cox_{tag}.csv")
        show(res, ["bz_startup", "franchise", "log_amount", "collateral"] + terms)
        for m, x in combos:
            print(f"  {m}, startups ({m} + {x}): HR {lincom(cph, [m, x])}")

    # bound: EXEMPT loans > 1 y past their current maturity charged off at the as-of date
    res_b = fit(d, B.BIZAGE_DUMMIES + MAIN, "Bound: pooled, overdue EXEMPT = charge-off",
                event="event_bound")[0]
    show(res_b, ["bz_startup", "bz_new", "bz_change_of_ownership"])
    res_sb = fit(d[d.bizage.eq("startup")], MAIN, "Bound: Model A analogue, overdue EXEMPT "
                 "= charge-off", event="event_bound")[0]
    show(res_sb, KEY)
    pd.concat({"pooled": res_b, "startup": res_sb}, names=["model"]) \
        .to_csv(TABLES / "refresh_sba_cox_exempt_bound.csv")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    df = pd.read_parquet(C.PROCESSED / "refresh_sba.parquet")
    df["event_bound"] = (df["event"].eq(1) | df["exempt_overdue"].eq(1)).astype(int)
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, step in [("curves", curves), ("startup", startup_models),
                       ("pooled", pooled_models)]:
        if mode in ("all", name):
            step(df)


if __name__ == "__main__":
    main()
