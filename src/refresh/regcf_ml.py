"""ML survival on Reg CF startups + exact SHAP interactions (refresh extension).

Mirrors ml_survival.py and gpu_survival.py on refresh_regcf.parquet (regcf_build.py):
  (a) out-of-sample concordance of linear Cox, Random Survival Forest, gradient-boosted
      Cox and XGBoost-AFT (CPU) for failure on a fixed 75/25 split of the startups funded
      through a C-U (none of these learners handles left truncation). C is reported
      overall, within first-Form-C year (Model A's strata) and within cohort band. Models
      on the year alone are the baselines, since later cohorts have shorter follow-up; one
      on `has_report` (a post-close feature, never used) shows what a leak would add.
  (b) exact SHAP pairwise interactions from XGBoost's pred_interactions on the test set:
      where the three interactions pre-declared in regcf_survival.py rank, as feature pairs
      and as block pairs (several features encode the same thing), as coded and refitted
      with the first report always due for the close year (the *_alt coding).
Durations are rounded up to whole months, which keeps the RSF's time grid small.

Run: uv run python src/refresh/regcf_ml.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sksurv.util import Surv
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
import regcf_survival as S

LEAK = ["has_report"]
ALT = ["duration_alt", "event_alt"]
DECLARED_PAIRS = {"team_x_equity": ("team_size", "equity"),
                  "prerev_x_amount": ("prerev", "log_raised"),
                  "age_x_safe": ("age_years", "sec_safe")}
BLOCKS = {"log_raised": "amount", "log_raised_ratio": "amount", "raised_from_target": "amount",
          "prerev": "revenue", "log_rev": "revenue", "team_size": "team",
          "founder_signer": "team"}
PARAMS = dict(objective="survival:aft", eval_metric="aft-nloglik",
              aft_loss_distribution="normal", aft_loss_distribution_scale=1.0,
              tree_method="hist", device="cpu", nthread=4, learning_rate=0.05,
              max_depth=3, subsample=0.8, min_child_weight=10, seed=0)
TABLES = C.OUTPUT / "tables"


def features(df: pd.DataFrame) -> list[str]:
    # `equity` duplicates the security dummies, so team x equity can be ranked as a pair;
    # trees get raw log revenue rather than the Cox models' centred log_rev_c
    return [c if c != "log_rev_c" else "log_rev" for c in S.main_covars(df)] \
        + ["equity", "offer_year"]


def block(f: str) -> str:
    if f.startswith("sec_") or f == "equity":
        return "security"
    return "platform" if f.startswith("plat_") else BLOCKS.get(f, f)


def surv_y(duration: pd.Series, event: pd.Series):
    return Surv.from_arrays(event=event.astype(bool),
                            time=np.ceil(duration.to_numpy() * 12) / 12)


def cindex(risk, y) -> float:
    return concordance_index_censored(y["event"], y["time"], risk)[0]


def cindex_within(risk, y, groups: np.ndarray) -> float:
    """Harrell's C over pairs in the same group only, like lifelines' stratified C."""
    risk = np.asarray(risk)
    conc = disc = tied = 0.0
    for g in np.unique(groups):
        m = groups == g
        if y["event"][m].any():          # a cohort with no failures in the test set
            _, c, d, t, _ = concordance_index_censored(y["event"][m], y["time"][m], risk[m])
            conc, disc, tied = conc + c, disc + d, tied + t
    return (conc + 0.5 * tied) / (conc + disc + tied)


def make_dmatrix(X: pd.DataFrame, y) -> xgb.DMatrix:
    d = xgb.DMatrix(X.values.astype("float32"), feature_names=list(X.columns))
    d.set_float_info("label_lower_bound", y["time"].astype(float))
    d.set_float_info("label_upper_bound", np.where(y["event"], y["time"], np.inf).astype(float))
    return d


def fit_aft(Xtr, ytr, Xte, yte):
    # early stopping on a validation split of the training sample, not the test set
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=0)
    booster = xgb.train(PARAMS, make_dmatrix(Xf, yf), num_boost_round=1500,
                        evals=[(make_dmatrix(Xv, yv), "valid")],
                        early_stopping_rounds=50, verbose_eval=False)
    dte = make_dmatrix(Xte, yte)
    rng = (0, booster.best_iteration + 1)
    return booster, dte, rng, -booster.predict(dte, iteration_range=rng)  # risk = -time


def shap_pairs(booster, dte, rng, feats: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Mean |SHAP interaction| per feature pair (H), and summed over block pairs (G)."""
    inter = booster.predict(dte, pred_interactions=True, iteration_range=rng)
    F = len(feats)
    strength = np.abs(inter[:, :F, :F]).mean(axis=0)
    np.fill_diagonal(strength, 0.0)
    pairs = [(feats[i], feats[j], strength[i, j]) for i in range(F) for j in range(i + 1, F)]
    H = pd.DataFrame(pairs, columns=["feat_a", "feat_b", "shap_interaction"]) \
        .sort_values("shap_interaction", ascending=False).reset_index(drop=True)
    G = H.assign(a=H.feat_a.map(block), b=H.feat_b.map(block))
    G = G[G.a != G.b]
    G["pair"] = [" x ".join(sorted(p)) for p in zip(G.a, G.b)]
    return H, G.groupby("pair")["shap_interaction"].sum().sort_values(ascending=False)


def declared_ranks(H: pd.DataFrame, G: pd.Series) -> str:
    """Rank of each pre-declared pair among feature pairs and block pairs (0: no signal)."""
    out = []
    for name, (a, b) in DECLARED_PAIRS.items():
        h = H.shap_interaction[(H.feat_a + " x " + H.feat_b).isin([f"{a} x {b}", f"{b} x {a}"])]
        p = " x ".join(sorted((block(a), block(b))))
        fr = f"{h.index[0] + 1}/{len(H)}" if h.iloc[0] > 0 else "0"
        br = f"{G.index.get_loc(p) + 1}/{len(G)}" if G[p] > 0 else "0"
        out.append(f"{name} {fr} (block {br})")
    return "; ".join(out)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = S.load()
    df = df[df.funded_via.eq("c_u")]
    feats = features(df)
    d = df[["duration", "event", "cohort_band"] + feats + LEAK + ALT].dropna()
    tr, te, ytr, yte = train_test_split(d, surv_y(d["duration"], d["event"]), test_size=0.25,
                                        random_state=0)
    Xtr, Xte = tr[feats].astype(float), te[feats].astype(float)
    print(f"=== Startups funded through a C-U: train {len(Xtr)} ({int(ytr['event'].sum())} "
          f"failures), test {len(Xte)} ({int(yte['event'].sum())}), {len(feats)} features ===")

    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    yr = ["offer_year"]
    cox0 = CoxPHSurvivalAnalysis(alpha=1.0).fit((Xtr[yr] - mu[yr]) / sd[yr], ytr)
    cox = CoxPHSurvivalAnalysis(alpha=1.0).fit((Xtr - mu) / sd, ytr)
    rsf = RandomSurvivalForest(n_estimators=200, min_samples_leaf=30, max_features="sqrt",
                               n_jobs=4, random_state=0).fit(Xtr, ytr)
    gbm = GradientBoostingSurvivalAnalysis(n_estimators=200, learning_rate=0.05, max_depth=3,
                                           subsample=0.8, random_state=0).fit(Xtr, ytr)
    booster, dte, rng, risk_aft = fit_aft(Xtr, ytr, Xte, yte)
    leak = LEAK + yr
    risks = [("Cox, first-Form-C year only", cox0.predict((Xte[yr] - mu[yr]) / sd[yr])),
             ("XGBoost-AFT, first-Form-C year only", fit_aft(Xtr[yr], ytr, Xte[yr], yte)[3]),
             ("Cox (linear, ridge)", cox.predict((Xte - mu) / sd)),
             ("Random Survival Forest", rsf.predict(Xte)),
             ("Gradient-Boosted Cox", gbm.predict(Xte)),
             (f"XGBoost-AFT (best_iter={booster.best_iteration})", risk_aft),
             ("Diagnostic: XGBoost-AFT, has_report + year (leak)",
              fit_aft(tr[leak].astype(float), ytr, te[leak].astype(float), yte)[3])]
    yr_te, band_te = te["offer_year"].to_numpy(), te["cohort_band"].to_numpy()
    rows = [(name, cindex(r, yte), cindex_within(r, yte, yr_te), cindex_within(r, yte, band_te))
            for name, r in risks]
    out = pd.DataFrame(rows, columns=["model", "concordance", "concordance_within_year",
                                      "concordance_within_band"])
    print(out.round(3).to_string(index=False))
    out.assign(n_train=len(Xtr), n_test=len(Xte), test_events=int(yte["event"].sum())) \
        .round(4).to_csv(TABLES / "refresh_regcf_ml_concordance.csv", index=False)

    contrib = booster.predict(dte, pred_contribs=True, iteration_range=rng)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=feats).sort_values(ascending=False)
    print("\n=== Top 10 features by mean |SHAP| (XGBoost-AFT, test set) ===")
    print(imp.head(10).round(4).to_string())

    H, G = shap_pairs(booster, dte, rng, feats)
    H.round(6).to_csv(TABLES / "refresh_regcf_shap_interactions.csv", index=False)
    G.round(6).rename("shap_interaction").to_csv(
        TABLES / "refresh_regcf_shap_blocks.csv", index_label="block_pair")
    nz = H[H.shap_interaction > 0]
    used = pd.concat([nz.feat_a, nz.feat_b]).value_counts()
    print(f"\n=== Pre-declared interactions: SHAP rank among {len(H)} feature pairs "
          f"({len(nz)} nonzero) and {len(G)} block pairs ===")
    print("  nonzero pairs per feature: " + ", ".join(
        f"{f} {int(used.get(f, 0))}" for f in dict.fromkeys(sum(DECLARED_PAIRS.values(), ()))))
    print(f"  as coded: {declared_ranks(H, G)}")
    # stability: same split and settings, events dated with the close-year rule
    ytr2, yte2 = surv_y(tr.duration_alt, tr.event_alt), surv_y(te.duration_alt, te.event_alt)
    b2, dte2, rng2, risk2 = fit_aft(Xtr, ytr2, Xte, yte2)
    print(f"  first report always due for the close year (C {cindex(risk2, yte2):.3f}, within "
          f"year {cindex_within(risk2, yte2, yr_te):.3f}): "
          + declared_ranks(*shap_pairs(b2, dte2, rng2, feats)))


if __name__ == "__main__":
    main()
