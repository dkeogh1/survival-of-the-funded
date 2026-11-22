"""ML survival on SBA 7(a) startup loans + exact SHAP interactions (refresh extension).

Mirrors ml_survival.py and gpu_survival.py on refresh_sba.parquet (sba_build.py):
  (a) out-of-sample concordance for charge-off (payoff censored) of linear Cox, Random
      Survival Forest, boosted Cox (XGBoost's survival:cox; sksurv's gradient boosting
      takes 30+ min at this size) and XGBoost-AFT on a fixed-seed 30k train / 10k test
      subsample of startup loans, against a Cox and an AFT on approval FY alone. C is
      reported overall and within approval FY (Model A's strata). The loan term is not a
      feature (SBA rewrites it after default); an AFT on the current term alone shows
      what that leak would add, a diagnostic, not a model.
  (b) exact SHAP pairwise interactions (pred_interactions) on the test set: where do the
      four interactions pre-declared in sba_survival.py rank? The startup sample can't
      rank the startup x terms, so a second AFT runs on a pooled subsample of all loans
      with the BusinessAge dummies.
Durations are rounded up to whole months, which keeps the RSF's time grid small.

Run: uv run python src/refresh/sba_ml.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sksurv.util import Surv
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.exceptions import NoComparablePairException
from sksurv.metrics import concordance_index_censored
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
import sba_build as B
import sba_survival as S

FEATURES = S.FIN_TERMS + S.FIRM + S.LENDER + ["approval_fy"]
POOLED = B.BIZAGE_DUMMIES + FEATURES
LEAK = ["term_current_years"]                         # diagnostic only, never a feature
N_TRAIN, N_TEST = 30000, 10000
PAIRS = {name: (a.removesuffix("_c"), b.removesuffix("_c"))
         for name, (a, b) in S.INTERACTIONS.items()}
PARAMS = dict(objective="survival:aft", eval_metric="aft-nloglik",
              aft_loss_distribution="normal", aft_loss_distribution_scale=1.0,
              tree_method="hist", device="cpu", nthread=4, learning_rate=0.05,
              max_depth=3, subsample=0.8, min_child_weight=10, seed=0)
TABLES = C.OUTPUT / "tables"


def split(df: pd.DataFrame, features: list[str]):
    """Fixed-seed train/test split; X also carries LEAK (NaN where the term is missing)."""
    d = df.dropna(subset=["duration", "event"] + features).sample(N_TRAIN + N_TEST,
                                                                    random_state=0)
    months = np.ceil(d["duration"].to_numpy() * 12) / 12
    y = Surv.from_arrays(event=d["event"].astype(bool), time=months)
    return train_test_split(d[features + LEAK].astype(float), y, test_size=N_TEST,
                            random_state=0)


def cindex_within(risk, y, fy: pd.Series) -> float:
    """Harrell's C over pairs in the same approval FY, like lifelines' stratified C."""
    risk, fy = np.asarray(risk), fy.astype(int).to_numpy()
    conc = disc = tied = 0.0
    for g in np.unique(fy):
        m = fy == g
        try:            # a FY with no events or no comparable pairs adds nothing
            _, c, d, t, _ = concordance_index_censored(y["event"][m], y["time"][m], risk[m])
        except (ValueError, NoComparablePairException):
            continue
        conc, disc, tied = conc + c, disc + d, tied + t
    return (conc + 0.5 * tied) / (conc + disc + tied)


def dmatrix(X: pd.DataFrame, y, cox: bool) -> xgb.DMatrix:
    d = xgb.DMatrix(X.values.astype("float32"), feature_names=list(X.columns))
    if cox:                                           # label: time, negated when censored
        d.set_label(np.where(y["event"], y["time"], -y["time"]))
    else:                                             # interval: [time, inf) when censored
        d.set_float_info("label_lower_bound", y["time"].astype(float))
        d.set_float_info("label_upper_bound",
                         np.where(y["event"], y["time"], np.inf).astype(float))
    return d


def boost(Xtr, ytr, Xte, yte, cox: bool = False):
    """XGBoost AFT or survival:cox, early-stopped on 20% of the training sample."""
    params = PARAMS
    if cox:
        params = {k: v for k, v in PARAMS.items() if not k.startswith("aft_")}
        params.update(objective="survival:cox", eval_metric="cox-nloglik")
    Xf, Xv, yf, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=0)
    booster = xgb.train(params, dmatrix(Xf, yf, cox), num_boost_round=1500,
                        evals=[(dmatrix(Xv, yv, cox), "valid")],
                        early_stopping_rounds=50, verbose_eval=False)
    dte = dmatrix(Xte, yte, cox)
    rng = (0, booster.best_iteration + 1)
    pred = booster.predict(dte, iteration_range=rng)
    return booster, dte, rng, (pred if cox else -pred)   # hazard ratio, or -time for AFT


def shap_pairs(booster, dte, rng, features: list[str], sample: str) -> None:
    inter = booster.predict(dte, pred_interactions=True, iteration_range=rng)
    F = len(features)
    strength = np.abs(inter[:, :F, :F]).mean(axis=0)
    H = pd.DataFrame([(features[i], features[j], strength[i, j])
                      for i in range(F) for j in range(i + 1, F)],
                     columns=["feat_a", "feat_b", "shap_interaction"]) \
        .sort_values("shap_interaction", ascending=False).reset_index(drop=True)
    H.round(6).to_csv(TABLES / f"refresh_sba_shap_interactions_{sample}.csv", index=False)
    print(f"\n=== Strongest interactions by exact SHAP, {sample} loans (top 10) ===")
    print(H.head(10).round(5).to_string(index=False))
    print(f"\n=== Where the pre-declared interactions rank ({sample} loans) ===")
    for name, (a, b) in PAIRS.items():
        m = H[((H.feat_a == a) & (H.feat_b == b)) | ((H.feat_a == b) & (H.feat_b == a))]
        print(f"  {name:17s} ({a} x {b}): "
              + (f"rank {int(m.index[0]) + 1}/{len(H)}, SHAP={m.shap_interaction.iloc[0]:.5f}"
                 if len(m) else "not evaluated (constant in this sample)"))


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(C.PROCESSED / "refresh_sba.parquet")
    df = df[df.window.eq("main")]
    rows = []

    # ---- (a) startup loans: four models, two FY-only baselines and the leak diagnostic
    Xtr_all, Xte_all, ytr, yte = split(df[df.bizage.eq("startup")], FEATURES)
    Xtr, Xte = Xtr_all[FEATURES], Xte_all[FEATURES]
    print(f"=== Startup loans: train {len(Xtr)} ({int(ytr['event'].sum())} charge-offs), "
          f"test {len(Xte)} ({int(yte['event'].sum())}), {len(FEATURES)} features ===")
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    fy = ["approval_fy"]
    cox0 = CoxPHSurvivalAnalysis(alpha=1.0).fit((Xtr[fy] - mu[fy]) / sd[fy], ytr)
    cox = CoxPHSurvivalAnalysis(alpha=1.0).fit((Xtr - mu) / sd, ytr)
    rsf = RandomSurvivalForest(n_estimators=100, min_samples_leaf=50, max_features="sqrt",
                               n_jobs=4, random_state=0, low_memory=True).fit(Xtr, ytr)
    gbm = boost(Xtr, ytr, Xte, yte, cox=True)
    aft, dte, rng, risk_aft = boost(Xtr, ytr, Xte, yte)
    risks = [("Cox, FY only", cox0.predict((Xte[fy] - mu[fy]) / sd[fy])),
             ("XGBoost-AFT, FY only", boost(Xtr[fy], ytr, Xte[fy], yte)[3]),
             ("Cox (linear, ridge)", cox.predict((Xte - mu) / sd)),
             ("Random Survival Forest", rsf.predict(Xte)),
             (f"Boosted Cox, XGBoost (best_iter={gbm[0].best_iteration})", gbm[3]),
             (f"XGBoost-AFT (best_iter={aft.best_iteration})", risk_aft),
             ("Diagnostic: XGBoost-AFT, current term only (leak)",
              boost(Xtr_all[LEAK], ytr, Xte_all[LEAK], yte)[3])]
    print(f"    {'':50s} C overall   C within FY")
    for name, risk in risks:
        c = concordance_index_censored(yte["event"], yte["time"], risk)[0]
        cw = cindex_within(risk, yte, Xte["approval_fy"])
        print(f"    {name:50s} {c:.3f}       {cw:.3f}")
        rows.append((name, c, cw, "startup", len(Xtr), len(Xte), int(yte["event"].sum())))

    contrib = aft.predict(dte, pred_contribs=True, iteration_range=rng)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    print("\n=== Top 10 features by mean |SHAP| (XGBoost-AFT, startup test set) ===")
    print(imp.head(10).round(4).to_string())
    shap_pairs(aft, dte, rng, FEATURES, "startup")

    # ---- (b) pooled loans: XGBoost-AFT with BusinessAge dummies, to rank startup x terms
    Xtr, Xte, ytr, yte = split(df, POOLED)
    Xtr, Xte = Xtr[POOLED], Xte[POOLED]
    aft, dte, rng, risk = boost(Xtr, ytr, Xte, yte)
    name = f"XGBoost-AFT (best_iter={aft.best_iteration})"
    c = concordance_index_censored(yte["event"], yte["time"], risk)[0]
    cw = cindex_within(risk, yte, Xte["approval_fy"])
    print(f"\n=== Pooled loans: {name}, train {len(Xtr)}, test {len(Xte)} "
          f"({int(yte['event'].sum())} charge-offs): C = {c:.3f}, within FY {cw:.3f} ===")
    rows.append((name, c, cw, "pooled", len(Xtr), len(Xte), int(yte["event"].sum())))
    pd.DataFrame(rows, columns=["model", "concordance", "concordance_within_fy", "sample",
                                "n_train", "n_test", "test_events"]).round(4) \
        .to_csv(TABLES / "refresh_sba_ml_concordance.csv", index=False)
    shap_pairs(aft, dte, rng, POOLED, "pooled")


if __name__ == "__main__":
    main()
