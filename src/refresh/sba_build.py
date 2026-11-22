"""Build the SBA 7(a) loan-level dataset for the refresh extension.

"Survival of the debt-funded startup": the unit is an SBA-guaranteed 7(a) term loan, the
event is SBA's charge-off of the loan and the competing exit is payment in full. Charge-off
is SBA's final loss action and lags default by years; paid in full can be a refinance, a
sale or a normal maturity. Neither is firm failure or success.

Source: SBA 7(a) FOIA loan-level files (public domain) as of 2026-06-30, from
https://data.sba.gov/dataset/7a-504-foia. Two windows, each deduplicated on its own:
  main       approvals FY2010 onward: the modelled sample
  fy2004_05  approvals FY2004-05: descriptive curves only, a period match for the KFS 2004
             cohort (BusinessAge only partly coded; rate and fixed/variable are blank)
Each borrower keeps its first loan in a window (same-day ties: the larger loan), matched on
a normalised name + 5-digit ZIP. No name, address or match key is written.

SBA rewrites TermInMonths for loans that default or are modified, so the term is kept only
as term_current_years, never a covariate or a filter, and feeds payoff_early and
exempt_overdue. Guarantee share follows program rules (85% up to $150k, 75% above, 50%
Express, 90% in the FY2010-11 and FY2021 relief windows), so it enters only as the
small_loan and guar_90 markers; at_150k marks loans sized exactly at the $150k line.
express is SBA Express; Patriot, Community and Export Express are express_other.

Writes data/processed/refresh_sba.parquet. Run: uv run python src/refresh/sba_build.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

RAW = C.ROOT / "data" / "raw" / "sba"
FILES = {"main": ["FOIA_7a_FY2010_FY2019_asof_260630.csv",
                  "FOIA_7a_FY2020_Present_asof_260630.csv"],
         "fy2004_05": ["FOIA_7a_FY2000_FY2009_asof_260630.csv"]}
WINDOWS = {"main": (2010, 2100), "fy2004_05": (2004, 2005)}
ASOF = pd.Timestamp("2026-06-30")
OUT = C.PROCESSED / "refresh_sba.parquet"

USECOLS = ["LocationID", "BorrName", "BorrZip", "GrossApproval", "SBAGuaranteedApproval",
           "ApprovalDate", "ApprovalFY", "FirstDisbursementDate", "ProcessingMethod",
           "InitialInterestRate", "FixedorVariableInterestInd", "TermInMonths", "NaicsCode",
           "FranchiseCode", "ProjectState", "BusinessType", "BusinessAge", "LoanStatus",
           "PaidInFullDate", "ChargeOffDate", "RevolverStatus", "JobsSupported",
           "CollateralInd"]
EVENT_TYPE = {"EXEMPT": 0, "CHGOFF": 1, "P I F": 2}   # CANCLD and COMMIT were never disbursed

# The BusinessAge scheme changed in FY2018. The old "2 to 3 years" band goes to existing
# (the new cut is "2 years or less"); "Unanswered" and blank are unknown.
BUSINESS_AGE = {
    "Startup, Loan Funds will Open Business": "startup",
    "New, Less than 1 Year old": "new",
    "New Business or 2 years or less": "new",
    "Less than 3 years old but at least 2": "existing",
    "Less than 4 years old but at least 3": "existing",
    "Less than 5 years old but at least 4": "existing",
    "Existing, 5 or more years": "existing",
    "Existing or more than 2 years old": "existing",
    "Change of Ownership": "change_of_ownership",
}
PLACEHOLDER = "Less than 4 years old but at least 3"   # most FY2004-05 loans carry it
BIZAGE_DUMMIES = ["bz_startup", "bz_new", "bz_change_of_ownership", "bz_unknown"]  # vs existing

EXPRESS_OTHER = {"Patriot Express Loans", "Community Express", "Export Express",
                 "SBA Express Bridge Loan"}
DELEGATED = {"Preferred Lenders Program", "Preferred Lenders with EWCP",
             "Preferred Lenders with WCP", "PLP MARC"}

# config's map plus four sectors large in SBA lending. Reference: 81, 92, missing.
NAICS_EXTRA = {"11": "agri", "42": "wholesale", "44": "retail", "45": "retail", "62": "health"}
INDUSTRY = C.INDUSTRY_DUMMIES + ["agri", "wholesale", "retail", "health"]

CENSUS_REGION = {
    "northeast": "CT ME MA NH RI VT NJ NY PA",
    "midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "south": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "west": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
    "territory": "PR VI GU AS MP FM MH",
}
STATE_REGION = {s: r for r, states in CENSUS_REGION.items() for s in states.split()}
REGION_DUMMIES = ["northeast", "midwest", "west", "territory"]   # ref: south

STANDARD_TERMS = [60, 84, 120, 180, 240, 300]        # months
SMALL_LOAN = 150_000                                  # top of the 85% guarantee tier
COHORT_BANDS = [(2004, 2005, "2004-05"), (2010, 2014, "2010-14"), (2015, 2019, "2015-19"),
                (2020, 2021, "2020-21"), (2022, 2100, "2022+")]
LEGAL_FORM = (r"\b(?:L L C|LLC|INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LP|LLP|"
              r"PLLC|PC|PA|THE)\b")


def borrower_key(name: pd.Series, zip_: pd.Series) -> pd.Series:
    """Normalised name + 5-digit ZIP; NaN when the name normalises to nothing."""
    n = (name.fillna("").str.upper().str.replace(r"[^A-Z0-9 ]", " ", regex=True)
         .str.replace(LEGAL_FORM, " ", regex=True).str.split().str.join(" "))
    key = n + "|" + zip_.fillna("").str.strip().str[:5]
    return key.where(n.ne(""))


def read(window: str) -> pd.DataFrame:
    """Disbursed term loans approved in the window, with their lender's FY volume."""
    lo, hi = WINDOWS[window]
    parts = []
    for f in FILES[window]:
        d = pd.read_csv(RAW / f, usecols=USECOLS, dtype=str, encoding="latin-1")
        d["ApprovalFY"] = pd.to_numeric(d["ApprovalFY"], errors="coerce")
        # every 7(a) approval (any status, revolvers too) per LocationID and FY: a same-FY
        # proxy on the loan's current assignee, not necessarily the originating lender
        vol = d.groupby(["LocationID", "ApprovalFY"]).size().rename("lender_vol")
        d = d.join(vol, on=["LocationID", "ApprovalFY"])
        parts.append(d[d["ApprovalFY"].between(lo, hi) & d["RevolverStatus"].eq("N")
                       & d["LoanStatus"].isin(list(EVENT_TYPE))])
    return pd.concat(parts, ignore_index=True)


def build(window: str) -> pd.DataFrame:
    d = read(window)
    print(f"\n=== window {window} ===")
    for c in ["ApprovalDate", "FirstDisbursementDate", "PaidInFullDate", "ChargeOffDate"]:
        d[c] = pd.to_datetime(d[c], errors="coerce")
    for c in ["GrossApproval", "SBAGuaranteedApproval", "InitialInterestRate", "TermInMonths",
              "JobsSupported"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    d["bkey"] = borrower_key(d["BorrName"], d["BorrZip"])
    d = d.sort_values(["ApprovalDate", "GrossApproval"], ascending=[True, False],
                      kind="mergesort")
    dup = d["bkey"].notna() & d.duplicated("bkey")
    print(f"  repeat loans dropped: {int(dup.sum()):,}")
    d = d[~dup].drop(columns=["BorrName", "BorrZip", "bkey"])

    # clock starts at first disbursement, else approval (also when disbursed before it)
    disb, appr = d["FirstDisbursementDate"], d["ApprovalDate"]
    imputed = disb.isna() | (disb < appr)
    d["origin_imputed"] = imputed.astype(int)
    status = d["LoanStatus"]
    end = (pd.Series(ASOF, index=d.index).mask(status.eq("CHGOFF"), d["ChargeOffDate"])
           .mask(status.eq("P I F"), d["PaidInFullDate"]).clip(upper=ASOF))
    days = (end - disb.where(~imputed, appr)).dt.days
    keep = end.notna() & ~(days < 0)
    no_term = keep & ~d["TermInMonths"].gt(0)
    print(f"  origin = approval date for {int(imputed.sum()):,} loans ({imputed.mean():.2%}); "
          f"dropped {int((~keep).sum())} with no exit date or one before the origin; kept "
          f"{int(no_term.sum())} with no term ({int((no_term & status.eq('CHGOFF')).sum())} "
          f"charge-offs)")
    d = d[keep].copy()
    status = d["LoanStatus"]
    d["duration"] = days[keep].clip(lower=1) / 365.25          # same-day exits: 1 day
    d["event_type"] = status.map(EVENT_TYPE).astype(int)
    d["event"] = d["event_type"].eq(1).astype(int)
    d["bizage"] = d["BusinessAge"].map(BUSINESS_AGE).fillna("unknown")
    st = d["bizage"].eq("startup")

    # the term is rewritten after default: a standard term means it was left alone
    std = d["TermInMonths"].round().isin(STANDARD_TERMS)
    print("  share with a standard 60/84/120/180/240/300 m term, all / startups: " + "; ".join(
        f"{s} {std[status.eq(s)].mean():.3f} / {std[status.eq(s) & st].mean():.3f}"
        for s in sorted(EVENT_TYPE)))
    d["term_current_years"] = d["TermInMonths"].where(d["TermInMonths"] > 0) / 12.0
    # paid in full > 12 months before the current maturity (deferrals can add a few months)
    d["payoff_early"] = (d["event_type"].eq(2)
                         & (d["duration"] < d["term_current_years"] - 1.0)).astype(int)
    # still EXEMPT > 1 y past the current (maybe extended) maturity: almost surely in
    # default, workout or liquidation
    d["exempt_overdue"] = (d["event_type"].eq(0)
                           & (d["duration"] > d["term_current_years"] + 1.0)).astype(int)
    print(f"  EXEMPT loans > 1 y past current maturity: {int(d.exempt_overdue.sum()):,} "
          f"({int((d.exempt_overdue.eq(1) & st).sum()):,} startups)")

    d["status"] = d["LoanStatus"].str.replace(" ", "", regex=False)
    d["approval_fy"] = d["ApprovalFY"].astype(int)
    d["cohort_band"] = ""
    for lo, hi, lab in COHORT_BANDS:
        d.loc[d.approval_fy.between(lo, hi), "cohort_band"] = lab
    for b in BIZAGE_DUMMIES:
        d[b] = d["bizage"].eq(b[3:]).astype(int)
    d["log_amount"] = np.log(d["GrossApproval"])
    d["small_loan"] = d["GrossApproval"].le(SMALL_LOAN).astype(int)
    d["at_150k"] = d["GrossApproval"].eq(SMALL_LOAN).astype(int)
    guar = (d["SBAGuaranteedApproval"] / d["GrossApproval"]).round(2)
    d["guar_90"] = guar.ge(0.9).astype(int)
    d["rate"] = d["InitialInterestRate"].where(d["InitialInterestRate"] > 0)
    d["variable_rate"] = d["FixedorVariableInterestInd"].map({"V": 1, "F": 0}).astype(float)
    d["collateral"] = d["CollateralInd"].eq("Y").astype(int)
    d["express"] = d["ProcessingMethod"].eq("SBA Express Program").astype(int)
    d["express_other"] = d["ProcessingMethod"].isin(EXPRESS_OTHER).astype(int)
    d["plp"] = d["ProcessingMethod"].isin(DELEGATED).astype(int)
    d["franchise"] = d["FranchiseCode"].notna().astype(int)
    d["btype_individual"] = d["BusinessType"].eq("INDIVIDUAL").astype(int)
    d["btype_partnership"] = d["BusinessType"].eq("PARTNERSHIP").astype(int)
    d["log_jobs"] = np.log1p(d["JobsSupported"].clip(lower=0))
    d["naics2"] = d["NaicsCode"].str[:2]
    ind = d["naics2"].map({**C.NAICS_TO_INDUSTRY, **NAICS_EXTRA})
    for i in INDUSTRY:
        d[i] = ind.eq(i).astype(int)
    d["state"] = d["ProjectState"]
    reg = d["state"].map(STATE_REGION)
    for r in REGION_DUMMIES:
        d[r] = reg.eq(r).astype(int)
    d["log_lender_vol"] = np.log(d["lender_vol"])
    d["window"] = window
    return d


def main() -> None:
    df = pd.concat([build(w) for w in WINDOWS], ignore_index=True)
    print("\nshare approved at exactly $150k: " + ", ".join(
        f"{k} {v:.3f}" for k, v in df.groupby("cohort_band")["at_150k"].mean().items()))
    old = df[df.window.eq("fy2004_05")]
    print(f"share coded '{PLACEHOLDER}' (a placeholder): " + ", ".join(
        f"FY{k} {v:.3f}" for k, v in
        old["BusinessAge"].eq(PLACEHOLDER).groupby(old["approval_fy"]).mean().items()))

    cols = (["window", "approval_fy", "cohort_band", "status", "event_type", "event",
             "payoff_early", "exempt_overdue", "duration", "origin_imputed", "bizage"]
            + BIZAGE_DUMMIES
            + ["log_amount", "small_loan", "at_150k", "guar_90", "rate", "variable_rate",
               "collateral", "express", "express_other", "plp", "franchise",
               "btype_individual", "btype_partnership", "log_jobs", "naics2"]
            + INDUSTRY + ["state"] + REGION_DUMMIES + ["log_lender_vol", "term_current_years"])
    df = df[cols]
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"\nWrote {OUT.relative_to(C.ROOT)}: {len(df):,} loans")
    for w, g in df.groupby("window", sort=False):
        print(f"\n{w}: loans by BusinessAge and status")
        print(pd.crosstab(g["bizage"], g["status"], margins=True).to_string())
    print("\nloans by approval FY and BusinessAge (the scheme changed in FY2018):")
    print(pd.crosstab(df["approval_fy"], df["bizage"]).to_string())


if __name__ == "__main__":
    main()
