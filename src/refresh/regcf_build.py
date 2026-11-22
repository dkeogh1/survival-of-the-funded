"""Build the SEC Regulation Crowdfunding issuer sample for the refresh extension.

The unit is a Reg CF issuer (CIK), the index offering is its first original Form C, and
the clock starts when that offering closes. Sources, both public domain and cut at CUTOFF:
the SEC Crowdfunding Offerings Data Sets (data/raw/regcf/*_cf.zip) and the EDGAR
full-index master files (data/raw/edgar_index/*_master.gz).

Status of the index offering, from its own filings: funded (a C-U reporting a close or
100% of the target, or a C-AR for a year that ended after the first Form C and before any
second one), else failed (a failure C-U), withdrawn (a C-W) or unknown. Origin (the close)
is the first closing C-U, else the deadline, else the first C-AR minus a year; an issuer
funded only through a C-AR enters the risk set at that C-AR (left truncation, `entry`).
Events up to OBS_END = CUTOFF - 12 months, first one wins (event_type):
  1 going dark  nothing filed after the last issuer filing (NOT_ISSUER forms and index-
                offering C-Us > STALE_CU days after the close don't count), and the next
                C-AR due after it passes; dated at that due date (first_report_fy; the
                `*_alt` columns have the first report always due for the close year)
  2 follow-on   a Form D, 1-A, S-1 or new Form C filed > FOLLOWON_GAP days after origin
  3 early C-TR  a C-TR before any C-AR, by an issuer with no Exchange Act filings
  0 censored    any other C-TR (reporting exit), or still observed at OBS_END

Writes data/processed/refresh_regcf.parquet (one row per issuer), refresh_regcf_panel.parquet
(firm-year financials), refresh_regcf_edgar.parquet (cik, form, date) and
output/tables/refresh_regcf_platforms.csv. Issuer names are read only to count CIKs that
share one; no name is written or printed.
Run: uv run python src/refresh/regcf_build.py
"""
from __future__ import annotations
import csv
import gzip
import io
import re
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C

RAW = C.ROOT / "data" / "raw" / "regcf"
EDGAR_RAW = C.ROOT / "data" / "raw" / "edgar_index"
OUT = C.PROCESSED / "refresh_regcf.parquet"
OUT_PANEL = C.PROCESSED / "refresh_regcf_panel.parquet"
OUT_EDGAR = C.PROCESSED / "refresh_regcf_edgar.parquet"
CUTOFF = pd.Timestamp("2026-09-30")
OBS_END = CUTOFF - pd.DateOffset(months=12)   # grace for late C-ARs
CAP_CHANGE = pd.Timestamp("2021-03-16")       # Reg CF cap $1.07M -> $5M
FOLLOWON_GAP = 30          # days after origin before a new raise counts as a follow-on
DUE_DAYS = 120
CLOSE_WINDOW = 30          # days: amounts are read from C-Us this close to origin
STALE_CU = 180             # days: later index-offering C-Us are portal adjustments
CU_AFTER_DEADLINE = 90     # days: C-Us after a 2nd Form C still count for the 1st this late
PRIOR_D_YEARS = 3          # Form D lookback; complete only from 2019 (EDGAR index from 2016q2)

COLS = {
    "FORM_C_SUBMISSION": ["ACCESSION_NUMBER", "SUBMISSION_TYPE", "FILING_DATE", "CIK",
                          "FILE_NUMBER", "PERIOD"],
    "FORM_C_ISSUER_INFORMATION": ["ACCESSION_NUMBER", "PROGRESSUPDATE", "LEGALSTATUSFORM",
                                  "JURISDICTIONORGANIZATION", "DATEINCORPORATION",
                                  "STATEORCOUNTRY", "COMPANYNAME", "COMMISSIONCIK",
                                  "NAMEOFISSUER"],
    "FORM_C_DISCLOSURE": None,
    "FORM_C_SIGNATURE": ["ACCESSION_NUMBER", "PERSONSIGNATURE", "PERSONTITLE"],
    "FORM_C_ISSUER_SIGNATURE": ["ACCESSION_NUMBER", "ISSUERSIGNATURE", "ISSUERTITLE"],
    "FORM_C_COISSUER_INFORMATION": ["ACCESSION_NUMBER"],     # from 2021q1
}
FIN = {"TOTALASSET": "assets", "CASHEQUI": "cash", "ACTRECEIVED": "receivables",
       "SHORTTERMDEBT": "st_debt", "LONGTERMDEBT": "lt_debt", "REVENUE": "revenue",
       "COSTGOODSSOLD": "cogs", "TAXPAID": "tax", "NETINCOME": "net_income"}

# EDGAR forms that are no sign of life from the issuer: SEC and exchange notices, and
# reports filed by insiders and holders
NOT_ISSUER = {"UPLOAD", "EFFECT", "QUALIF", "SEC STAFF ACTION", "SEC STAFF LETTER", "CERT",
              "REVOKED", "CT ORDER", "25-NSE", "NTN 10K", "NTN 10Q", "DRSLTR", "DOSLTR",
              "3", "3/A", "4", "4/A", "5", "5/A", "144", "144/A", "SC 13D", "SC 13D/A",
              "SC 13G", "SC 13G/A", "SCHEDULE 13D", "SCHEDULE 13D/A", "SCHEDULE 13G",
              "SCHEDULE 13G/A"}
FOLLOWON = {"D", "1-A", "S-1", "C"}
EXCHANGE_ACT = {"10-K", "10-Q", "8-K", "10-12G", "10-12B", "8-A12B", "8-A12G", "20-F", "40-F"}

CENSUS_REGION = {
    "northeast": "CT ME MA NH RI VT NJ NY PA",
    "midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "south": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX PR VI GU AS MP",
    "west": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATE_REGION = {s: r for r, states in CENSUS_REGION.items() for s in states.split()}
REGION_DUMMIES = ["northeast", "midwest", "west", "non_us"]    # ref: south (incl. territories)
SECURITY_DUMMIES = ["sec_preferred", "sec_safe", "sec_convertible", "sec_debt",
                    "sec_other"]                                # ref: common stock
N_PLATFORMS = 8
COHORT_BANDS = [(2016, 2019, "2016-19"), (2020, 2021, "2020-21"), (2022, 2100, "2022+")]

# ---- C-U progress-update text
AMOUNT = re.compile(r"\$\s?(?::\s?|X)?(\d[\d,]*(?:\.\d+)?)\s*(million|mm|m|k)?\b"
                    r"|(?:raised|closed on|proceeds of)[:,]?\s+(\d[\d,]*(?:\.\d+)?)"
                    r"(?!\s*(?:%|percent|investors|number|shares|units))", re.I)
NOT_RAISED = re.compile(r"target|goal|minimum|maximum|initial|fee|earned|commission|"
                        r"intermediary|portal|platform|compensation|in addition|previous|"
                        r"up to|cap\b|limit", re.I)
FAIL = re.compile(r"unsuc+es+ful|did not (?:meet|reach|achieve)|failed to|not (?:been )?met|"
                  r"not rea?c?hed|not reach|(?:returned|refunded) to (?:investors|the purchas)|"
                  r"being (?:returned|refunded)|no (?:securities|investments) were sold|"
                  r"did not (?:sell|have any sales)|not accepted any subscriptions|"
                  r"without having raised|offering failed|cancel+ed (?:their|its|the) "
                  r"(?:campaign|offering)|offering (?:was |has been )?(?:cancel+ed|"
                  r"terminated|withdrawn)", re.I)
RAISED_POS = re.compile(r"(?:raised|sold)[^.$]{0,60}\$\s?[1-9]", re.I)
REFUND = re.compile(r"refund|returned to", re.I)
NOT_CASH = re.compile(r"exchange transaction", re.I)
PCT = re.compile(r"(\d+(?:\.\d+)?)\s?%")
PCT_OF = re.compile(r"target|goal|minimum|funding|fundrais|offering amount", re.I)
INTERIM = re.compile(r"fifty percent|ongoing", re.I)
REACHED = re.compile(r"(?:met|reached|achieved|exceeded|hit|more than) (?:the|its) "
                     r"(?:offering )?(?:target|minimum|maximum)|"
                     r"(?:target|goal)[^.]{0,40}(?:reached|met|achieved|exceeded|raised)|"
                     r"(?:maximum|max) (?:offering amount|target)|full target|success|"
                     r"raised the maximum|reached 100 ?(?:%|percent)|fully subscribed|"
                     r"funded in full|exceeded its (?:original )?(?:goal|target)|"
                     r"completed (?:its|the|their) offering|completion of (?:the )?offering|"
                     r"offering (?:is |has |was )?(?:been )?closed", re.I)
CLOSE = re.compile(r"\bclos|final|end of offering|ended|concluded|complet|total (?:amount )?"
                   r"raised|raised a total|sold for|terminating", re.I)
FEE = re.compile(r"(\d+(?:\.\d+)?)\)?\s*(?:%|percent)", re.I)


def read_table(name: str) -> pd.DataFrame:
    parts = []
    for f in sorted(RAW.glob("*_cf.zip")):
        z = zipfile.ZipFile(f)
        member = [m for m in z.namelist() if m.endswith(f"/{name}.tsv")]
        if member:
            text = z.read(member[0]).decode("utf-8", errors="replace")
            parts.append(pd.read_csv(io.StringIO(text), sep="\t", quoting=csv.QUOTE_NONE,
                                     dtype=str, keep_default_na=False, na_values=[""],
                                     usecols=COLS[name]))
    return pd.concat(parts, ignore_index=True)


def read_edgar(ciks: set[int]) -> pd.DataFrame:
    """Every EDGAR filing by a Reg CF issuer up to CUTOFF (company names dropped; the
    accession number is kept in memory to match data-set rows)."""
    rows, keys = [], {str(c) for c in ciks}
    for f in sorted(EDGAR_RAW.glob("*_master.gz")):
        with gzip.open(f, "rt", encoding="latin-1") as fh:
            for line in fh:
                p = line.rstrip("\n").split("|")
                if len(p) == 5 and p[0] in keys:
                    rows.append((int(p[0]), p[2], p[3], p[4].rsplit("/", 1)[-1][:-4]))
    e = pd.DataFrame(rows, columns=["cik", "form", "date", "acc"])
    e["date"] = pd.to_datetime(e["date"])
    return e[e.date <= CUTOFF].sort_values(["cik", "date"], kind="mergesort") \
        .reset_index(drop=True)


def parse_amount(text: str) -> float:
    """First dollar amount in a C-U that reads as money raised (not a target or a fee)."""
    for m in AMOUNT.finditer(text):
        ctx = " ".join(text[:m.start()].split()[-4:])          # the four words before it
        if NOT_RAISED.search(ctx) or re.match(r"\s*per\b", text[m.end():], re.I):
            continue
        mult = (m.group(2) or "").lower()
        return float((m.group(1) or m.group(3)).replace(",", "")) * (
            1e6 if mult in ("million", "mm", "m") else 1e3 if mult == "k" else 1.0)
    return np.nan


def classify_cu(text: str) -> tuple[str, float, bool]:
    """(class, amount, closing) for one C-U: fail, interim (under 100% of the target),
    target (100% reached, maybe still open), closed (an amount raised) or other."""
    t = text or ""
    if NOT_CASH.search(t):
        return "other", np.nan, False          # securities exchanged, not sold for cash
    amt = parse_amount(t)
    closing = bool(CLOSE.search(t))
    sold = bool(RAISED_POS.search(t)) and not REFUND.search(t)  # "terminated ... and raised $X"
    if (FAIL.search(t) and not sold) or amt == 0:
        return "fail", np.nan, closing
    pcts = [float(m.group(1)) for m in PCT.finditer(t)
            if PCT_OF.search(t[m.end():m.end() + 60])]
    if pcts and max(pcts) < 100 or not pcts and INTERIM.search(t):
        return "interim", amt, False
    if pcts or REACHED.search(t):
        return ("closed" if closing and amt > 0 else "target"), amt, closing
    if amt > 0:
        return "closed", amt, True
    return "other", np.nan, False


def security(kind: str, desc: str) -> str:
    kinds = {"Common Stock": "common", "Preferred Stock": "preferred", "Debt": "debt"}
    d = desc.lower() if isinstance(desc, str) else ""
    if kind in kinds:
        return kinds[kind]
    if re.search(r"\bsafe\b|future equity|\bcafe", d):
        return "safe"
    if re.search(r"convertible|crowd ?notes?\b", d):
        return "convertible"
    if re.search(r"preferred", d):
        return "preferred"
    if re.search(r"common|stock|shares", d) and not re.search(r"unit|interest", d):
        return "common"
    if re.search(r"\bnotes?\b|loan|bond|debt|debenture", d) and not re.search(r"revenue", d):
        return "debt"
    return "other"          # LLC units and interests, revenue share, film financing, ...


def brand_of(name: str) -> str:
    """An intermediary's brand: the first distinctive word of its name, which joins e.g.
    StartEngine's portal and broker-dealer, and Republic's two OpenDeal entities."""
    words = [w for w in re.findall(r"[a-z0-9]+", name.lower()) if w not in
             {"llc", "inc", "corp", "corporation", "co", "ltd", "lp", "pbc", "the", "funding",
              "portal", "capital", "securities", "market", "markets"}]
    return words[0] if words else "unnamed"


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def fin(frame: pd.DataFrame, k: str, lag: int) -> np.ndarray:
    """A Form C / C-AR financial item for the most recent (lag 0) or prior fiscal year."""
    c = [x for x in frame.columns if x.startswith(k) and (("PRIOR" in x) == (lag == 1))]
    return num(frame[c[0]]).to_numpy()


def fin_rows(frame: pd.DataFrame, cik, fy, source, filed) -> list[pd.DataFrame]:
    rows = []
    for lag in [0, 1]:
        r = pd.DataFrame({"cik": cik, "fy": fy - lag,
                          "source": source + ("_recent" if lag == 0 else "_prior"),
                          "filed": filed})
        for k, v in FIN.items():
            r[v] = fin(frame, k, lag)
        r["employees"] = num(frame["CURRENTEMPLOYEES"]).to_numpy() if lag == 0 else np.nan
        rows.append(r)
    return rows


def due_date(fy: float) -> pd.Timestamp:
    return pd.Timestamp(int(fy), 12, 31) + pd.Timedelta(days=DUE_DAYS)


def missed_due(first_fy: pd.Series, last_fy: pd.Series, last_filing: pd.Series) -> pd.Series:
    """The first C-AR due after the last filing: the first report covers `first_fy`, and a
    year already reported is not due again."""
    def one(first, last, filed):
        fy = int(first) if np.isnan(last) else max(int(first), int(last) + 1)
        while due_date(fy) <= filed:
            fy += 1
        return due_date(fy)
    return pd.Series([one(y, f, l) if pd.notna(y) else pd.NaT
                      for y, f, l in zip(first_fy, last_fy, last_filing)], index=first_fy.index)


def first_report_fy(origin: pd.Series, first_c: pd.Series) -> pd.Series:
    """The year before the close if the offering was open at that year end and closed
    before that year's report was due, else the year of the close."""
    y = origin.dt.year
    prior_due = pd.to_datetime((y - 1).astype("Int64").astype(str) + "-12-31", errors="coerce") \
        + pd.Timedelta(days=DUE_DAYS)
    return y - ((first_c.dt.year < y) & (origin < prior_due)).astype(int)


def first_event(due_missed: pd.Series, followon: pd.Series, ctr: pd.Series,
                early_tr: pd.Series) -> tuple[pd.Series, pd.Series]:
    """End date and type of the first event by OBS_END (ties: dark, follow-on, early C-TR,
    reporting exit); 0 with end OBS_END if none."""
    cand = pd.DataFrame({
        1: due_missed.where(due_missed <= OBS_END),
        2: followon.where(followon <= OBS_END),
        3: ctr.where(early_tr & (ctr <= OBS_END)),
        0: ctr.where(~early_tr & (ctr <= OBS_END)),          # reporting exit
    })
    far = cand.apply(lambda c: c.fillna(pd.Timestamp("2200-01-01")))
    any_ev = cand.notna().any(axis=1)
    return far.min(axis=1).where(any_ev, OBS_END), far.idxmin(axis=1).where(any_ev, 0).astype(int)


def funding(sub: pd.DataFrame, info: pd.DataFrame, dsc: pd.DataFrame,
            coiss: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """One row per issuer: its index offering, funding evidence, status and origin. Also
    returns the index offering's own filings and the original C-ARs."""
    orig = sub[sub.SUBMISSION_TYPE.eq("C")]
    first = orig.drop_duplicates("cik").set_index("cik")
    df = pd.DataFrame(index=first.index)
    df["first_c_date"] = first["date"]
    df["file_number"] = first["FILE_NUMBER"]
    df["first_acc"] = first["ACCESSION_NUMBER"]
    df["n_offerings"] = orig.groupby("cik").size()
    df["second_c_date"] = orig[orig.groupby("cik").cumcount().eq(1)].set_index("cik")["date"]
    own = sub.merge(df[["file_number"]].reset_index(), left_on=["cik", "FILE_NUMBER"],
                    right_on=["cik", "file_number"])
    own_c = own[own.SUBMISSION_TYPE.isin(["C", "C/A"])]
    # crowdfunding-vehicle offerings (allowed from March 2021) list a co-issuer
    df["coissuer"] = df.index.isin(
        own_c.loc[own_c.ACCESSION_NUMBER.isin(set(coiss.ACCESSION_NUMBER)), "cik"]).astype(int)
    oc = own_c.join(df[["second_c_date"]], on="cik")
    oc = oc[oc.second_c_date.isna() | (oc.date < oc.second_c_date)]
    deadline = pd.to_datetime(dsc["DEADLINEDATE"].str[:10], errors="coerce")
    df["index_deadline"] = oc.ACCESSION_NUMBER.map(deadline).groupby(oc.cik).max()

    cu = own[own.SUBMISSION_TYPE.eq("C-U")].merge(
        info[["ACCESSION_NUMBER", "PROGRESSUPDATE"]], on="ACCESSION_NUMBER", how="left")
    cu = cu.join(df[["second_c_date", "index_deadline"]], on="cik")
    # a C-U filed after a 2nd Form C belongs to that offering, unless it comes within
    # CU_AFTER_DEADLINE days of the first offering's deadline
    cu = cu[cu.second_c_date.isna() | (cu.date < cu.second_c_date)
            | (cu.date <= cu.index_deadline + pd.Timedelta(days=CU_AFTER_DEADLINE))].copy()
    parsed = cu["PROGRESSUPDATE"].fillna("").map(classify_cu)
    cu["cu_class"], cu["cu_amount"] = parsed.str[0], parsed.str[1]
    cu["cu_closing"] = parsed.str[2].astype(bool)
    closed = cu[cu.cu_class.isin(["closed", "target"]) & cu.cu_closing]
    df["cu_close_date"] = closed.groupby("cik")["date"].min()
    near = closed[closed.date <= closed.cik.map(df.cu_close_date)
                  + pd.Timedelta(days=CLOSE_WINDOW)]
    df["cu_close_amount"] = near.groupby("cik")["cu_amount"].last()
    tgt = cu[cu.cu_class.eq("target")]
    df["cu_target_date"] = tgt.groupby("cik")["date"].min()
    df["cu_any"] = cu.groupby("cik").size().reindex(df.index, fill_value=0)

    ar = sub[sub.SUBMISSION_TYPE.isin(["C-AR", "C-AR/A"])].copy()
    ar["fy"] = (ar["period"] - pd.Timedelta(days=150)).dt.year      # Dec FYE convention
    df["last_fy"] = ar.groupby("cik")["fy"].max()
    ar_orig = ar[ar.SUBMISSION_TYPE.eq("C-AR")].join(df[["second_c_date", "first_c_date"]],
                                                       on="cik")
    df["first_ar_date"] = ar_orig.groupby("cik")["date"].min()
    df["n_ar"] = ar_orig.groupby("cik").size().reindex(df.index, fill_value=0)
    # a C-AR vouches for the first offering if its year ended after that Form C was filed
    # and before any second Form C (an earlier year updates an open offering's financials)
    vouch = ar_orig[(ar_orig.second_c_date.isna() | (ar_orig.period < ar_orig.second_c_date))
                    & (ar_orig.period >= ar_orig.first_c_date)]
    df["ar_vouch_date"] = vouch.groupby("cik")["date"].min()
    df["ar_vouch_fy"] = vouch.groupby("cik")["fy"].first()
    late = (ar_orig.date - ar_orig.period).dt.days - DUE_DAYS
    print(f"C-ARs filed more than 12 months after the due date: {late.gt(365).mean():.1%}")

    cu_funded = df.cu_close_date.notna() | df.cu_target_date.notna()
    ar_funded = df.ar_vouch_date.notna()
    df["status"] = np.select(
        [cu_funded | ar_funded, df.index.isin(cu.loc[cu.cu_class.eq("fail"), "cik"]),
         df.index.isin(own.loc[own.SUBMISSION_TYPE.eq("C-W"), "cik"])],
        ["funded", "failed", "withdrawn"], "unknown")
    df["funded_via"] = np.select([cu_funded, ar_funded], ["c_u", "c_ar"], "")
    print(f"\n=== Funding status of the first offering: {len(df):,} issuers ===\n  " + ", ".join(
        f"{k} {v:,} ({v / len(df):.1%})" for k, v in df.status.value_counts().items())
          + f"\n  funded via C-U {int(cu_funded.sum()):,}, via C-AR only "
          f"{int((ar_funded & ~cu_funded).sum()):,}")
    print(f"  crowdfunding-vehicle (co-issuer) offerings {int(df.coissuer.sum()):,}, by year: "
          + ", ".join(f"{k} {v}" for k, v in df[df.coissuer.eq(1)].first_c_date.dt.year
                      .value_counts().sort_index().items()))
    fv = df[df.status.eq("funded")]
    print(pd.concat([pd.crosstab(df.coissuer, df.status, normalize="index"),
                     pd.crosstab(fv.coissuer, fv.funded_via, normalize="index")
                     .add_prefix("funded_via_")], axis=1).round(3).to_string())

    # origin: the first closing C-U, else the deadline (if after the Form C and before any
    # C-AR), else the first C-AR - 1 year (an offering stays open >= 21 days), else the
    # first C-U reporting 100% of the target
    ofr = own_c.join(df[["cu_close_date"]], on="cik")
    ofr = ofr[ofr.cu_close_date.isna() | (ofr.date <= ofr.cu_close_date)]
    df["n_amendments"] = ofr.groupby("cik").size() - 1
    df["terms_acc"] = ofr.groupby("cik")["ACCESSION_NUMBER"].last()
    dl = deadline.reindex(df.terms_acc.values).set_axis(df.index)
    ok_dl = dl.notna() & (dl >= df.first_c_date) & (
        df.first_ar_date.isna() | (dl < df.first_ar_date))
    ar_close = df.first_ar_date - pd.Timedelta(days=365)
    floor = df.first_c_date + pd.Timedelta(days=21)
    ar_close = ar_close.where(ar_close > floor, floor).where(df.first_ar_date.notna())
    df["origin"] = df.cu_close_date
    df["origin_source"] = np.where(df.cu_close_date.notna(), "c_u_close", "")
    for src, when in [("deadline", dl.where(ok_dl)), ("first_c_ar_minus_1y", ar_close),
                      ("c_u_target", df.cu_target_date)]:
        use = df.origin.isna() & when.notna()
        df.loc[use, "origin"] = when[use]
        df.loc[use, "origin_source"] = src
    via_ar = df.funded_via.eq("c_ar")
    df["entry_date"] = df.origin
    df.loc[via_ar, "entry_date"] = np.maximum(df.loc[via_ar, "ar_vouch_date"],
                                              df.loc[via_ar, "ar_vouch_fy"].map(due_date))

    # which year the first report covers, checked on the C-U-funded issuers that file one
    df["first_fy"] = first_report_fy(df.origin, df.first_c_date)
    post = ar_orig[ar_orig.date > ar_orig.cik.map(df.origin)].groupby("cik")["fy"].min()
    ev = df.funded_via.eq("c_u") & df.index.isin(post.index)
    p1, rule, close_y = post.reindex(df.index)[ev], df.first_fy[ev], df.origin.dt.year[ev]
    ja = df.origin.dt.month.le(4)[ev]
    print(f"\n  first C-AR after the close reports the rule's year for {p1.eq(rule).mean():.1%}"
          f" of {int(ev.sum()):,} C-U-funded issuers (the close year: "
          f"{p1.eq(close_y).mean():.1%}); closes in Jan-Apr: {p1[ja].eq(rule[ja]).mean():.1%} "
          f"({p1[ja].eq(close_y[ja]).mean():.1%})")

    win = pd.Timedelta(days=CLOSE_WINDOW)
    tgt = tgt[tgt.date <= tgt.cik.map(df.origin) + win]
    df["cu_target_amount"] = tgt.groupby("cik")["cu_amount"].max()
    df["cu_after_close"] = df.index.isin(cu.loc[cu.date > cu.cik.map(df.origin) + win, "cik"]) \
        .astype(int)
    return df, own, ar


def events(df: pd.DataFrame, sub: pd.DataFrame, own: pd.DataFrame, edgar: pd.DataFrame) -> None:
    own_cu = own[own.SUBMISSION_TYPE.eq("C-U")]
    stale = own_cu[own_cu.date > own_cu.cik.map(df.origin) + pd.Timedelta(days=STALE_CU)]
    life = edgar[~edgar.form.isin(NOT_ISSUER) & ~edgar.acc.isin(set(stale.ACCESSION_NUMBER))]
    df["last_filing"] = life.groupby("cik")["date"].max()

    tr = sub.loc[sub.SUBMISSION_TYPE.eq("C-TR"), ["cik", "date"]].merge(
        sub.loc[sub.SUBMISSION_TYPE.eq("C-TR-W"), ["cik", "date"]]
        .rename(columns={"date": "w_date"}), on="cik", how="left")
    tr["withdrawn"] = (tr.w_date >= tr.date) & (tr.w_date <= tr.date + pd.Timedelta(days=180))
    tr = tr.groupby(["cik", "date"])["withdrawn"].any().reset_index()
    df["ctr_date"] = tr[~tr.withdrawn].drop_duplicates("cik").set_index("cik")["date"]
    df["exchange_act"] = df.index.isin(edgar.loc[edgar.form.isin(EXCHANGE_ACT), "cik"])
    early_tr = df.ctr_date.notna() & ~df.exchange_act \
        & (df.first_ar_date.isna() | (df.ctr_date < df.first_ar_date))
    df["ctr_early"] = early_tr.astype(int)

    fo = edgar[edgar.form.isin(FOLLOWON)].join(df[["origin"]], on="cik")
    fo = fo[(fo.date - fo.origin).dt.days > FOLLOWON_GAP].drop_duplicates("cik").set_index("cik")
    df["followon_date"], df["followon_form"] = fo["date"], fo["form"]
    pre_d = edgar[edgar.form.eq("D")].join(df[["first_c_date"]], on="cik")
    pre_d = pre_d[(pre_d.date < pre_d.first_c_date)
                  & (pre_d.date >= pre_d.first_c_date - pd.DateOffset(years=PRIOR_D_YEARS))]
    df["prior_regd"] = df.index.isin(pre_d.cik).astype(int)

    for sfx, first_fy in [("", df.first_fy), ("_alt", df.origin.dt.year)]:
        df["due_missed" + sfx] = missed_due(first_fy, df.last_fy, df.last_filing)
        end, etype = first_event(df["due_missed" + sfx], df.followon_date, df.ctr_date, early_tr)
        df["end_date" + sfx], df["event_type" + sfx] = end, etype
        df["event" + sfx] = etype.isin([1, 3]).astype(int)   # failure proxy: dark or early C-TR
        df["duration" + sfx] = (end - df.origin).dt.days / 365.25
    df["reporting_exit"] = (df.event_type.eq(0) & ~early_tr & df.ctr_date.eq(df.end_date)) \
        .astype(int)
    df["entry"] = ((df.entry_date - df.origin).dt.days / 365.25).clip(lower=0)


def covariates(df: pd.DataFrame, T: pd.DataFrame, B: pd.DataFrame, BI: pd.DataFrame,
               sig: pd.DataFrame, isig: pd.DataFrame) -> None:
    """Offering terms at the close (T), financials and firm facts from the original Form C
    (B, BI), and the people who signed it."""
    df["security"] = [security(k, d) for k, d in zip(T["SECURITYOFFEREDTYPE"],
                                                     T["SECURITYOFFEREDOTHERDESC"])]
    for s in SECURITY_DUMMIES:
        df[s] = df["security"].eq(s[4:]).astype(int)
    df["equity"] = df["security"].isin(["common", "preferred", "safe", "convertible"]) \
        .astype(int)
    df["target"] = num(T["OFFERINGAMOUNT"])
    df["oversub"] = T["OVERSUBSCRIPTIONACCEPTED"].eq("Y").astype(int)
    # a parsed raise over the cap or the maximum offering, or under half the target, is
    # rejected and the target used instead
    raised = df.cu_close_amount.fillna(df.cu_target_amount)
    cap = np.where(df.origin.fillna(df.first_c_date) >= CAP_CHANGE, 5.0e6, 1.07e6)
    ceiling = np.fmax(num(T["MAXIMUMOFFERINGAMOUNT"]).fillna(0).to_numpy(),
                      df.target.to_numpy()) * 1.05
    raised = raised.mask((raised > cap * 1.05) | (raised > ceiling) | (raised < df.target * 0.5))
    df["raised_from_target"] = raised.isna().astype(int)
    df["raised"] = raised.fillna(df.target)
    ok_t = df.target > 0
    df["log_raised"] = np.log(df.raised.where(df.raised > 0))
    df["log_raised_ratio"] = np.log((df.raised / df.target).where(ok_t)).clip(-1, 5)
    df["log_target"] = np.log(df.target.where(ok_t))
    fee = T["COMPENSATIONAMOUNT"].fillna("").map(
        lambda t: next((float(m.group(1)) for m in FEE.finditer(t)
                        if 0 < float(m.group(1)) <= 20), np.nan))
    df["fee_missing"] = fee.isna().astype(int)
    df["fee_pct"] = fee.fillna(fee.groupby(df.platform_cik).transform("median")) \
        .fillna(fee.median())

    df["debtfin"] = ((num(B["SHORTTERMDEBTMRECENTFISCALYEAR"]) > 0)
                     | (num(B["LONGTERMDEBTRECENTFISCALYEAR"]) > 0)).astype(int)
    rev = num(B["REVENUEMOSTRECENTFISCALYEAR"])
    assets = num(B["TOTALASSETMOSTRECENTFISCALYEAR"])
    df["prerev"] = (rev.fillna(0) <= 0).astype(int)
    df["log_rev"] = np.log1p(rev.clip(lower=0))
    df["log_emp"] = np.log1p(num(B["CURRENTEMPLOYEES"]).clip(lower=0))
    df["log_assets"] = np.log1p(assets.clip(lower=0))
    df["neg_income"] = (num(B["NETINCOMEMOSTRECENTFISCALYEAR"]) < 0).astype(int)
    df["cash_share"] = (num(B["CASHEQUIMOSTRECENTFISCALYEAR"]).clip(lower=0)
                        / assets.where(assets > 0)).clip(0, 1).fillna(0)

    people = pd.concat([
        sig.rename(columns={"PERSONSIGNATURE": "name", "PERSONTITLE": "title"}),
        isig.rename(columns={"ISSUERSIGNATURE": "name", "ISSUERTITLE": "title"})])
    people = people[people.ACCESSION_NUMBER.isin(df.first_acc)]
    people["name"] = people["name"].fillna("").str.lower() \
        .str.replace(r"[^a-z ]", "", regex=True).str.split().str.join(" ")
    by_acc = people[people["name"].ne("")].groupby("ACCESSION_NUMBER")
    df["team_size"] = by_acc["name"].nunique().reindex(df.first_acc.values).fillna(1) \
        .clip(upper=8).to_numpy()
    df["founder_signer"] = by_acc["title"].apply(
        lambda x: x.fillna("").str.contains("founder", case=False).any()) \
        .reindex(df.first_acc.values).fillna(False).astype(int).to_numpy()

    inc = pd.to_datetime(BI["DATEINCORPORATION"].str[:10], errors="coerce")
    df["age_years"] = ((df.first_c_date - inc).dt.days / 365.25).where(inc <= df.first_c_date)
    legal = BI["LEGALSTATUSFORM"]
    df["llc"] = legal.eq("Limited Liability Company").astype(int)
    df["legal_other"] = (~legal.isin(["Corporation", "Limited Liability Company"])).astype(int)
    df["delaware"] = BI["JURISDICTIONORGANIZATION"].eq("DE").astype(int)
    reg = BI["STATEORCOUNTRY"].map(STATE_REGION).fillna("non_us")
    for r in REGION_DUMMIES:
        df[r] = reg.eq(r).astype(int)
    df["offer_year"] = df.first_c_date.dt.year
    df["origin_year"] = df.origin.dt.year
    df["post_cap"] = (df.first_c_date >= CAP_CHANGE).astype(int)
    df["cohort_band"] = ""
    for lo, hi, lab in COHORT_BANDS:
        df.loc[df.offer_year.between(lo, hi), "cohort_band"] = lab


def panel_outcomes(df: pd.DataFrame, ar: pd.DataFrame, disc: pd.DataFrame,
                   B: pd.DataFrame) -> pd.DataFrame:
    """Firm-year financials from the Form C's two fiscal years and every C-AR's, and the
    LIML outcomes. The Form C's "most recent fiscal year" is that of a C-AR repeating its
    assets, revenue and net income where one exists, else the filing year - 1 (- 2 for a
    Form C filed in January or February, which usually still carries older statements)."""
    ard = ar.merge(disc, on="ACCESSION_NUMBER", how="left")
    ar_rows = fin_rows(ard, ard.cik.to_numpy(), ard.fy.to_numpy(),
                       np.where(ard.SUBMISSION_TYPE.eq("C-AR"), "c_ar", "c_ar_a"),
                       ard.date.to_numpy())
    key, sentinel = ["assets", "revenue", "net_income"], -9.99e15
    fc = pd.DataFrame({"cik": df.index, "assets": fin(B, "TOTALASSET", 0),
                       "revenue": fin(B, "REVENUE", 0), "net_income": fin(B, "NETINCOME", 0)})
    fc = fc[fc[key].fillna(0).abs().sum(axis=1) > 0].fillna(sentinel)
    arv = pd.concat(ar_rows)[["cik", "fy"] + key].fillna(sentinel)
    mt = fc.merge(arv, on=["cik"] + key).groupby("cik")["fy"].agg(["min", "max"])
    fy_match = mt["min"].where(mt["min"].eq(mt["max"])).dropna()
    fd = df.first_c_date.reindex(fy_match.index)
    lag = (fd.dt.year - fy_match).groupby(np.select(
        [fd.dt.month.le(2), fd.dt.month.le(4)], ["Jan-Feb", "Mar-Apr"], "May-Dec"))
    print(f"\n  Form C fiscal year matched to a C-AR ({len(fy_match):,} issuers), share filing "
          f"year - 1 / - 2: " + "; ".join(f"{k} {v.eq(1).mean():.2f} / {v.eq(2).mean():.2f}"
                                          for k, v in lag))
    fy_rule = df.first_c_date.dt.year - 1 - df.first_c_date.dt.month.le(2).astype(int)
    fy0 = fy_match.reindex(df.index).fillna(fy_rule).astype(int)
    panel = pd.concat(fin_rows(B, df.index, fy0.to_numpy(), "form_c", df.first_c_date.to_numpy())
                      + ar_rows, ignore_index=True)
    panel = panel[panel.cik.isin(df.index)]
    # one row per firm-year: a report's own year beats a prior-year column, a later filing
    # an earlier one
    panel["rank"] = panel.source.str.endswith("_recent").astype(int)
    panel = panel.sort_values(["cik", "fy", "rank", "filed"], kind="mergesort") \
        .drop_duplicates(["cik", "fy"], keep="last").drop(columns="rank")

    rec = panel[panel.source.isin(["c_ar_recent", "c_ar_a_recent"])].join(df[["end_date"]],
                                                                          on="cik")
    fy_end = pd.to_datetime(pd.DataFrame({"year": rec.fy, "month": 12, "day": 31}),
                            errors="coerce")
    last = rec[(fy_end <= rec.end_date) & (rec.fy > rec.cik.map(fy0))] \
        .sort_values(["cik", "fy"]).groupby("cik").last()
    df["rev_first"], df["emp_first"] = df["log_rev"], df["log_emp"]
    df["rev_last"] = np.log1p(last["revenue"].clip(lower=0)).reindex(df.index) \
        .fillna(df.rev_first)
    df["emp_last"] = np.log1p(last["employees"].clip(lower=0)).reindex(df.index) \
        .fillna(df.emp_first)
    df["has_report"] = df.index.isin(last.index).astype(int)
    df["last_report_fy"] = last["fy"].reindex(df.index)
    return panel


def same_name_ciks(df: pd.DataFrame, sub: pd.DataFrame, info: pd.DataFrame) -> None:
    """Dark startups whose normalised issuer name another CIK uses, and how many of those
    CIKs start filing within 30 days before their last filing or later (names stay in
    memory)."""
    nm = info[["ACCESSION_NUMBER", "NAMEOFISSUER"]].merge(
        sub[["ACCESSION_NUMBER", "cik", "date"]], on="ACCESSION_NUMBER")
    nm["n"] = nm.NAMEOFISSUER.fillna("").str.lower() \
        .str.replace(r"[^a-z0-9 ]", " ", regex=True) \
        .str.replace(r"\b(?:inc|llc|corp|corporation|co|ltd|pbc|lp|company|the)\b", " ",
                     regex=True).str.split().str.join(" ")
    nm = nm[nm.n.ne("")]
    first_seen = nm.groupby("cik")["date"].min()
    pairs = nm[["n", "cik"]].drop_duplicates()
    pairs = pairs.merge(pairs, on="n", suffixes=("", "_other"))
    dark = df[df.status.eq("funded") & df.in_window.eq(1) & df.valid.eq(1)
              & df.startup.eq(1) & df.event_type.eq(1)]
    pp = pairs[pairs.cik.ne(pairs.cik_other) & pairs.cik.isin(dark.index)]
    cont = pp[pp.cik_other.map(first_seen).to_numpy()
              >= (pp.cik.map(dark.last_filing) - pd.Timedelta(days=30)).to_numpy()]
    print(f"  dark startups sharing a normalised name with another CIK: {pp.cik.nunique()}; "
          f"that CIK starts filing around their last filing for {cont.cik.nunique()}")


def platform_table(df: pd.DataFrame, sub: pd.DataFrame, allc: pd.DataFrame,
                   brand: pd.Series) -> pd.DataFrame:
    """Per intermediary: funding, who files (the accession prefix is the filer agent's
    CIK), and how its startups end. Aggregates only."""
    brand_int = pd.Series(brand.to_numpy(), index=brand.index.astype(int))
    agent = sub.assign(agent=sub.ACCESSION_NUMBER.str[:10].astype(int))
    agent["by_portal"] = agent.agent.map(brand_int).eq(agent.cik.map(df.brand))
    agent["self"] = agent.agent.eq(agent.cik)
    agent["platform"] = agent.cik.map(df.platform)
    idx_c = agent[agent.ACCESSION_NUMBER.isin(df.first_acc)].groupby("platform")
    fu = df.status.eq("funded")
    ar_f = agent[agent.SUBMISSION_TYPE.eq("C-AR") & agent.cik.isin(df.index[fu])] \
        .groupby("platform")
    f = df[fu]
    fm = f[f.in_window.eq(1) & f.valid.eq(1) & f.startup.eq(1)]
    gf, gm = f.groupby("platform"), fm.platform
    pl = pd.DataFrame({
        "first_offerings": df.groupby("platform").size(),
        "funded_share": fu.groupby(df.platform).mean(),
        "form_c_filed_by_portal": idx_c["by_portal"].mean(),
        "funded": gf.size(),
        "funded_via_c_u": f.funded_via.eq("c_u").groupby(f.platform).mean(),
        "amount_from_c_u": 1 - gf["raised_from_target"].mean(),
        "c_ar_per_funded": gf["n_ar"].mean(),
        "c_ar_filed_by_portal": ar_f["by_portal"].mean(),
        "c_ar_self_filed": ar_f["self"].mean(),
        "startups_in_sample": fm.groupby("platform").size(),
        "dark_first_event": fm.event_type.eq(1).groupby(gm).mean(),
        "followon_first_event": fm.event_type.eq(2).groupby(gm).mean(),
        "coissuer_share": gf["coissuer"].mean(),
        "first_form_c": allc.groupby("platform")["date"].min().dt.strftime("%Y-%m-%d"),
        "last_form_c": allc.groupby("platform")["date"].max().dt.strftime("%Y-%m-%d"),
    })
    pl.index.name = "platform"
    return pl.sort_values("funded", ascending=False).round(4)


def main() -> None:
    sub, info, disc, sig, isig, coiss = (read_table(n) for n in COLS)
    sub = sub.dropna(subset=["CIK"])
    sub["cik"] = sub["CIK"].astype(int)          # merges CIKs written with other zero-padding
    sub["date"] = pd.to_datetime(sub["FILING_DATE"], format="%Y%m%d")
    sub["period"] = pd.to_datetime(sub["PERIOD"], format="%Y%m%d", errors="coerce")
    sub = sub[sub["date"] <= CUTOFF].sort_values(["cik", "date", "ACCESSION_NUMBER"],
                                                 kind="mergesort")
    edgar = read_edgar(set(sub["cik"]))
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    edgar[["cik", "form", "date"]].to_parquet(OUT_EDGAR, index=False)

    dsc, inf = disc.set_index("ACCESSION_NUMBER"), info.set_index("ACCESSION_NUMBER")
    df, own, ar = funding(sub, info, dsc, coiss)
    events(df, sub, own, edgar)

    # intermediaries grouped by brand; the top N_PLATFORMS by funded issuers get dummies
    allc = sub[sub.SUBMISSION_TYPE.eq("C")].merge(
        info[["ACCESSION_NUMBER", "COMPANYNAME", "COMMISSIONCIK"]], on="ACCESSION_NUMBER")
    brand = allc.groupby("COMMISSIONCIK")["COMPANYNAME"].agg(lambda x: x.mode().iloc[0]) \
        .map(brand_of)
    multi = brand[brand.duplicated(keep=False)].value_counts().sort_index()
    print(f"  intermediaries: {len(brand)} CIKs, {brand.nunique()} brands; {len(multi)} with "
          f"more than one CIK: " + ", ".join(f"{k} {v}" for k, v in multi.items()))
    df["platform_cik"] = inf["COMMISSIONCIK"].reindex(df.terms_acc.values).to_numpy()
    df["brand"] = df.platform_cik.map(brand)
    fu = df.status.eq("funded")
    top = df.loc[fu, "brand"].value_counts().head(N_PLATFORMS).index
    platforms = [f"plat_{b}" for b in top]
    for b, col in zip(top, platforms):
        df[col] = df.brand.eq(b).astype(int)
    df["platform"] = df.brand.where(df.brand.isin(top), "other")
    allc["platform"] = allc.COMMISSIONCIK.map(brand).where(
        allc.COMMISSIONCIK.map(brand).isin(top), "other")

    T = dsc.reindex(df.terms_acc.values).set_index(df.index)       # terms at the close
    B = dsc.reindex(df.first_acc.values).set_index(df.index)       # baseline: original C
    BI = inf.reindex(df.first_acc.values).set_index(df.index)
    covariates(df, T, B, BI, sig, isig)
    df = df.copy()                                  # defragment after many column inserts
    panel = panel_outcomes(df, ar, disc, B)
    panel.to_parquet(OUT_PANEL, index=False)

    df["in_window"] = (df.origin < OBS_END).astype(int)
    valid = df.duration.gt(0) & df.entry.lt(df.duration)
    df["valid"] = valid.astype(int)
    df["startup"] = df.age_years.le(5).astype(int)
    s = fu & df.in_window.eq(1)
    st = df[s & valid & df.startup.eq(1)]
    bad = s & ~valid
    print(f"\n=== Survival sample: funded issuers with origin before {OBS_END.date()} ===\n"
          f"  in window {int(s.sum()):,}; end on/before origin or before entry {int(bad.sum())} "
          f"(C-AR-funded {int((bad & df.funded_via.eq('c_ar')).sum())}); all ages "
          f"{int((s & valid).sum()):,}; startups (age <= 5) {len(st):,}")
    print("  startups: " + ", ".join(
        f"{k} {v:,}" for k, v in st.event_type.map(
            {0: "censored", 1: "dark", 2: "follow-on", 3: "early C-TR"}).value_counts().items())
        + f"; reporting exits (censored) {int(st.reporting_exit.sum()):,}; follow-on form: "
        + ", ".join(f"{k} {v:,}" for k, v in st.loc[st.event_type.eq(2), "followon_form"]
                    .value_counts().items()))
    same_name_ciks(df, sub, info)
    pl = platform_table(df, sub, allc, brand)
    (C.OUTPUT / "tables").mkdir(parents=True, exist_ok=True)
    pl.to_csv(C.OUTPUT / "tables" / "refresh_regcf_platforms.csv")
    print("\n=== Intermediaries: who files, and how often their startups go dark ===")
    print(pl.to_string())

    keep = (["status", "funded_via", "origin_source", "first_c_date", "origin", "entry_date",
             "end_date", "due_missed", "last_filing", "followon_date", "followon_form",
             "ctr_date", "ctr_early", "exchange_act", "reporting_exit", "event_type", "event",
             "duration", "entry", "in_window", "valid", "startup", "n_offerings",
             "n_amendments", "n_ar", "cu_any", "cu_after_close", "coissuer", "first_fy",
             "event_type_alt", "event_alt", "duration_alt",
             "security"] + SECURITY_DUMMIES
            + ["equity", "target", "raised", "raised_from_target", "log_raised",
               "log_raised_ratio", "log_target", "oversub", "fee_pct", "fee_missing",
               "platform"] + platforms
            + ["debtfin", "prior_regd", "team_size", "founder_signer", "age_years", "llc",
               "legal_other", "delaware"] + REGION_DUMMIES
            + ["prerev", "log_rev", "log_emp", "log_assets", "neg_income", "cash_share",
               "offer_year", "origin_year", "post_cap", "cohort_band", "rev_first",
               "emp_first", "rev_last", "emp_last", "has_report", "last_report_fy"])
    df[keep].reset_index().to_parquet(OUT, index=False)
    print(f"\nWrote {OUT.relative_to(C.ROOT)} ({len(df):,} issuers), {OUT_PANEL.name} "
          f"({len(panel):,} firm-years), {OUT_EDGAR.name} ({len(edgar):,} filings)")


if __name__ == "__main__":
    main()
