"""Reg CF closure labels, stage 0: does Wayback / RDAP evidence exist often enough to build on?

Frozen design: docs/CLOSURE_LABELS_STAGE0.md (read it first; this script implements it).
Draws 25 going-dark and 25 follow-on (alive) funded startups with an own-domain website,
makes one Wayback CDX query and one RDAP lookup per issuer (sequential, paced), and reports
aggregates only. Row-level files go to gitignored data/.

Run: uv run python src/refresh/regcf_closure_stage0.py            (draw + lookups + report)
     uv run python src/refresh/regcf_closure_stage0.py --draw-only (print the funnel and portal mix)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "regcf"
PANEL = ROOT / "data" / "processed" / "refresh_regcf.parquet"
OUT = ROOT / "data" / "processed" / "closure_stage0"
RESP = ROOT / "data" / "raw" / "closure_stage0"
DESIGN = ROOT / "docs" / "CLOSURE_LABELS_STAGE0.md"

SALT = "regcf-closure-stage0-2026-11-29"
N_PER_OUTCOME = 25
MIN_PER_GROUP = 3
WINDOW_DAYS = 365
UA = "regcf-closure-stage0/0.1 (research script)"
CDX_PAUSE, RDAP_PAUSE, TIMEOUT = 5.0, 1.5, 60
MAX_CDX_FAILURES = 5

PORTAL_GROUP = {"honeycomb": "debt", "mainvest": "debt",
                "wefunder": "large_equity", "opendeal": "large_equity", "startengine": "large_equity"}

# Registrable domains that are not the issuer's own site.
NOT_OWN = {
    # funding portals
    "wefunder.com", "republic.com", "republic.co", "startengine.com", "netcapital.com", "mainvest.com",
    "honeycombcredit.com", "seedinvest.com", "microventures.com", "truecrowd.com", "flashfunders.com",
    "nextseed.com", "localstake.com", "crowdfunder.com", "indiegogo.com", "kickstarter.com", "fundable.com",
    "angel.co", "wellfound.com", "crunchbase.com", "openfund.com", "dealmaker.tech", "picmii.com",
    # social and link pages
    "facebook.com", "fb.com", "instagram.com", "linkedin.com", "twitter.com", "x.com", "youtube.com",
    "youtu.be", "tiktok.com", "linktr.ee", "medium.com", "pinterest.com", "yelp.com",
    # site builders, hosting and marketplaces
    "google.com", "wixsite.com", "wix.com", "squarespace.com", "wordpress.com", "blogspot.com", "weebly.com",
    "godaddysites.com", "myshopify.com", "shopify.com", "webflow.io", "carrd.co", "github.io", "herokuapp.com",
    "etsy.com", "amazon.com", "apple.com", "notion.site", "bit.ly",
}
SECOND_LEVEL = {"co", "com", "org", "net", "ac", "gov", "edu"}
HOST_RE = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+$")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rank_key(cik: int) -> str:
    return hashlib.sha256(f"{SALT}:{cik}".encode()).hexdigest()


def registrable(url: str | float) -> str | None:
    if not isinstance(url, str):
        return None
    s = url.strip().lower()
    if not s or " " in s:
        return None
    if "://" not in s:
        s = "http://" + s
    host = (urllib.parse.urlsplit(s).hostname or "").strip(".")
    if host.startswith("www."):
        host = host[4:]
    if not HOST_RE.match(host):
        return None
    labels = host.split(".")
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in SECOND_LEVEL:
        dom = ".".join(labels[-3:])
    else:
        dom = ".".join(labels[-2:])
    return None if dom in NOT_OWN else dom


def read_tsv(name: str, cols: list[str]) -> pd.DataFrame:
    parts = []
    for f in sorted(RAW.glob("*_cf.zip")):
        z = zipfile.ZipFile(f)
        member = [m for m in z.namelist() if m.endswith(f"/{name}.tsv")]
        if member:
            text = z.read(member[0]).decode("utf-8", errors="replace")
            parts.append(pd.read_csv(io.StringIO(text), sep="\t", quoting=csv.QUOTE_NONE, dtype=str,
                                     keep_default_na=False, na_values=[""], usecols=cols))
    return pd.concat(parts, ignore_index=True)


def websites() -> pd.Series:
    sub = read_tsv("FORM_C_SUBMISSION", ["ACCESSION_NUMBER", "SUBMISSION_TYPE", "FILING_DATE", "CIK"])
    info = read_tsv("FORM_C_ISSUER_INFORMATION", ["ACCESSION_NUMBER", "ISSUERWEBSITE"])
    m = sub[sub.SUBMISSION_TYPE.eq("C")].merge(info, on="ACCESSION_NUMBER", how="inner")
    m = m[m.ISSUERWEBSITE.notna() & m.ISSUERWEBSITE.str.strip().ne("")]
    m["cik"] = pd.to_numeric(m.CIK, errors="coerce")
    m["filed"] = pd.to_datetime(m.FILING_DATE, errors="coerce", format="mixed")
    m = m.dropna(subset=["cik"]).sort_values(["cik", "filed", "ACCESSION_NUMBER"])
    first = m.groupby("cik").ISSUERWEBSITE.first()
    first.index = first.index.astype("int64")
    return first


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    groups = [g for g, c in counts.items() if c > 0]
    alloc = {g: min(MIN_PER_GROUP, counts[g]) for g in groups}
    rest = n - sum(alloc.values())
    total = sum(counts[g] for g in groups)
    quotas = {g: rest * counts[g] / total for g in groups}
    for g in groups:
        alloc[g] += int(quotas[g])
    left = n - sum(alloc.values())
    for g in sorted(groups, key=lambda g: quotas[g] - int(quotas[g]), reverse=True)[:left]:
        alloc[g] += 1
    return {g: min(alloc[g], counts[g]) for g in groups}


def draw() -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(PANEL)
    c = df[df.status.eq("funded") & df.in_window.eq(1) & df.valid.eq(1) & df.startup.eq(1)].copy()
    c = c[c.event_type.isin([1, 2])]
    c["outcome"] = c.event_type.map({1: "dark", 2: "alive"})
    c["event_date"] = pd.to_datetime(c.end_date)
    c["portal_group"] = c.platform.map(PORTAL_GROUP).fillna("other")
    site = websites()
    c["website_given"] = c.cik.isin(site.index)
    c["domain"] = c.cik.map(site).map(registrable)
    funnel = {o: {"cohort": int((c.outcome == o).sum()),
                  "website_given": int(((c.outcome == o) & c.website_given).sum()),
                  "own_domain": int(((c.outcome == o) & c.domain.notna()).sum())}
              for o in ("dark", "alive")}
    elig = c[c.domain.notna()].copy()
    elig["rank"] = elig.cik.map(rank_key)
    picks, seen = [], set()
    for o in ("dark", "alive"):
        e = elig[elig.outcome == o]
        alloc = allocate(e.portal_group.value_counts().to_dict(), N_PER_OUTCOME)
        for g, k in alloc.items():
            taken = 0
            for _, r in e[e.portal_group == g].sort_values("rank").iterrows():
                if taken == k:
                    break
                if r.domain in seen:
                    continue
                seen.add(r.domain)
                picks.append(r)
                taken += 1
    sample = pd.DataFrame(picks)[["cik", "outcome", "portal_group", "domain", "event_date"]].reset_index(drop=True)
    return sample, funnel


def get(url: str, pause: float) -> tuple[int, bytes, str]:
    """GET with up to three tries; returns (status, body, error). Status -1 on network failure."""
    err = ""
    for attempt in range(3):
        time.sleep(pause if attempt == 0 else 30 * attempt)
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return r.status, r.read(), ""
        except urllib.error.HTTPError as e:
            body = e.read() if hasattr(e, "read") else b""
            if e.code in (429, 500, 502, 503, 504):
                err = f"http {e.code}"
                continue
            return e.code, body, ""
        except Exception as e:  # noqa: BLE001  (timeouts, resets, DNS)
            err = type(e).__name__
    return -1, b"", err


def save(kind: str, key: str, body: bytes) -> str:
    RESP.mkdir(parents=True, exist_ok=True)
    h = sha256(body)
    (RESP / f"{kind}_{hashlib.sha256(key.encode()).hexdigest()[:16]}.bin").write_bytes(body)
    return h


def cdx(domain: str, start: pd.Timestamp) -> dict:
    q = urllib.parse.urlencode({"url": domain, "matchType": "domain", "output": "json",
                                "fl": "timestamp,statuscode", "collapse": "timestamp:6"})
    status, body, err = get(f"https://web.archive.org/cdx/search/cdx?{q}", CDX_PAUSE)
    out = {"cdx_status": status, "cdx_error": err, "cdx_sha256": save("cdx", domain, body) if body else ""}
    if status != 200:
        return out | {"months_ever": None, "months_in_window": None}
    rows = json.loads(body or b"[]")[1:]
    stamps = [pd.Timestamp(datetime.strptime(r[0][:8], "%Y%m%d")) for r in rows]
    end = start + pd.Timedelta(days=WINDOW_DAYS)
    return out | {"months_ever": len(stamps), "months_in_window": sum(start <= s <= end for s in stamps)}


def rdap(domain: str, start: pd.Timestamp) -> dict:
    status, body, err = get(f"https://rdap.org/domain/{domain}", RDAP_PAUSE)
    out = {"rdap_status": status, "rdap_error": err, "rdap_sha256": save("rdap", domain, body) if body else "",
           "rdap_events_in_window": 0, "rdap_registered_after_event": False}
    if status != 200:
        return out
    try:
        events = json.loads(body).get("events", [])
    except ValueError:
        return out | {"rdap_error": "bad json"}
    end = start + pd.Timedelta(days=WINDOW_DAYS)
    for e in events:
        d = pd.to_datetime(e.get("eventDate"), errors="coerce", utc=True)
        if pd.isna(d):
            continue
        d = d.tz_localize(None)
        if start <= d <= end:
            out["rdap_events_in_window"] += 1
        if e.get("eventAction") == "registration" and d > start:
            out["rdap_registered_after_event"] = True
    return out


def main() -> None:
    sample, funnel = draw()
    print("funnel:", json.dumps(funnel))
    print("sample portal mix:", sample.groupby(["outcome", "portal_group"]).size().to_dict())
    if "--draw-only" in sys.argv:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "script_sha256": sha256(Path(__file__).read_bytes()),
                "design_sha256": sha256(DESIGN.read_bytes()),
                "panel_sha256": sha256(PANEL.read_bytes()), "funnel": funnel, "n_sample": len(sample)}
    sample.to_parquet(OUT / "sample.parquet", index=False)
    rows = []
    for i, r in sample.iterrows():
        res = {"cik": r.cik} | cdx(r.domain, r.event_date) | rdap(r.domain, r.event_date)
        rows.append(res)
        print(f"{i + 1}/{len(sample)} cdx={res['cdx_status']} rdap={res['rdap_status']}", flush=True)
    res = sample.merge(pd.DataFrame(rows), on="cik")
    res["classifiable"] = res.months_in_window.fillna(0).gt(0) | res.rdap_events_in_window.gt(0)
    res.to_parquet(OUT / "results.parquet", index=False)

    fails = int(res.cdx_status.ne(200).sum())
    summary = {}
    for o, g in res.groupby("outcome"):
        summary[o] = {
            "n": len(g),
            "classifiable": int(g.classifiable.sum()),
            "classifiable_share": round(g.classifiable.mean(), 3),
            "capture_in_window": int(g.months_in_window.fillna(0).gt(0).sum()),
            "rdap_event_in_window": int(g.rdap_events_in_window.gt(0).sum()),
            "no_capture_ever": int(g.months_ever.fillna(0).eq(0).sum()),
            "cdx_failed": int(g.cdx_status.ne(200).sum()),
            "rdap_record_now": int(g.rdap_status.eq(200).sum()),
            "rdap_404": int(g.rdap_status.eq(404).sum()),
            "rdap_other": int((~g.rdap_status.isin([200, 404])).sum()),
            "registered_after_event": int(g.rdap_registered_after_event.sum()),
        }
    if fails > MAX_CDX_FAILURES:
        verdict = f"INCONCLUSIVE: {fails} CDX failures (> {MAX_CDX_FAILURES}); repeat once with the same sample"
    elif summary["dark"]["classifiable_share"] >= 0.5:
        verdict = "PASS: at least half of the dark issuers have a classifiable observation; stage 1 may be proposed"
    else:
        verdict = "KILL: fewer than half of the dark issuers have a classifiable observation; the line stops"
    manifest |= {"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "cdx_failures": fails, "summary": summary, "verdict": verdict}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(json.dumps(summary, indent=1))
    print(verdict)


if __name__ == "__main__":
    main()
