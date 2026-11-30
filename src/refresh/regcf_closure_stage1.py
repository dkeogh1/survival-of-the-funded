"""Reg CF closure labels, stage 1 (fetch): draw, homepage CDX, PRE/POST captures, RDAP, rule labels.

Frozen design: docs/CLOSURE_LABELS_STAGE1.md (read it first; this script implements its fetch half).
The model labelling, scoring and hand-audit half is regcf_closure_stage1_label.py.

Draws 400 going-dark and 200 follow-on (alive) funded startups with an own-domain website (stage 0's
cohort minus stage 0's issuers and domains), stratified by portal group x event period. Per issuer: one Wayback
CDX query for the homepage, one RDAP lookup, at most two homepage captures (PRE and POST, each with at most one
followed on-site redirect), and the deterministic signature label of each capture. Sequential and paced; the
run stops on throttling. Every response is cached under the gitignored data/raw/closure_stage1/, keyed by
request URL, so an interrupted or stopped run resumes where it stopped.

Run from the repo root, thread caps exported (AGENTS.md):
  uv run python src/refresh/regcf_closure_stage1.py --draw-only   # funnel, strata, allocation; no network
  uv run python src/refresh/regcf_closure_stage1.py --limit 10    # the first 10 issuers in draw order
  uv run python src/refresh/regcf_closure_stage1.py               # all 600: hours, so inside tmux
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import regcf_closure_stage0 as s0  # noqa: E402  (cohort rules and domain normalisation, as stage 0)
from regcf_build import brand_of  # noqa: E402  (intermediary brand, as the refresh panel)

ROOT = HERE.parents[1]
PANEL = ROOT / "data" / "processed" / "refresh_regcf.parquet"
STAGE0_SAMPLE = ROOT / "data" / "processed" / "closure_stage0" / "sample.parquet"
OUT = ROOT / "data" / "processed" / "closure_stage1"
RESP = ROOT / "data" / "raw" / "closure_stage1"
DESIGN = ROOT / "docs" / "CLOSURE_LABELS_STAGE1.md"

# ---------------------------------------------------------------- frozen constants (design: Sample)
SALT = "regcf-closure-stage1-2026-11-29"
N_SAMPLE = {"dark": 400, "alive": 200}
MIN_PER_CELL = 20
LAST_EARLY_YEAR = 2021                       # event year <= 2021 -> "to_2021", else "from_2022"
GROUPS = ("debt", "large_equity", "other")
PERIODS = ("to_2021", "from_2022")
OUTCOMES = ("dark", "alive")

# ---------------------------------------------------------------- frozen constants (design: Measurement)
POST_TARGET_DAYS, POST_MIN_DAYS, POST_MAX_DAYS = 365, 180, 540
REDIRECT_PREFERENCE_DAYS = 31                # a 3xx POST wins only when this much closer to the target
FOLLOW_MAX_DAYS = 31                         # a followed on-site redirect must land this close to its capture
DEAD_STATUSES = {"404", "410"}               # with any 5xx but 503: the page or server is gone
UA = "regcf-closure-stage1/0.1 (research script)"
ARCHIVE_PAUSE, RDAP_PAUSE, TIMEOUT = 5.0, 1.5, 60
MAX_BODY = 20_000_000                        # a truncated CDX listing would not parse
TRANSIENT = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER = 300                        # a longer Retry-After stops the run (it resumes from the cache)
MAX_CONSECUTIVE_429 = 3                      # this many 429 answers in a row stop the run
MAX_FAIL_STREAK = 5                          # this many requests in a row failing after their tries stop it
# A CDX 403 whose text says the site is blocked or excluded from the Wayback Machine (not a failure).
CDX_EXCLUDED = re.compile(r"blocked site|blocked by robots|excluded|robots\.txt|accesscontrolexception", re.I)
SHORT_TEXT = 2000                            # signatures fire in the title or on pages shorter than this
TINY_TEXT = 500                              # generic error phrases fire only on pages shorter than this
EMPTY_TEXT = 50

# Registrars, domain marketplaces and parking services: an off-domain redirect to one is error_or_empty.
REGISTRAR_PARKING = {
    "godaddy.com", "secureserver.net", "afternic.com", "sedo.com", "sedoparking.com", "dan.com",
    "hugedomains.com", "buydomains.com", "namecheap.com", "parkingcrew.net", "bodis.com", "above.com",
    "uniregistry.com", "undeveloped.com", "sav.com", "porkbun.com", "dynadot.com", "domainmarket.com",
    "brandbucket.com", "atom.com", "squadhelp.com", "efty.com", "epik.com", "networksolutions.com",
    "register.com", "hover.com", "name.com", "ionos.com", "1and1.com", "tucows.com", "enom.com",
    "domain.com", "namebright.com", "parklogic.com", "trafficz.com", "domainsponsor.com", "fabulous.com",
    "parked.com", "namesilo.com", "spaceship.com", "domains.google", "domainnameshop.com", "smartname.com",
    "voodoo.com", "skenzo.com", "rookmedia.net", "perfectdomain.com", "domcollect.com", "gname.com",
}

PARKED_SIGS = [
    r"\bthis domain (?:name )?(?:is|may be|might be|could be) for sale\b",
    r"\b(?:buy|purchase|get) this domain\b",
    r"\bdomain (?:name )?(?:is )?for sale\b",
    r"\bthis domain (?:name )?is available\b",
    r"\bis available for (?:sale|purchase|lease)\b",
    r"\bmake (?:an|us an) offer\b",
    r"\b(?:this|the) domain (?:name )?(?:has been|is) parked\b",
    r"\bthis web ?page is parked\b",
    r"\bparked (?:free|domain|page)\b",
    r"\bdomain parking\b",
    r"\bfuture home of something quite cool\b",
    r"\bhugedomains\b", r"\bdan\.com\b", r"\bsedo\b", r"\bafternic\b", r"\bparkingcrew\b", r"\bbodis\b",
    r"\bbuydomains\b", r"\bsquadhelp\b", r"\bbrandbucket\b",
    r"\brelated (?:searches|links)\b", r"\bsponsored (?:listings|links)\b",
    r"\b(?:this|the) domain (?:name )?(?:has )?expired\b",
]
ERROR_SIGS = [
    r"\baccount (?:has been )?suspended\b",
    r"\bwelcome to nginx\b", r"\bapache2? (?:ubuntu |debian )?default page\b", r"\bit works!",
    r"\bindex of /", r"\bdefault web ?site page\b", r"\btest page for the (?:apache|nginx)\b",
    r"\bno such app\b", r"\bthere isn.t a github pages site here\b",
    r"\b(?:store|shop) is (?:currently )?unavailable\b",
    r"\b(?:web)?site (?:is |has )?(?:expired|unavailable|disabled|not found)\b",
    r"\bisn.t connected to a website yet\b", r"\bdomain (?:is )?not (?:configured|connected)\b",
    r"\bhosting (?:account )?(?:has )?(?:expired|been suspended)\b",
    r"\berror establishing a database connection\b",
]
WEAK_ERROR_SIGS = [
    r"\b404\b", r"\bpage not found\b", r"\bnot found\b", r"\bbad gateway\b",
    r"\bservice (?:temporarily )?unavailable\b", r"\binternal server error\b", r"\b403\b.{0,10}\bforbidden\b",
]
CHALLENGE_SIGS = [
    r"attention required! \| cloudflare", r"\bjust a moment\.\.\.", r"\bchecking your browser\b",
    r"\benable javascript and cookies to continue\b", r"\bddos protection by\b",
]
_PARKED = [re.compile(p, re.I) for p in PARKED_SIGS]
_ERROR = [re.compile(p, re.I) for p in ERROR_SIGS]
_WEAK = [re.compile(p, re.I) for p in WEAK_ERROR_SIGS]
_CHALLENGE = [re.compile(p, re.I) for p in CHALLENGE_SIGS]


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rank_key(cik: int) -> str:
    return hashlib.sha256(f"{SALT}:{cik}".encode()).hexdigest()


def issuer_key(cik: int) -> str:
    """Opaque per-issuer id for request ids and audit rows (no CIK leaves the machine in a custom_id)."""
    return hashlib.sha256(f"{SALT}:key:{cik}".encode()).hexdigest()[:20]


# ================================================================= draw
def load_cohort() -> pd.DataFrame:
    """Stage 0's cohort: funded, in-window, valid startups that went dark (1) or raised again (2)."""
    df = pd.read_parquet(PANEL)
    c = df[df.status.eq("funded") & df.in_window.eq(1) & df.valid.eq(1) & df.startup.eq(1)
           & df.event_type.isin([1, 2])].copy()
    c["outcome"] = c.event_type.map({1: "dark", 2: "alive"})
    c["event_date"] = pd.to_datetime(c.end_date)
    return c[["cik", "outcome", "event_date", "platform"]].reset_index(drop=True)


def load_filings() -> pd.DataFrame:
    """Every Form C-family filing that gives a website: CIK, date, type, website, issuer and intermediary names."""
    sub = s0.read_tsv("FORM_C_SUBMISSION", ["ACCESSION_NUMBER", "SUBMISSION_TYPE", "FILING_DATE", "CIK"])
    info = s0.read_tsv("FORM_C_ISSUER_INFORMATION",
                       ["ACCESSION_NUMBER", "ISSUERWEBSITE", "NAMEOFISSUER", "COMPANYNAME"])
    m = sub.merge(info, on="ACCESSION_NUMBER", how="inner")
    m = m[m.ISSUERWEBSITE.notna() & m.ISSUERWEBSITE.str.strip().ne("")]
    m["cik"] = pd.to_numeric(m.CIK, errors="coerce")
    m = m.dropna(subset=["cik"])
    return pd.DataFrame({
        "cik": m.cik.astype("int64"), "filed": pd.to_datetime(m.FILING_DATE, errors="coerce", format="mixed"),
        "submission_type": m.SUBMISSION_TYPE, "accession": m.ACCESSION_NUMBER, "website": m.ISSUERWEBSITE,
        "issuer_name": m.NAMEOFISSUER, "intermediary": m.COMPANYNAME}).reset_index(drop=True)


def eligible_pool(cohort: pd.DataFrame, filings: pd.DataFrame, stage0_ciks: set[int],
                  stage0_domains: set[str] = frozenset()) -> tuple[pd.DataFrame, dict]:
    """The eligible issuers (own domain, not in stage 0 by CIK or domain, one issuer per domain) and the funnel.

    The website is the one on the issuer's earliest original Form C, as in stage 0. The anchor is the earliest
    filing of any Form C type by the same CIK whose website has the same registrable domain.
    """
    f = filings.sort_values(["cik", "filed", "accession"], na_position="last")
    firstc = f[f.submission_type.eq("C")].groupby("cik").first()
    c = cohort.copy()
    c["website_given"] = c.cik.isin(firstc.index)
    c["domain"] = c.cik.map(firstc.website).map(s0.registrable)
    c["issuer_name"] = c.cik.map(firstc.issuer_name)
    brand = c.cik.map(firstc.intermediary).map(lambda x: brand_of(x) if isinstance(x, str) else "unnamed")
    c["portal_group"] = c.platform.map(s0.PORTAL_GROUP).fillna("other")
    c["portal_cluster"] = c.platform.where(c.platform.ne("other"), "other:" + brand)
    c["period"] = np.where(c.event_date.dt.year <= LAST_EARLY_YEAR, PERIODS[0], PERIODS[1])
    c["rank"] = c.cik.map(rank_key)
    named = filings.assign(domain=filings.website.map(s0.registrable)).dropna(subset=["domain", "filed"])
    anchor = named.groupby(["cik", "domain"]).filed.min()
    c["anchor_date"] = pd.to_datetime([anchor.get((k, d), pd.NaT) if isinstance(d, str) else pd.NaT
                                       for k, d in zip(c.cik, c.domain, strict=True)])
    # descriptive only: the domain is named in a Form C by another CIK (a possible continuation under a new
    # entity, or a shared brand)
    ciks_per_domain = named.groupby("domain").cik.nunique()
    c["domain_other_cik"] = c.domain.map(ciks_per_domain).fillna(0).gt(1)
    own = c[c.domain.notna()]
    by_cik = own.cik.isin(stage0_ciks)
    by_domain = ~by_cik & own.domain.isin(stage0_domains)
    not0 = own[~by_cik & ~by_domain]
    pool = not0.sort_values("rank").drop_duplicates("domain", keep="first")
    shared = not0.groupby("domain").agg(n=("cik", "size"), k=("outcome", "nunique"))
    n_share, k_share = not0.domain.map(shared.n), not0.domain.map(shared.k)
    funnel = {o: {"cohort": int((c.outcome == o).sum()),
                  "website_given": int(((c.outcome == o) & c.website_given).sum()),
                  "own_domain": int((own.outcome == o).sum()),
                  "stage0_excluded": int(((own.outcome == o) & by_cik).sum()),
                  "stage0_domain_excluded": int(((own.outcome == o) & by_domain).sum()),
                  "in_shared_domain": int(((not0.outcome == o) & n_share.gt(1)).sum()),
                  "in_domain_shared_with_other_outcome": int(((not0.outcome == o) & k_share.gt(1)).sum()),
                  "shared_domain_dropped": int((not0.outcome == o).sum() - (pool.outcome == o).sum()),
                  "eligible": int((pool.outcome == o).sum()),
                  "eligible_domain_named_by_another_cik": int(((pool.outcome == o) & pool.domain_other_cik).sum())}
              for o in OUTCOMES}
    return pool.reset_index(drop=True), funnel


def allocate(counts: dict, n: int, minimum: int) -> dict:
    """Proportional allocation of n across cells, each cell at least `minimum` (or all it has).

    Cells whose proportional share falls below the floor (or above what they hold) are fixed first and the
    rest is re-shared in proportion; the last units go by largest remainder, ties by cell name.
    """
    cells = sorted(k for k, v in counts.items() if v > 0)
    if n >= sum(counts[k] for k in cells):
        return {k: counts[k] for k in cells}
    fixed: dict = {}
    while True:
        free = [k for k in cells if k not in fixed]
        n_free = n - sum(fixed.values())
        total = sum(counts[k] for k in free)
        quota = {k: n_free * counts[k] / total for k in free} if total else {}
        newly = {}
        for k in free:
            floor = min(minimum, counts[k])
            if quota[k] < floor:
                newly[k] = floor
            elif quota[k] > counts[k]:
                newly[k] = counts[k]
        if not newly:
            break
        fixed.update(newly)
    alloc = dict(fixed) | {k: int(quota[k]) for k in free}
    left = n - sum(alloc.values())
    for k in sorted(free, key=lambda k: (-(quota[k] - int(quota[k])), str(k)))[:left]:
        alloc[k] += 1
    assert all(alloc[k] <= counts[k] for k in cells) and sum(alloc.values()) == n, alloc
    return {k: alloc[k] for k in cells}


def draw_sample(pool: pd.DataFrame, n_by_outcome: dict = N_SAMPLE, minimum: int = MIN_PER_CELL
                ) -> tuple[pd.DataFrame, dict]:
    """Hash-ordered draw within portal group x period cells; returns the sample and the per-cell table."""
    picks, table = [], []
    for o in OUTCOMES:
        e = pool[pool.outcome == o]
        counts = {(g, p): int(((e.portal_group == g) & (e.period == p)).sum()) for g in GROUPS for p in PERIODS}
        alloc = allocate(counts, n_by_outcome[o], minimum)
        for (g, p), k in alloc.items():
            cell = e[(e.portal_group == g) & (e.period == p)].sort_values("rank").head(k)
            picks.append(cell.assign(pop_n=counts[(g, p)]))
        table += [{"outcome": o, "portal_group": g, "period": p, "eligible": counts[(g, p)],
                   "drawn": alloc.get((g, p), 0)} for g in GROUPS for p in PERIODS]
    sample = pd.concat(picks).sort_values("rank").reset_index(drop=True)
    sample["issuer_key"] = sample.cik.map(issuer_key)
    cols = ["cik", "issuer_key", "outcome", "portal_group", "portal_cluster", "period", "event_date",
            "anchor_date", "domain", "issuer_name", "pop_n", "rank", "domain_other_cik"]
    return sample[[c for c in cols if c in sample]], {"cells": table}


def draw() -> tuple[pd.DataFrame, dict]:
    s0_sample = pd.read_parquet(STAGE0_SAMPLE)
    stage0 = set(s0_sample.cik.astype("int64"))
    stage0_domains = set(s0_sample.domain.dropna())
    pool, funnel = eligible_pool(load_cohort(), load_filings(), stage0, stage0_domains)
    sample, cells = draw_sample(pool)
    return sample, {"funnel": funnel, **cells}


# ================================================================= homepage CDX and capture selection
def cdx_url(domain: str) -> str:
    """One query for the homepage. IA's canonical key drops the scheme and a leading www, so an exact match on
    '<domain>/' covers http/https and with/without www; parse_cdx keeps only those hosts as a guard."""
    q = urllib.parse.urlencode({"url": f"{domain}/", "matchType": "exact", "output": "json",
                                "fl": "timestamp,original,statuscode,mimetype,digest"})
    return f"https://web.archive.org/cdx/search/cdx?{q}"


def is_homepage(url: str, domain: str) -> bool:
    try:
        u = urllib.parse.urlsplit(url if "://" in url else "http://" + url)
    except ValueError:
        return False
    host = (u.hostname or "").lower().strip(".")
    return (u.scheme in ("http", "https") and host in (domain, "www." + domain)
            and u.path in ("", "/") and not u.query)


def capture_class(status: str, mime: str) -> str:
    """content (200 or a revisit), redirect (3xx), error (404, 410, or a 5xx other than 503: the page or its
    server is gone), blocked (403, 429, 503 and any other 4xx: the server refused the crawler or the request,
    which says nothing about whether the site is gone), or other (ignored)."""
    if status == "200" or (status == "-" and mime == "warc/revisit"):
        return "content"
    if status[:1] == "3":
        return "redirect"
    if status in DEAD_STATUSES or (status[:1] == "5" and status != "503"):
        return "error"
    if status[:1] in ("4", "5"):
        return "blocked"
    return "other"


def parse_cdx(body: bytes, domain: str) -> pd.DataFrame:
    """The homepage rows of a CDX JSON listing. Raises ValueError on anything that is not one."""
    cols = ["timestamp", "original", "statuscode", "mimetype", "digest", "when", "cls"]
    rows = json.loads(body or b"[]")
    if not isinstance(rows, list) or not all(isinstance(r, list) for r in rows):
        raise ValueError("not a CDX JSON listing")
    if len(rows) < 2:                                # no captures: typed, so the date code runs on it
        return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c == "when" else object) for c in cols})
    if not set(cols[:5]) <= set(rows[0]) or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("unexpected CDX columns")
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df = df[df.original.map(lambda u: is_homepage(u, domain))].copy()
    df["when"] = pd.to_datetime(df.timestamp.str.ljust(14, "0").str[:14], format="%Y%m%d%H%M%S", errors="coerce")
    df["cls"] = [capture_class(s, m) for s, m in zip(df.statuscode, df.mimetype, strict=True)]
    return df.dropna(subset=["when"]).sort_values(["when", "original"]).reset_index(drop=True)[cols]


def calendar_months(caps: pd.DataFrame, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> int:
    """Distinct calendar months with a homepage capture, optionally within [start, end] by date."""
    w = caps.when
    if start is not None:
        w = w[w.dt.normalize() >= start]
    if end is not None:
        w = w[w.dt.normalize() <= end]
    return int(w.dt.to_period("M").nunique())


def pre_cutoff(event: pd.Timestamp, anchor, registration) -> tuple[pd.Timestamp, bool]:
    """PRE is dated before this: the event date, or the current registration date when the domain was
    registered after the anchor (turnover) and before the event, so PRE is the issuer's site and not a later
    registrant's. Returns the cutoff and whether the registration set it."""
    if pd.isna(anchor) or pd.isna(registration):
        return event, False
    r = pd.Timestamp(registration).normalize()
    if r > pd.Timestamp(anchor).normalize() and r < event:
        return r, True
    return event, False


def select_pre(caps: pd.DataFrame, cutoff: pd.Timestamp) -> pd.Series | None:
    """The latest content (200 or revisit) homepage capture dated before the cutoff; without one, the latest
    redirect capture before it (a homepage that always redirects to a page on the same site is followed)."""
    before = caps[caps.when < cutoff]
    c = before[before.cls == "content"]
    if c.empty:
        c = before[before.cls == "redirect"]
    return None if c.empty else c.iloc[-1]


def post_window(event: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    return (event + pd.Timedelta(days=POST_MIN_DAYS), event + pd.Timedelta(days=POST_TARGET_DAYS),
            event + pd.Timedelta(days=POST_MAX_DAYS))


def select_post(caps: pd.DataFrame, event: pd.Timestamp) -> pd.Series | None:
    """The homepage capture closest to event + 365 d within [event + 180 d, event + 540 d] (dates inclusive).

    1. Content captures and persistent error captures come first. An error capture (404, 410, a 5xx other
       than 503) counts only when no content capture follows it inside the window: a transient outage
       archived next to working pages says nothing about closure.
    2. A redirect (3xx) capture is chosen instead only when none of those is in the window or it is more than
       REDIRECT_PREFERENCE_DAYS closer to the target: a live site's http->https or www redirect is captured
       next to its 200, so a lone redirect far from any 200 is the informative one.
    3. A blocked capture (403, 429, 503, another 4xx) is chosen only when the window holds nothing else; it
       leaves the issuer unresolved, with the reason recorded.
    Ties go to the earlier capture.
    """
    lo, target, hi = post_window(event)
    day = caps.when.dt.normalize()
    w = caps[(day >= lo) & (day <= hi)].copy()
    if w.empty:
        return None
    last_content = w.when[w.cls == "content"].max()
    persistent = (w.cls == "error") & ~(w.when < last_content) if not pd.isna(last_content) else w.cls == "error"
    w["dist"] = (w.when - target).abs()
    w["persistent"] = persistent
    w = w.sort_values(["dist", "when"])
    n = w[(w.cls == "content") | w.persistent]
    r = w[w.cls == "redirect"]
    b = w[w.cls == "blocked"]
    if not n.empty:
        if not r.empty and r.dist.iloc[0] + pd.Timedelta(days=REDIRECT_PREFERENCE_DAYS) < n.dist.iloc[0]:
            return r.iloc[0]
        return n.iloc[0]
    if not r.empty:
        return r.iloc[0]
    return None if b.empty else b.iloc[0]


def capture_url(ts: str, original: str) -> str:
    """The raw archived response (id_ mode: no Wayback banner or link rewriting)."""
    return f"https://web.archive.org/web/{ts}id_/{original}"


def view_url(ts: str, original: str) -> str:
    """The same capture for a person in a browser."""
    return f"https://web.archive.org/web/{ts}/{original}"


# ================================================================= registrable domains, redirects, RDAP
def reg_domain(url: str | None) -> str | None:
    """Registrable domain of any URL (stage 0's rule, without its not-own-site list)."""
    if not isinstance(url, str) or not url.strip():
        return None
    s = url.strip().lower()
    if "://" not in s:
        s = "http://" + s
    try:
        host = (urllib.parse.urlsplit(s).hostname or "").strip(".")
    except ValueError:
        return None
    labels = host.split(".")
    if len(labels) < 2:
        return host or None
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in s0.SECOND_LEVEL:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


_WB_LOC = re.compile(r"^(?:https?://web\.archive\.org)?/web/(\d{1,14})(?:[a-z]{2}_)?/(.+)$", re.I)


def redirect_target(location: str | None, base: str) -> str | None:
    """The site's redirect target from a Location header, unwrapping Wayback's rewriting."""
    if not location:
        return None
    m = _WB_LOC.match(location.strip())
    target = m.group(2) if m else urllib.parse.urljoin(base, location.strip())
    if "://" not in target:
        target = "http://" + target
    return target


def wayback_location(location: str | None) -> str | None:
    """Absolute Wayback URL of a Wayback-internal redirect, else None."""
    if not location:
        return None
    m = _WB_LOC.match(location.strip())
    if not m:
        return None
    return location if location.startswith("http") else "https://web.archive.org" + location


def parse_rdap(body: bytes) -> dict:
    out = {"registration": pd.NaT, "expiration": pd.NaT, "last_changed": pd.NaT}
    try:
        events = json.loads(body).get("events", [])
    except (ValueError, AttributeError):
        return out
    names = {"registration": "registration", "expiration": "expiration", "last changed": "last_changed"}
    for e in events:
        k = names.get(str(e.get("eventAction", "")).lower())
        d = pd.to_datetime(e.get("eventDate"), errors="coerce", utc=True)
        if k and not pd.isna(d) and pd.isna(out[k]):
            out[k] = d.tz_localize(None)
    return out


def turnover_flags(anchor, registration, event: pd.Timestamp, post_when) -> dict:
    """Domain turnover, anchored at the first Form C that named the domain.

    turnover: the current registration is dated after the anchor (a possible new registrant). Unknown when
    either date is missing, which is not evidence of continuity (auction transfers keep the creation date).
    turnover_applies: the re-registration came no later than the POST capture (or, with no POST capture, the
    end of the POST window), so the POST capture is presumed not to be the issuer's.
    """
    if pd.isna(anchor) or pd.isna(registration):
        return {"turnover": None, "turnover_applies": False}
    t = bool(pd.Timestamp(registration).normalize() > pd.Timestamp(anchor).normalize())
    limit = post_when if post_when is not None and not pd.isna(post_when) else post_window(event)[2]
    return {"turnover": t, "turnover_applies": bool(t and pd.Timestamp(registration).normalize()
                                                    <= pd.Timestamp(limit).normalize())}


# ================================================================= page text and the signature labeller
class _Page(HTMLParser):
    SKIP = {"script", "style", "noscript", "template", "svg"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title, self.text, self.scripts = [], [], []
        self.description = ""
        self.refresh = ""
        self.n_scripts = 0
        self._skip: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        a = {k.lower(): (v or "") for k, v in attrs}
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            name = (a.get("name") or a.get("property") or "").lower()
            if name in ("description", "og:description") and not self.description:
                self.description = a.get("content", "")
            if a.get("http-equiv", "").lower() == "refresh":
                self.refresh = a.get("content", "")
        elif tag in self.SKIP:
            self.n_scripts += tag == "script"
            self._skip.append(tag)

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif self._skip and tag == self._skip[-1]:
            self._skip.pop()

    def handle_data(self, data):
        if self._in_title:
            self.title.append(data)
        elif self._skip:
            if self._skip[-1] == "script" and sum(map(len, self.scripts)) < 50_000:
                self.scripts.append(data)
        else:
            self.text.append(data)


def _squash(parts) -> str:
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def decode(body: bytes, content_type: str = "") -> str:
    if body[:2] == b"\x1f\x8b":
        try:
            body = gzip.decompress(body)
        except OSError:
            pass
    m = re.search(r"charset=([\w-]+)", content_type or "", re.I) or \
        re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", body[:4096], re.I)
    enc = m.group(1) if m else "utf-8"
    enc = enc.decode() if isinstance(enc, bytes) else enc
    try:
        return body.decode(enc, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


_REFRESH_URL = re.compile(r"url\s*=\s*['\"]?([^'\";\s]+)", re.I)
_JS_REDIRECT = [re.compile(r"(?:window|document|top|self)\.location(?:\.href)?\s*=\s*['\"]([^'\"]+)['\"]", re.I),
                re.compile(r"\blocation\.(?:replace|assign)\(\s*['\"]([^'\"]+)['\"]", re.I)]


def page_info(body: bytes, content_type: str = "") -> dict:
    """Title, meta description, visible text and any meta-refresh or script redirect of an HTML body."""
    p = _Page()
    try:
        p.feed(decode(body, content_type))
        p.close()
    except Exception:  # noqa: BLE001  (malformed markup: keep what was parsed)
        pass
    m = _REFRESH_URL.search(p.refresh)
    js = None
    script = " ".join(p.scripts)
    for rx in _JS_REDIRECT:
        hit = rx.search(script)
        if hit:
            js = hit.group(1)
            break
    return {"title": _squash(p.title), "description": _squash([p.description]), "text": _squash(p.text),
            "n_scripts": p.n_scripts, "refresh_to": m.group(1) if m else None, "js_to": js, "bytes": len(body)}


@dataclass
class Fetched:
    """One capture as fetched: HTTP status, Location target, body and where it is cached."""
    status: int
    body: bytes = b""
    content_type: str = ""
    redirect_to: str | None = None
    error: str = ""
    sha256: str = ""
    cache_key: str = ""
    hops: int = 0
    memento: str = ""            # the Memento-Datetime header: when the served capture was archived
    url: str = ""                # the URL last requested (after any Wayback-internal hops)


@dataclass
class RuleLabel:
    label: str          # operating labels are the model's; the rules give parked_or_for_sale,
    why: str            # error_or_empty, content (a readable page with no signature) or unresolved
    info: dict = field(default_factory=dict)


def _hits(patterns, *texts) -> str | None:
    for rx in patterns:
        for t in texts:
            if t and rx.search(t):
                return rx.pattern
    return None


def rule_label(cap_cls: str | None, cdx_status: str | None, f: Fetched | None, domain: str,
               original: str = "") -> RuleLabel:
    """The deterministic signature labeller (design: Labels, labeller a)."""
    if cap_cls is None:
        return RuleLabel("unresolved", "no_capture")
    if cap_cls == "error":
        return RuleLabel("error_or_empty", f"http_{cdx_status}")
    if cap_cls == "blocked":
        return RuleLabel("unresolved", f"blocked_http_{cdx_status}")
    if f is None or f.error or f.status == -1:
        return RuleLabel("unresolved", "fetch_failed")
    if cap_cls == "redirect" or 300 <= f.status < 400:
        target = f.redirect_to
        if not target:
            return RuleLabel("unresolved", "redirect_unknown")
        td = reg_domain(target)
        if td == domain:
            return RuleLabel("unresolved", "redirect_onsite", {"target": td})
        if td in REGISTRAR_PARKING:
            return RuleLabel("error_or_empty", "redirect_parking", {"target": td})
        return RuleLabel("unresolved", "redirect_offdomain", {"target": td})
    if f.status != 200:
        return RuleLabel("unresolved", f"fetch_http_{f.status}")
    info = page_info(f.body, f.content_type)
    title, text = info["title"], info["text"]
    short = text if len(text) < SHORT_TEXT else ""
    if _hits(_CHALLENGE, title, short):
        return RuleLabel("unresolved", "bot_challenge", info)
    if sig := _hits(_PARKED, title, short):
        return RuleLabel("parked_or_for_sale", sig, info)
    if sig := _hits(_ERROR, title, short):
        return RuleLabel("error_or_empty", sig, info)
    if len(text) < TINY_TEXT and (sig := _hits(_WEAK, title, text)):
        return RuleLabel("error_or_empty", sig, info)
    if len(text) < 200:
        to = info["refresh_to"] or info["js_to"]
        if to:
            td = reg_domain(urllib.parse.urljoin(original or f"http://{domain}/", to))
            if td in REGISTRAR_PARKING:
                return RuleLabel("error_or_empty", "redirect_parking", info | {"target": td})
            if td and td != domain:
                return RuleLabel("unresolved", "redirect_offdomain", info | {"target": td})
    if len(text) < EMPTY_TEXT:
        if not title and info["n_scripts"] == 0:
            return RuleLabel("error_or_empty", "empty", info)
        return RuleLabel("unresolved", "unreadable", info)
    return RuleLabel("content", "no_signature", info)


# ================================================================= polite cached client
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def urllib_transport(url: str, follow: bool) -> tuple[int, dict, bytes]:
    """GET; returns (status, lower-cased headers, body). Raises on network errors."""
    opener = urllib.request.build_opener() if follow else urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with opener.open(req, timeout=TIMEOUT) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read(MAX_BODY)
    except urllib.error.HTTPError as e:
        body = e.read(MAX_BODY) if hasattr(e, "read") else b""
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, body


class Throttled(RuntimeError):
    """The archive or RDAP service is refusing or failing requests: stop the run (it resumes from the cache)."""


def retry_after_seconds(value: str | None) -> float | None:
    """A Retry-After header in seconds (delta-seconds or an HTTP date), or None."""
    if not value:
        return None
    v = value.strip()
    if v.isdigit():
        return float(v)
    try:
        when = parsedate_to_datetime(v)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


class Client:
    """Sequential GETs with per-host pacing, three tries with backoff, and an on-disk cache keyed by URL.

    A cached response is reused unless it was a network failure or a transient status (429, 5xx), or was
    marked failed after a look at its body (mark_failed), so a resumed run repeats only what failed.
    Throttling stops the run instead of pressing on: a Retry-After over MAX_RETRY_AFTER, MAX_CONSECUTIVE_429
    429 answers in a row, or MAX_FAIL_STREAK requests in a row that still fail after their tries.
    """

    def __init__(self, cache_dir: Path, transport: Callable = urllib_transport,
                 sleep: Callable = time.sleep, clock: Callable = time.monotonic) -> None:
        self.cache_dir, self.transport, self.sleep, self.clock = cache_dir, transport, sleep, clock
        self.last: dict[str, float] = {}
        self.n_network = 0
        self.streak_429 = 0
        self.fail_streak = 0

    def _paths(self, kind: str, url: str) -> tuple[Path, Path, str]:
        key = hashlib.sha256(url.encode()).hexdigest()[:32]
        d = self.cache_dir / kind
        return d / f"{key}.json", d / f"{key}.bin", key

    def body_path(self, kind: str, key: str) -> Path:
        return self.cache_dir / kind / f"{key}.bin"

    def _wait(self, host: str, pause: float) -> None:
        if host in self.last:
            gap = pause - (self.clock() - self.last[host])
            if gap > 0:
                self.sleep(gap)

    def _backoff(self, headers: dict, attempt: int, url: str) -> float:
        ra = retry_after_seconds(headers.get("retry-after"))
        if ra is None:
            return 30.0 * attempt
        if ra > MAX_RETRY_AFTER:
            raise Throttled(f"Retry-After {ra:.0f} s from {urllib.parse.urlsplit(url).hostname}")
        return ra

    def get(self, kind: str, url: str, pause: float, follow: bool = True) -> Fetched:
        meta_p, body_p, key = self._paths(kind, url)
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            if meta["status"] != -1 and (meta["status"] not in TRANSIENT or meta.get("archived_status")):
                body = body_p.read_bytes() if body_p.exists() else b""
                return Fetched(meta["status"], body, meta.get("content_type", ""), meta.get("location"),
                               meta.get("error", ""), meta.get("sha256", ""), key,
                               memento=meta.get("memento_datetime", ""), url=url)
        host = urllib.parse.urlsplit(url).hostname or ""
        status, headers, body, err = -1, {}, b"", ""
        archived = False
        for attempt in range(3):
            if attempt:
                self.sleep(self._backoff(headers, attempt, url))
            self._wait(host, pause)
            try:
                status, headers, body = self.transport(url, follow)
                err = ""
            except Exception as e:  # noqa: BLE001  (timeouts, resets, DNS)
                status, headers, body, err = -1, {}, b"", type(e).__name__
            self.last[host] = self.clock()
            self.n_network += 1
            # A Wayback replay carries the capture's own archived status with a Memento-Datetime header: a site
            # that answered 429 or 503 when it was crawled replays that status forever. That is the capture's
            # content (the design's "blocked"), not the archive throttling us (post-freeze fix, 2026-11-30).
            archived = status in TRANSIENT and bool(headers.get("memento-datetime"))
            self.streak_429 = self.streak_429 + 1 if status == 429 and not archived else 0
            if self.streak_429 >= MAX_CONSECUTIVE_429:
                raise Throttled(f"{self.streak_429} answers of 429 in a row from {host}")
            if status != -1 and (status not in TRANSIENT or archived):
                break
            err = err or f"http {status}"
        failed = status == -1 or (status in TRANSIENT and not archived)
        if status in TRANSIENT and not archived:
            err = err or f"http {status}"
        elif archived:
            err = ""
        meta_p.parent.mkdir(parents=True, exist_ok=True)
        if body:
            body_p.write_bytes(body)
        meta = {"url": url, "status": status, "location": headers.get("location"),
                "content_type": headers.get("content-type", ""),
                "memento_datetime": headers.get("memento-datetime", ""), "archived_status": archived,
                "sha256": sha256(body) if body else "",
                "bytes": len(body), "error": err, "fetched_utc": datetime.now(timezone.utc).isoformat()}
        meta_p.write_text(json.dumps(meta))
        self.fail_streak = self.fail_streak + 1 if failed else 0
        if self.fail_streak >= MAX_FAIL_STREAK:
            raise Throttled(f"{self.fail_streak} requests in a row failed after three tries (last: {host}, {err})")
        return Fetched(status, body, meta["content_type"], meta["location"], err, meta["sha256"], key,
                       memento=meta["memento_datetime"], url=url)

    def mark_failed(self, kind: str, url: str, reason: str) -> None:
        """Record a cached response as failed after a look at its body (a CDX listing that does not parse,
        an unexpected status), so a resumed run fetches it again."""
        meta_p, _, _ = self._paths(kind, url)
        if meta_p.exists():
            meta = json.loads(meta_p.read_text())
            meta.update(status=-1, http_status=meta.get("status"), error=reason)
            meta_p.write_text(json.dumps(meta))


def _wb_parts(url: str | None) -> tuple[str, str] | None:
    """(timestamp, archived URL) of a Wayback URL, else None."""
    m = _WB_LOC.match((url or "").strip())
    return (m.group(1), m.group(2)) if m else None


def _page_key(url: str) -> tuple[str, str, str]:
    """A URL without its scheme, a leading www or a trailing slash, for same-page comparisons."""
    u = urllib.parse.urlsplit(url if "://" in url else "http://" + url)
    host = (u.hostname or "").lower().removeprefix("www.")
    return host, u.path.rstrip("/"), u.query


def capture_datetime(f: Fetched, requested_ts: str) -> pd.Timestamp | None:
    """When the served capture was archived: the Memento-Datetime header, else the timestamp of the last
    Wayback URL requested, else the requested timestamp."""
    if f.memento:
        try:
            t = pd.Timestamp(parsedate_to_datetime(f.memento))
            return t.tz_convert(None) if t.tzinfo is not None else t
        except (TypeError, ValueError, IndexError):
            pass
    parts = _wb_parts(f.url)
    ts = parts[0] if parts else requested_ts
    return pd.to_datetime(ts.ljust(14, "0")[:14], format="%Y%m%d%H%M%S", errors="coerce")


def _get_with_hops(client: Client, url: str, original: str, max_hops: int = 2) -> Fetched:
    """GET a raw capture, following Wayback-internal redirects (a nearby timestamp of the same page) at most
    max_hops times. A 3xx to another page is the archived site's own redirect and is returned as is."""
    f = client.get("capture", url, ARCHIVE_PAUSE, follow=False)
    hops = 0
    while 300 <= f.status < 400 and hops < max_hops:
        nxt = wayback_location(f.redirect_to)          # still the raw Location header here
        parts = _wb_parts(nxt)
        if not nxt or not parts or _page_key(parts[1]) != _page_key(original):
            break
        f = client.get("capture", nxt, ARCHIVE_PAUSE, follow=False)
        hops += 1
    f.hops = hops
    return f


def fetch_capture(client: Client, cap: pd.Series) -> Fetched:
    """One raw capture. A Wayback-internal redirect of a content capture (to a nearby timestamp of the same
    URL) is followed, at most twice; a captured site redirect (CDX 3xx) is recorded, never followed here."""
    url = capture_url(cap.timestamp, cap.original)
    if cap.cls == "content":
        f = _get_with_hops(client, url, cap.original)
    else:
        f = client.get("capture", url, ARCHIVE_PAUSE, follow=False)
    if 300 <= f.status < 400:
        f.redirect_to = redirect_target(f.redirect_to, cap.original)
    # Wayback could not replay the capture as archived (robots block, missing record, redirect loop, an
    # interstitial page): a fetch failure, so its own error page never reaches a labeller
    if not f.error and f.status != -1 and (
            (cap.cls == "content" and f.status != 200)
            or (cap.cls == "redirect" and not 300 <= f.status < 400)):
        f.error = f"wayback_http_{f.status}"
    return f


def follow_onsite(client: Client, cap: pd.Series, target: str, domain: str,
                  before: pd.Timestamp | None = None) -> Fetched | None:
    """A redirect capture whose target is on the issuer's own domain (a homepage that always sends visitors
    to /home, /en/ or /shop), followed once through the Wayback Machine at the capture's timestamp.

    Accepted only when it ends in a 200 archived within FOLLOW_MAX_DAYS of the redirect capture (and, for
    PRE, before its cutoff). Wayback-internal hops to the target's nearest timestamp are followed at most
    twice; the target's own redirect is not followed. Returns the followed capture, or None.
    """
    if reg_domain(target) != domain:
        return None
    g = _get_with_hops(client, capture_url(cap.timestamp, target), target)
    if g.error or g.status != 200:
        return None
    when = capture_datetime(g, cap.timestamp)
    if when is None or pd.isna(when) or abs(when - cap.when) > pd.Timedelta(days=FOLLOW_MAX_DAYS):
        return None
    if before is not None and when.normalize() >= before:
        return None
    return g


CDX_OUTCOMES = ("ok", "excluded", "failed")


def classify_cdx(r: Fetched, domain: str) -> tuple[str, pd.DataFrame | None, str]:
    """ok (a listing that parses), excluded (a 403 saying the site is blocked or excluded from the Wayback
    Machine: informative, so not a lookup failure) or failed (network error, 5xx, 429, a listing that does
    not parse, any other status). Returns the outcome, the homepage captures and an error note."""
    if r.status == 200:
        try:
            return "ok", parse_cdx(r.body, domain), ""
        except (ValueError, TypeError, KeyError):
            return "failed", None, "unparsed"
    if r.status == 403 and CDX_EXCLUDED.search(decode(r.body[:20_000])):
        return "excluded", None, "excluded"
    return "failed", None, r.error or f"http {r.status}"


# ================================================================= per-issuer measurement
def measure(client: Client, row: pd.Series) -> dict:
    ev = pd.Timestamp(row.event_date)
    lo, _, hi = post_window(ev)
    out: dict = {"cik": int(row.cik)}
    url = cdx_url(row.domain)
    r = client.get("cdx", url, ARCHIVE_PAUSE)
    cdx_outcome, caps, note = classify_cdx(r, row.domain)
    if cdx_outcome == "failed" and r.status != -1 and r.status not in TRANSIENT:
        client.mark_failed("cdx", url, note)           # cached as final by status alone: retry on resume
    out |= {"cdx_status": r.status, "cdx_outcome": cdx_outcome, "cdx_error": note, "cdx_sha256": r.sha256}
    if caps is not None:
        out |= {"n_captures": len(caps), "n_www_captures": int(caps.original.str.contains("://www.").sum()),
                "months_ever": calendar_months(caps),
                "months_event_year": calendar_months(caps, ev, ev + pd.Timedelta(days=365)),
                "months_post_window": calendar_months(caps, lo, hi)}
    # RDAP before the captures: a registration after the anchor moves PRE's cutoff before it
    rd = client.get("rdap", f"https://rdap.org/domain/{row.domain}", RDAP_PAUSE, follow=True)
    reg = parse_rdap(rd.body) if rd.status == 200 else parse_rdap(b"{}")
    out |= {"rdap_status": rd.status, "rdap_error": rd.error, "rdap_sha256": rd.sha256,
            "rdap_registration": reg["registration"], "rdap_expiration": reg["expiration"],
            "rdap_last_changed": reg["last_changed"]}
    cutoff, capped = pre_cutoff(ev, row.anchor_date, reg["registration"])
    out |= {"pre_cutoff": cutoff, "pre_cut_at_registration": capped}
    pre = select_pre(caps, cutoff) if caps is not None else None
    post = select_post(caps, ev) if caps is not None else None
    for tag, cap in (("pre", pre), ("post", post)):
        if cap is None:
            why = "no_capture" if caps is not None else f"cdx_{cdx_outcome}"
            out |= {f"{tag}_ts": None, f"{tag}_rule": "unresolved", f"{tag}_rule_why": why, f"{tag}_body": False}
            continue
        f = fetch_capture(client, cap)
        followed = None
        if cap.cls == "redirect" and not f.error and 300 <= f.status < 400 and f.redirect_to:
            followed = follow_onsite(client, cap, f.redirect_to, row.domain, cutoff if tag == "pre" else None)
        if followed is not None:                       # the labellers read the page the homepage sent to
            lab = rule_label("content", "200", followed, row.domain, f.redirect_to)
            g = followed
        else:
            lab = rule_label(cap.cls, cap.statuscode, f, row.domain, cap.original)
            g = f
        out |= {f"{tag}_ts": cap.timestamp, f"{tag}_when": cap.when, f"{tag}_original": cap.original,
                f"{tag}_cdx_status": cap.statuscode, f"{tag}_cls": cap.cls, f"{tag}_http": g.status,
                f"{tag}_redirect_to": f.redirect_to, f"{tag}_followed": followed is not None,
                f"{tag}_content_type": g.content_type, f"{tag}_sha256": g.sha256, f"{tag}_cache_key": g.cache_key,
                f"{tag}_fetch_error": g.error, f"{tag}_hops": f.hops, f"{tag}_rule": lab.label,
                f"{tag}_rule_why": lab.why, f"{tag}_text_chars": len(lab.info.get("text", "")),
                # a 200 body the labellers read (a content capture, or a followed on-site redirect)
                f"{tag}_body": bool(not g.error and g.status == 200 and (cap.cls == "content" or followed is not None))}
    out |= turnover_flags(row.anchor_date, reg["registration"], ev, out.get("post_when"))
    out["pre_after_registration"] = bool(out["turnover"] and pre is not None
                                         and pre.when.normalize() >= reg["registration"].normalize())
    return out


def _print_draw(sample: pd.DataFrame, meta: dict) -> None:
    print("funnel:")
    for o, f in meta["funnel"].items():
        print(f"  {o:5s} " + "  ".join(f"{k}={v}" for k, v in f.items()))
    print("strata (eligible -> drawn):")
    for c in meta["cells"]:
        print(f"  {c['outcome']:5s} {c['portal_group']:12s} {c['period']:9s} {c['eligible']:5d} -> {c['drawn']:3d}")
    print("sample:", sample.groupby("outcome").size().to_dict(), "| distinct domains:", sample.domain.nunique(),
          "| portal clusters:", sample.portal_cluster.nunique(),
          "| missing anchor:", int(sample.anchor_date.isna().sum()))
    print("portal clusters by outcome:", sample.groupby("outcome").portal_cluster.nunique().to_dict())
    if "domain_other_cik" in sample:
        print("drawn issuers whose domain another CIK names in a Form C:",
              sample[sample.domain_other_cik].groupby("outcome").size().to_dict())
    today = pd.Timestamp.now().normalize()
    late = sample[sample.event_date + pd.Timedelta(days=POST_MAX_DAYS) > today]
    print(f"POST window ends after {today:%Y-%m-%d}:", late.groupby("outcome").size().to_dict(),
          "| latest event:", f"{sample.event_date.max():%Y-%m-%d}")


def _summary(res: pd.DataFrame) -> dict:
    out = {}
    for o, g in res.groupby("outcome"):
        out[o] = {"n": len(g), "cdx": g.cdx_outcome.value_counts().to_dict(),
                  "pre_found": int(g.pre_ts.notna().sum()), "post_found": int(g.post_ts.notna().sum()),
                  "post_cls": g.get("post_cls", pd.Series(dtype=object)).value_counts().to_dict(),
                  "post_followed": int(g.get("post_followed", pd.Series(False)).fillna(False).astype(bool).sum()),
                  "post_rule": g.post_rule.value_counts().to_dict(),
                  "post_rule_why_unresolved": g[g.post_rule.eq("unresolved")].post_rule_why.value_counts().to_dict(),
                  "turnover": int(g.turnover.eq(True).sum()), "turnover_applies": int(g.turnover_applies.sum()),
                  "pre_cut_at_registration": int(g.pre_cut_at_registration.sum()),
                  "rdap_record_now": int(g.rdap_status.eq(200).sum()),
                  "www_rows_seen": int(g.get("n_www_captures", pd.Series(0)).fillna(0).gt(0).sum())}
    return out


RESUME = ("export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && "
          "uv run python src/refresh/regcf_closure_stage1.py")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draw-only", action="store_true", help="print the funnel and strata; no network")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N issuers in draw order")
    args = ap.parse_args(argv)

    sample, meta = draw()
    _print_draw(sample, meta)
    if args.draw_only:
        return
    if not DESIGN.exists():
        sys.exit(f"frozen design missing: {DESIGN}")
    OUT.mkdir(parents=True, exist_ok=True)
    sp = OUT / "sample.parquet"
    if sp.exists():
        old = pd.read_parquet(sp)
        if old.cik.tolist() != sample.cik.tolist():
            sys.exit("the redraw differs from the saved sample.parquet: inputs changed; stop and investigate")
    else:
        sample.to_parquet(sp, index=False)
        (OUT / "draw.json").write_text(json.dumps(meta, indent=1))
    mp = OUT / "manifest.json"
    manifest = json.loads(mp.read_text()) if mp.exists() else {"runs": []}
    run = {"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "script_sha256": sha256(Path(__file__).read_bytes()), "design_sha256": sha256(DESIGN.read_bytes()),
           "panel_sha256": sha256(PANEL.read_bytes()), "limit": args.limit}
    if manifest["runs"] and manifest["runs"][0]["design_sha256"] != run["design_sha256"]:
        print("WARNING: the design file changed since the first run; the frozen hash is the first run's")
    todo = sample if args.limit is None else sample.head(args.limit)
    client = Client(RESP)
    rows, t0 = [], time.monotonic()
    for i, (_, r) in enumerate(todo.iterrows(), 1):
        try:
            rows.append(measure(client, r))
        except Throttled as e:
            if rows:
                sample.merge(pd.DataFrame(rows), on="cik").to_parquet(OUT / "fetch.parquet", index=False)
            run |= {"stopped_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "stopped": str(e), "n_processed": len(rows), "network_requests": client.n_network}
            manifest["runs"].append(run)
            mp.write_text(json.dumps(manifest, indent=1, default=str))
            sys.exit(f"STOPPED at issuer {i} of {len(todo)}: {e}.\nThe archive is throttling or failing; "
                     f"wait at least an hour, then resume (cached responses are reused, failures retried):\n"
                     f"  {RESUME}" + (f" --limit {args.limit}" if args.limit else ""))
        el = time.monotonic() - t0
        print(f"{i}/{len(todo)} cdx={rows[-1]['cdx_outcome']} post={rows[-1]['post_rule']} "
              f"rdap={rows[-1]['rdap_status']} elapsed={el / 60:.1f} min "
              f"(~{el / i * (len(sample) - i) / 3600:.1f} h left for the full sample)", flush=True)
        if i % 10 == 0 or i == len(todo):
            sample.merge(pd.DataFrame(rows), on="cik").to_parquet(OUT / "fetch.parquet", index=False)
    res = sample.merge(pd.DataFrame(rows), on="cik")
    summary = _summary(res)
    run |= {"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_processed": len(res), "network_requests": client.n_network, "summary": summary}
    manifest["runs"].append(run)
    mp.write_text(json.dumps(manifest, indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
