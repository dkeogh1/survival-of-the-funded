# Reg CF closure labels: stage 0 (coverage check), frozen design

**Frozen 2026-11-29, before any lookup.** The user approved starting stage 0 on 2026-11-29. The thresholds are those
proposed in quant's `docs/knowledge/project_research_horizons_20261129_response.md` (design A). The script is
`src/refresh/regcf_closure_stage0.py`; its sha256 and this file's are recorded in the run manifest
(`data/processed/closure_stage0/manifest.json`, gitignored).

## Question

The refresh's Reg CF failure event, "going dark", measures filing, not closing (`docs/REFRESH_DATASETS.md`). A later
stage would check how often going dark means the company actually closed, using the issuer's website in the Wayback
Machine and its domain's registration record (RDAP). Stage 0 asks only whether that evidence **exists** often enough
to be worth building on. No capture is fetched, no page is classified and no closure rate is estimated here.

## Sample (fixed before any lookup)

- **Cohort.** `refresh_regcf.parquet` rows with `status == "funded"`, `in_window == 1`, `valid == 1` and
  `startup == 1` (the 3,065 funded startups).
  - *Dark:* `event_type == 1`; the event date is `end_date`, the missed annual-report due date.
  - *Alive:* `event_type == 2`; the event date is `end_date`, the follow-on raise.
- **Website.** `ISSUERWEBSITE` from the issuer's earliest original Form C (`SUBMISSION_TYPE == "C"`) that gives one,
  in the quarterly Crowdfunding Offerings Data Sets.
  - The host is normalised: lower case, scheme, `www.`, port and path dropped. The registrable domain is the last two
    labels, or three when the second-to-last is `co`, `com`, `org`, `net`, `ac`, `gov` or `edu` under a two-letter
    country code.
  - *Own domain only:* the registrable domain is not a funding portal, a social network, a site builder or a
    marketplace (the list is in the script), and is a syntactically valid name.
- **Portal groups:** debt (Honeycomb, Mainvest), large equity (Wefunder, Republic/OpenDeal, StartEngine), other.
- **Draw.** 25 dark and 25 alive issuers.
  - Within each outcome, the 25 are allocated across portal groups in proportion to eligible counts (largest
    remainder), with at least 3 per non-empty group.
  - Within a cell, issuers are ordered by `sha256("regcf-closure-stage0-2026-11-29:" + cik)` and taken in order,
    skipping a domain already drawn.

## Measurement (per sampled issuer)

- **One Wayback CDX query.** All captures of the domain and its subdomains, collapsed to one per month (timestamp and
  HTTP status only). Recorded: months with any capture ever, and months captured in the window [event date, event
  date + 365 days].
- **One RDAP lookup** through the `rdap.org` bootstrap. Recorded: HTTP status, and the dated events (registration,
  expiration, last changed, and any others), with flags for an event dated inside the window and for a registration
  dated after the event date.
- **Politeness.** Sequential requests with a generic client name and no contact details. 5 s between archive.org
  requests and 1.5 s between RDAP requests. Up to three tries with backoff on 429, 5xx or a timeout. The original
  response bodies are kept with their sha256 under `data/raw/closure_stage0/` (gitignored).

## Rules (frozen)

- **Classifiable observation:** at least one Wayback capture month inside the issuer's window, *or* an RDAP event dated
  inside it.
- **Kill rule:** the closure-label line stops if fewer than half of the dark issuers have a classifiable observation.
  At half or more, stage 1 may be proposed; it needs the user's go and its own frozen design.
- **Lookup failures:** an issuer whose CDX query fails after three tries counts as having no Wayback observation. If
  more than 5 of the 50 CDX queries fail, the run is inconclusive and is repeated once with the same sample; it is
  never judged.
- **Reported beside the rule** (descriptive, not decisional), for dark and alive separately:
  - the share with no capture ever;
  - the share with an RDAP record now, and with none (unregistered or no RDAP service);
  - the share with a registration dated after the event (a possible new registrant);
  - the portal mix of the sample, and the eligibility funnel (cohort → website given → own domain).

## What stage 0 cannot show

How often going dark means closed; whether captures in the window are parked pages; whether missing captures are
themselves caused by closure (a parked domain's robots.txt can hide a whole domain from Wayback). Those are stage 1's
questions, behind its own design.

## Data and publication

Row-level samples and responses stay in gitignored `data/`. This repo is public: docs and commits carry aggregates
only, and the README's findings are the user's call.
