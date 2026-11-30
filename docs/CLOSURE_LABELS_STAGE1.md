# Reg CF closure labels: stage 1 (closure rates), frozen design

**Frozen 2026-11-29, before any lookup.** Stage 0 passed (23 of 25 going-dark issuers have Wayback evidence within 12
months; `docs/CLOSURE_LABELS_STAGE0_RESULT.md`), and the user approved stage 1 on 2026-11-29: a cheap Claude model
labels the archived pages, the archive is paced over about a day, and the user spot-checks about 30 issuers. A review
of the scripts amended this text the same day, still before any lookup: error captures, the two-phase estimator,
PRE's cutoff at a re-registration, on-site redirects, CDX outcomes, throttling, the intervals and the trust rules.

The scripts are `src/refresh/regcf_closure_stage1.py` (draw and fetch) and `src/refresh/regcf_closure_stage1_label.py`
(model labels, scoring, audit), with offline tests in `tests/test_closure_stage1.py`. Each fetch run's manifest
records the sha256 of this file and of the fetch script, and the scored summary records those of this file and both
scripts (`data/processed/closure_stage1/`, gitignored). Commit this file before the first lookup, so the freeze has a
public timestamp beside the manifest's hash.

## Question

The refresh's Reg CF failure event, going dark, measures filing, not closing (`docs/REFRESH_DATASETS.md`). How often
does going dark mean the business closed, by portal group and event period, against the same measurement on issuers
known to be alive at their event (those that raised again)?

**Reading the difference.** The alive control's closure rate is not pure measurement error. It holds real closures in
the year after a follow-on raise, sites left up after closing, and the measure's own misses. Dark minus alive is the
excess closure among dark issuers over a group known to be operating at its event. It is not a corrected closure rate,
and it understates how often going dark means closing to the extent that alive firms also close within a year.

## Sample (fixed before any lookup)

- **Cohort and website: stage 0's**, by importing its code. Funded, in-window, valid startups in
  `refresh_regcf.parquet`. *Dark:* `event_type == 1`, event date `end_date` (the missed annual-report due date).
  *Alive:* `event_type == 2`, event date `end_date` (the follow-on raise). The website is `ISSUERWEBSITE` from the
  earliest original Form C that gives one, reduced to its registrable domain. Portal, social and site-builder domains
  are not own sites.
- **Exclusions.**
  - Stage 0's 50 issuers, by CIK, and any other issuer whose domain is one of stage 0's
    (`data/processed/closure_stage0/sample.parquet`).
  - One issuer per domain: where several issuers share a registrable domain, only the first in hash order stays.
    Dedupe runs across outcomes, so a domain shared by a dark and an alive issuer keeps one of them.
- **Strata.** Within each outcome: portal group (debt: Honeycomb, Mainvest; large equity: Wefunder, Republic/OpenDeal,
  StartEngine; other) × event period (event year ≤ 2021, ≥ 2022).
- **Size and allocation.** 400 dark and 200 alive issuers, allocated in proportion to eligible counts within each
  outcome.
  - Each cell gets at least 20, or all it holds when that is fewer.
  - Cells below the floor are fixed first and the rest re-shared in proportion. The last units go by largest
    remainder, ties by cell name.
- **Order.** Issuers are ordered by `sha256("regcf-closure-stage1-2026-11-29:" + CIK)`, a new salt, and the first k of
  each cell are taken.
- **Weights.** Pooled rates weight each cell by its eligible count, so the minimums do not tilt them.
- **Portal clusters** (for the cluster bootstrap). The panel's eight named portals, and within "other" the brand of
  the intermediary on the issuer's first Form C (`brand_of` in `regcf_build.py`). The sample has 38: 2 debt, 3 large
  equity and 33 other (25 of them among dark issuers, 17 among alive ones).

The draw, run with `--draw-only` before any lookup:

| Funnel | Dark | Alive |
|---|---:|---:|
| Cohort | 1,487 | 705 |
| Website given | 1,487 | 705 |
| Own domain | 1,439 | 692 |
| Stage 0 issuers excluded (CIK) | 25 | 25 |
| Stage 0 domains excluded (another CIK) | 0 | 1 |
| Shared-domain duplicates dropped | 15 | 5 |
| Eligible | 1,399 | 661 |

| Cell (eligible → drawn) | Dark | Alive |
|---|---:|---:|
| Debt, ≤ 2021 | 74 → 21 | 11 → 11 |
| Debt, ≥ 2022 | 342 → 98 | 41 → 20 |
| Large equity, ≤ 2021 | 193 → 55 | 204 → 57 |
| Large equity, ≥ 2022 | 453 → 130 | 207 → 57 |
| Other, ≤ 2021 | 136 → 39 | 124 → 34 |
| Other, ≥ 2022 | 201 → 57 | 74 → 21 |
| Total | 1,399 → 400 | 661 → 200 |

Descriptives the draw prints, reported again by outcome with the result:

- Before dedupe, 16 domains are shared by more than one cohort issuer (27 dark and 9 alive issuers), 3 of them by a
  dark and an alive issuer.
- Among eligible issuers, 38 dark and 20 alive have a domain that another CIK names in a Form C (a possible
  continuation under a new entity, or a shared brand). In the sample: 16 dark, 12 alive. They are not excluded.
- Five sampled issuers, all alive, have POST windows that end after 2026-11-29 (the latest event is 2025-08-28).

## Measurement (per issuer)

1. **One homepage CDX query.** The query is `url=<domain>/`, `matchType=exact`, with timestamp, original URL, status,
   MIME type and digest, and no collapsing.
   - The Internet Archive's canonical URL key drops the scheme and a leading `www`, so this one query covers http and
     https, with and without `www`. As a guard, only rows whose host is the domain or `www.` plus the domain, with path
     `/` and no query string, are kept. The number of `www` rows is recorded to confirm the canonicalisation on the
     first live run.
   - Counted: **calendar months** (distinct year-months) with a homepage capture, ever, in [event, event + 365 d] and
     in the POST window. This fixes stage 0's URL-month wording.
   - **CDX outcome.** *ok*: a listing that parses (an empty listing is ok, with no captures). *excluded*: a 403 whose
     text says the site is blocked or excluded from the Wayback Machine. A parked domain's robots rules can hide it,
     so exclusion is informative, and it is reported by outcome as its own unresolved reason. *failed*: a network
     error, a 5xx or 429 after three tries, a 200 whose listing does not parse, or any other status. A failed query is
     marked in the cache so the next resume fetches it again. The exclusion texts are matched by pattern and are
     unverified until a live exclusion is seen; a 403 that matches none counts as failed.
2. **Capture classes.** *Content* (200, or a revisit record); *redirect* (3xx); *error* (404, 410, or a 5xx other than
   503: the page or its server is gone); *blocked* (403, 429, 503 and any other 4xx: the server refused the crawler or
   the request, which says nothing about whether the site is gone). Anything else is ignored.
3. **One RDAP lookup** through `rdap.org`, as in stage 0, before any capture is fetched. It records the registration,
   expiration and last-changed dates. R is the current registration date.
4. **PRE** is the latest content capture dated before the PRE cutoff. The cutoff is the event date, or R when the
   domain was registered after the anchor A (step 8) and before the event: a page archived after a re-registration
   may be a new registrant's, so it is never PRE. Without a content capture before the cutoff, PRE is the latest
   redirect capture before it (step 6); without either, PRE is missing and the model judges POST against the issuer's
   name.
5. **POST.** The window is [event + 180 d, event + 540 d], dates inclusive.
   - POST is the content capture or *persistent* error capture closest to event + 365 d, ties to the earlier. An error
     capture is persistent when no content capture follows it inside the window: a transient outage archived next to
     working pages says nothing about closure.
   - A redirect capture is taken instead only when the window holds neither, or when it is more than 31 days closer to
     the target than the closest of them. A live site's http → https or `www` redirect is archived next to its 200, so
     a lone redirect far from any 200 is the informative one.
   - A blocked capture is taken only when the window holds nothing else. It leaves the issuer unresolved, with the
     status recorded as the reason, and is never sent to the model.
6. **Captures.** At most two homepage captures (PRE and POST), fetched from
   `https://web.archive.org/web/<timestamp>id_/<original>` without following redirects.
   - A content capture answered by a Wayback-internal redirect (to a nearby timestamp of the same page) is followed,
     at most twice.
   - A redirect capture's `Location` is recorded and unwrapped to the site's own target.
   - **On-site redirects are followed once.** A homepage that always sends visitors to `/home`, `/en/` or `/shop` has
     no content capture at `/`, a missingness that depends on site technology, not closure. When a redirect capture's
     target is on the issuer's registrable domain, the target is fetched once at the same timestamp
     (`web/<timestamp>id_/<target>`), following Wayback-internal hops to the target's nearest timestamp at most twice
     and never the target's own redirect. It is accepted when it ends in a 200 archived within 31 days of the
     redirect capture (by the `Memento-Datetime` header, else the timestamp Wayback redirected to) and, for PRE,
     before the PRE cutoff. Both labellers then read the target page, and the model is told the homepage redirected
     to it. An off-site target is never fetched.
   - A capture Wayback can't replay as archived is a failed fetch, so Wayback's own error page never reaches a
     labeller. That covers a content capture that doesn't end in a 200 (robots block, missing record, redirect loop)
     and a redirect capture that doesn't come back as a redirect. For PRE, the model is told the body was not
     retrieved; a POST with a failed fetch is unresolved.
7. **Archived error captures** keep their archived status and body; their label comes from the status (Labels).
8. **Turnover**, anchored at the first Form C that named the domain.
   - The anchor A is the filing date of the issuer's first Form C filing of any type whose website has the sampled
     registrable domain.
   - *Turnover:* R is after A (by date). The domain may have a new registrant, and every capture dated after R is
     presumed not the issuer's unless POST content shows the same business as PRE, which by step 4 predates R.
   - *Turnover applies* when R is no later than the POST capture, or, with no POST capture, no later than the end of
     the window (event + 540 d).
   - A missing R (no RDAP record or service) or no turnover is **not** evidence of continuity: auction and expiry
     transfers can keep the creation date. Some of that invisible turnover happens before the event, when PRE itself
     is already another business's site; the model is told to judge POST against the named company when PRE is plainly
     not the company's site.

## Labels

POST gets one of five labels: **operating** (the same business as PRE, presenting itself as active),
**parked_or_for_sale**, **different_business**, **error_or_empty** (including an off-domain redirect to a registrar or
parking service), and **unresolved**. Unresolved is mechanical when the model never sees the issuer: no POST capture in
the window, a failed or excluded CDX query, a failed fetch, or a blocked POST. It is the model's when it answers
unclear or fails.

**(a) Deterministic signature labeller** (`rule_label` in the fetch script). It can't tell operating from
different_business, so it gives *content* for any readable page without a signature.

| Evidence | Rule label |
|---|---|
| Archived 404, 410, or 5xx other than 503 (a persistent error, step 5) | error_or_empty |
| Archived 403, 429, 503 or another 4xx (blocked) | unresolved |
| Parking, for-sale or registrar-placeholder strings | parked_or_for_sale |
| Error strings: suspended account, default server page, a site builder's "not connected" page | error_or_empty |
| Generic error phrases ("404", "page not found"), on pages under 500 characters only | error_or_empty |
| Empty page: under 50 characters of text, no title, no script | error_or_empty |
| Off-domain redirect (HTTP, meta refresh or script) to a registrar, domain marketplace or parking host | error_or_empty |
| Script-only page, bot check, on-domain redirect not followed, off-domain redirect elsewhere | unresolved |
| Any other readable page (including a followed on-site redirect's target) | content |

Signatures count only in the title or on pages with under 2,000 characters of visible text, so a live page that
mentions "make an offer" deep in its text is not called parked. The pattern lists are frozen in the script.

**(b) Model labeller.** The model is `claude-haiku-5-5` through the Message Batches API.
- *Settings.* Effort `low`, adaptive thinking (the default), `max_tokens` 4,096 and no sampling parameters.
- *Structured output (JSON schema).* `label` (operating, parked_or_for_sale, different_business, error_or_empty,
  unclear), `same_business_as_pre` (boolean), `confidence` (low, medium, high) and `reason`. The reason is asked for in
  at most 200 characters and truncated to 200 client-side, because the schema can't constrain string length.
- *Input.* The issuer's legal name from its first Form C and the domain. For PRE and POST: capture date, archived HTTP
  status, redirect target (marked when it was followed on the same site), title (300 characters), meta description
  (500) and visible text, or "body: not retrieved" when the archive could not replay the capture.
  - The fixed text budget is the first 4,000 characters of each capture, about 1,000 to 1,600 tokens. It is set in
    characters because tokens can't be counted offline.
  - The model is told neither the outcome nor the event date.
- *Prompt.* The system prompt is frozen in the label script (`SYSTEM`). An archived 404, 410 or a server error such as
  500, 502 or 504 is error_or_empty; an access-denied, rate-limit or bot-check page (including an archived 403, 429 or
  503) is unclear. A notice that the company closed is error_or_empty. A notice that it was acquired or merged is
  unclear, with "acquired" in the reason. When PRE is missing, uninformative or plainly not the named company's site,
  POST is judged against the named company.
- *Untrusted page text.* The prompt says to ignore instructions inside the pages, and angle brackets in page text are
  swapped so it can't close the prompt's tags.
- *Failures.* `stop_reason` is checked before any content is read. Refusals, `max_tokens` stops and schema failures
  are model failures. Failed requests are resubmitted once, as a new batch; what still fails is unresolved.

**Primary label** is (b), with unclear and model failures counted as unresolved. (a) is reported beside it.

**Agreement** is Cohen's kappa between (a) and (b) over issuers both label **whose POST is a fetched 200 page**, where
the rule labeller reads the body (a content capture or a followed on-site redirect). On archived error statuses both
labellers read the same status, which would inflate the agreement, so the all-issuer kappa is reported beside it but
decides nothing. It uses the two classes both labellers can tell apart: *dead* (parked_or_for_sale, error_or_empty)
against *live* (operating or different_business for the model, content for the rules). The three-class kappa
(parked, error, content) is reported beside it.

**Closure**, per issuer:
- **closed** if the primary label is parked_or_for_sale, different_business or error_or_empty;
- **closed** if turnover applies, unless the primary label is operating with `same_business_as_pre` true (PRE predates
  the re-registration, step 4);
- **open** if the primary label is operating and the line above doesn't close it;
- **undetermined** otherwise, that is unresolved without turnover. "Unresolved" in the estimands and rules below means
  undetermined.

## Estimands

For each outcome (dark, alive), pooled overall, by portal group, by period, and in each of the six cells:

- **P(closure)** among determined issuers. Cell rates are weighted by eligible counts; a cell with no determined issuer
  drops out of the point rate and its weight is re-shared.
- **The difference**, dark minus alive (see *Reading the difference*).
- **Bounds:** all undetermined issuers closed (upper) or all open (lower), with the same weights. The difference's
  bounds are dark's lower minus alive's upper, and dark's upper minus alive's lower.
- **95% intervals**, B = 10,000 each, seeds from the first 8 bytes of
  `sha256("regcf-closure-stage1-bootstrap-2026-11-29" + suffix)`.
  - **Primary: issuer bootstrap** (suffix `:issuer`). Issuers are resampled with replacement within each outcome ×
    cell, as they were drawn (a stratified draw by cell); dark and alive are resampled independently, as they were
    drawn independently. This is the design-based interval for the eligible population.
  - **Beside it: portal-cluster bootstrap** (suffix `:cluster`), a reading of between-portal heterogeneity. Within each
    portal group, the portal clusters are resampled with replacement jointly for both outcomes (they share portals),
    then each drawn cluster's issuers within each outcome. With two debt portals and three large-equity portals this
    interval is degenerate there (half the debt replicates draw one portal twice), so it never decides anything. The
    share of replicates in which a rate is undefined is reported for both.
- **Reported beside them:**
  - label counts by outcome, (a) and (b), and the PRE captures that are themselves parked or errors;
  - the reasons for unresolved issuers by outcome: no capture, CDX excluded, CDX failed, fetch failed, blocked status,
    on-site redirect not followed, off-site redirect, model unclear, model failure;
  - POSTs reached by following an on-site redirect, and PREs cut at a re-registration;
  - turnover counts: flagged, applies, closed by turnover alone, operating despite turnover;
  - closure among issuers whose domain another CIK names in a Form C;
  - model failures and cost.

## Frozen rules

- **Unresolved bar, per margin.** If more than 40% of an outcome's issuers in a reported margin (overall, a group, a
  period or a cell) are undetermined, that outcome's rate in that margin is reported as bounds only, with no point
  rate or interval. The difference in a margin is bounds only if either outcome passes the bar there.
- **Agreement bar.** If kappa(a, b) on fetched pages is below 0.4, or undefined, the model labels are not trusted and
  the hand audit decides: the reported rates become the audit's two-phase estimate (below), and the model-based rates
  are shown only as untrusted.
- **Audit bar.** Once the audit sheet is complete, if the model-vs-audit kappa on closure (closed vs open, over audited
  issuers both determine) is below 0.6, or undefined, the two-phase estimate becomes primary in the same way. The
  rule-vs-model kappa cannot see the operating vs different_business call that turnover and different_business
  closures rest on; the audit can.
- **Lookup failures.** A CDX query or capture fetch that still fails after three tries leaves the issuer unresolved.
  Labelling is refused while more than 10% of the 600 CDX queries have *failed*; exclusions do not count. The fetch is
  resumed (only failures are retried) until the share is under the bar; if it can't get there, the run is reported
  inconclusive and never scored.
- **One labelling.** One batch, plus one resubmission of failures. The prompt, schema and model are frozen with this
  file, and the labels are not re-run to change a result.

## Hand audit

- **Sample.** After labelling, 100 issuers stratified by outcome × primary label (2 × 5 cells). The draw is
  round-robin over the cells in hash order (salt `regcf-closure-stage1-audit-2026-11-29`), so the cells get near-equal
  shares and small cells all they have. 30 of them, stratified the same way (salt
  `regcf-closure-stage1-spot-2026-11-29`), are flagged for the user's spot check.
- **The blind sheet** is `data/processed/closure_stage1/audit.csv`. It gives each issuer's domain and name, the PRE
  and POST capture dates and Wayback links, the POST window with a Wayback calendar link, the archived status, the
  redirect target, and the local paths of the saved captures. It carries no outcome, model label or rule label; those
  are in `audit_key.parquet`.
- **Agent pre-read.** An agent session reads each saved PRE and POST capture and fills `agent_label` (one of the five
  labels), `agent_same_business` and `agent_note`. It does not open `audit_key.parquet` or `results.parquet`.
- **User spot check.** The user opens the 30 flagged rows' Wayback links on the laptop and fills `user_label`,
  `user_same_business` and `user_note`. A user label overrides the agent's.
- **Scoring** reports the model-vs-audit closure kappa (the audit bar), label agreement, and user-vs-agent agreement on
  the 30.
- **Two-phase estimate, on the same estimand as the main rates.** Phase one is every sampled issuer with its primary
  label; phase two is the audit, stratified by outcome × primary label.
  - Within label stratum l, the audit gives the share of audited issuers closed, c_l, and the share determined, d_l,
    under the closure rule with the audit's label and same-business call and the issuer's turnover flag. An issuer the
    auditor cannot judge either (no POST capture, a failed lookup) stays undetermined unless turnover closes it.
  - With W(cell, l) the share of label l among the cell's sampled issuers, a cell's rate among determined issuers is
    Σ_l W c_l / Σ_l W d_l, and cells are weighted by eligible counts as in the main rates, for every margin.
  - Bounds count the undetermined as open (Σ_l W c_l) or closed (Σ_l W (c_l + 1 − d_l)). The per-margin unresolved bar
    applies to the estimated undetermined share.
  - The interval resamples audited issuers within each audit stratum (B = 10,000, suffix `:two-phase`), with the
    phase-one shares held fixed.
  - If a label held by any of an outcome's sampled issuers has no audited issuer, that outcome's two-phase estimate is
    not reported.

## Politeness, runtime and cost

- **Politeness.** Requests are sequential, with a generic client name and no contact details.
  - 5 s between archive.org requests, counted per host from the end of the previous request, and 1.5 s between RDAP
    requests.
  - Up to three tries on 429, 5xx or a network error, waiting 30 s and then 60 s, or the server's `Retry-After` in
    full when it is 300 s or less.
  - **The run stops** (and resumes later from the cache) on a `Retry-After` over 300 s, on three 429 answers in a row,
    or on five requests in a row that still fail after their tries. It prints the resume command and records the stop
    in the manifest. Wait at least an hour before resuming: archive.org blocks clients that keep requesting while
    rate-limited.
- **Cache.** Every response is kept under `data/raw/closure_stage1/{cdx,capture,rdap}/`, keyed by the sha256 of its
  URL, with status, `Location`, content type, `Memento-Datetime`, body sha256 and fetch time. Bodies are capped at
  20 MB.
  - Final responses are reused, and failures (including a CDX listing marked failed after a look at its body) are
    retried, so an interrupted run resumes where it stopped.
  - The draw is saved on the first run, and a later redraw that differs stops the run.
- **Runtime.** Each issuer takes one CDX query, up to two captures (plus Wayback-internal hops, and one followed
  on-site redirect each, for the sites that need them) and one RDAP lookup.
  - Stage 0 measured about 40 s per domain-wide CDX query. Homepage-only queries should be faster, but they are
    unmeasured, as are capture fetches.
  - The estimate for 600 issuers is **5 to 15 hours**, plus follows and any backoff. That is about 27 s per issuer if
    archive.org answers in about 3 s, and about 90 s per issuer if CDX takes 40 s and each capture 15 s.
  - The `--limit 10` run measures it and prints a projection for the full sample. The full run goes inside tmux.
- **Anthropic spend: hard cap $10**, in a ledger (`ledger.json`) written before each call.
  - A call is refused when the recorded spend (actual where collected, worst case where not) plus the call's worst
    case would pass the cap.
  - A request's worst case is the UTF-8 bytes of system prompt, user text and schema plus 1,000 tokens, at
    $0.10/MTok, and 4,096 output tokens at $0.50/MTok. The batch halves it. The pilot's calls run without client
    retries, so a timed-out call is never billed twice outside the ledger.
  - At the largest possible prompt that is about $0.0018 per batch request: **about $1.06 for 600, and $0.035 for the
    pilot**.
  - The expected cost is $0.15 to $0.40 for the batch and under $0.02 for the pilot.
- **Pilot first.** 10 issuers, the first labellable ones in draw order, go through the Messages API at the standard
  price, and the pilot reports tokens and cost. The batch refuses to run until a pilot is recorded and the fetch is
  complete.
- **Key.** The API key is read at run time: from `--key-file` (a gitignored, mode-600 file with an
  `ANTHROPIC_API_KEY=` line), else the `ANTHROPIC_API_KEY` environment variable, else this repo's own gitignored
  `.env`. It is never printed, logged or written anywhere.

## What stage 1 cannot show

- **A live homepage is not proof the firm trades.** A site left up after closing reads as operating, so closure rates
  are lower bounds on closing in that sense. A business that moved to a new domain without a redirect reads as closed.
- **Archive coverage is not random.** Small sites are crawled less often, and robots.txt exclusions hide captures, so
  the unresolved shares and their reasons are reported by outcome.
- **Acquisitions are not separated** from other outcomes; their notices are labelled unclear.
- **Some turnover is invisible:** a domain that changes hands without a new creation date.
- **Five sampled issuers, all alive, have POST windows that end after 2026-11-29**, so the late part of their window is
  missing. The asymmetry is small (5 of 200 alive) and is reported with the result.

## Data and publication

Row-level files (sample, responses, labels, audit sheet) stay in the gitignored `data/`. Issuer names, domains and
page text go to the Anthropic API for labelling and nowhere else. This repo is public: docs and commits carry
aggregates only, the result goes in `docs/CLOSURE_LABELS_STAGE1_RESULT.md`, and the README's findings are the user's
call.

## Run

The fetch runs for hours and the labeller reads an API key, both outside `AGENTS.md`'s *Where it runs* (by hand, no
secrets). The user decides where it runs (tmux on dkbl1, or a k8s Job) before the `--limit 10` run.

From the repo root, one script at a time, with the thread caps (`AGENTS.md`):

```bash
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && uv run pytest -q tests/test_closure_stage1.py
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && uv run python src/refresh/regcf_closure_stage1.py --draw-only
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && uv run python src/refresh/regcf_closure_stage1.py --limit 10
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && uv run python src/refresh/regcf_closure_stage1_label.py --dry-run
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && uv run python src/refresh/regcf_closure_stage1_label.py --pilot --key-file <path>
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && uv run python src/refresh/regcf_closure_stage1.py
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && uv run python src/refresh/regcf_closure_stage1_label.py --key-file <path>
export LOKY_MAX_CPU_COUNT=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && uv run python src/refresh/regcf_closure_stage1_label.py --score-only
```

The full fetch resumes from the 10 already cached, and from any stop. `--resubmit-failed` sends the failed requests
once more, and `--score-only` re-scores after the audit sheet is filled.

## Approval and where it runs

Approved by the user on 2026-11-29 ("freeze and run"), after a question that named the place and length: run on dkbl1
by hand, about a day of paced archive.org requests, a cheap Claude model labelling archived pages for about $1-5, and
the user spot-checking about 30 issuers. This one-off run is the user's explicit exception to AGENTS.md's rule that
hours-long work moves to the k8s-native shape. It runs in tmux on dkbl1 at low CPU, mostly sleeping between paced
requests. The Anthropic key is passed at run time with `--key-file` from a gitignored, mode-600 file outside this
repo; it is never written here or printed.
