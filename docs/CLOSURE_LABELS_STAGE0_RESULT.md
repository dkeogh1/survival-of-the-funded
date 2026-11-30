# Reg CF closure labels: stage 0 result (2026-11-29)

**Verdict: PASS.** 23 of 25 going-dark issuers (0.92) have a classifiable observation within 12 months of their
event, against the frozen bar of half. Stage 1 may be proposed; it needs the user's go and its own frozen design.

Run: 2026-11-29 15:46 to 16:23 UTC, 0 CDX failures. Frozen design `docs/CLOSURE_LABELS_STAGE0.md` (sha256
`94bf4050…cc86d9`) and script `src/refresh/regcf_closure_stage0.py` (sha256 `e8eec576…150921`), both hashed before
the first lookup. The manifest is `data/processed/closure_stage0/manifest.json` (gitignored).

**Eligibility funnel.** Every going-dark (1,487) and follow-on (705) startup gave a website on its first Form C. 1,439
and 692 of them are own domains, the rest being portal, social or site-builder pages. The sample is 25 of each; dark:
8 debt-portal, 10 large-equity, 7 other; alive: 4, 13, 8.

| Measure | Dark (n=25) | Alive (n=25) |
|---|---:|---:|
| Classifiable observation in the window (the rule) | 23 | 25 |
| Wayback capture in the window | 23 | 25 |
| RDAP event dated in the window | 3 | 0 |
| No Wayback capture ever | 1 | 0 |
| RDAP record today / not found | 22 / 3 | 22 / 3 |
| Registration dated after the event (possible new registrant) | 2 | 1 |

**Descriptive, beyond the frozen list (computed from the saved responses after the verdict).**
- Issuers with at least one HTTP-200 capture in the window: 21 of 25 dark and 24 of 25 alive.
- Captures in the window, median per issuer: 29 dark, 156 alive. Captures after the window: 76 and 374.

**Correction to the design's wording.** The CDX query covers the whole domain and collapses repeats per URL and month.
So the "months" counted are URL-month captures across the domain, subpages included, not calendar months. The rule
needs only one capture in the window, so the verdict does not change. Stage 1 should count calendar months
separately.

**What this does not show.** Whether an in-window capture is the company's live site or a parked or for-sale page,
how often going dark means closed, and whether closure itself erases archive records. Only 1 of 25 dark issuers has no
capture ever, so that last risk looks smaller than feared, but 25 is a small sample: the 95% interval on 23/25 runs
from about 0.75 to 0.98.

**Cost and timing.** $0. archive.org answered slowly, about 40 s per query rather than the 7 s assumed, so 50 issuers
took 37 minutes. At that pace stage 1's ~600 issuers need about 7 hours for the CDX queries alone, plus the capture
fetches.
