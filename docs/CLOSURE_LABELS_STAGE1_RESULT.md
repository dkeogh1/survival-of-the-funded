# Reg CF closure labels: stage 1 result (2026-11-30)

**Result.** Going dark on Reg CF mostly does not mean the business closed. A year after the event, 16% of going-dark
issuers' websites show a closure, against 8% of issuers known to be alive at their event (they raised again): an excess
of **+8 percentage points (95% interval 2 to 14)**. The hand audit's estimate of the same quantity is +4 points (−2 to
+8). Both frozen quality bars passed, so the model-based estimates are primary (`docs/CLOSURE_LABELS_STAGE1.md`,
*Frozen rules*).

The refresh's Reg CF failure event, going dark, measures a filing behaviour. Read as firm failure, it would overstate
closure several times over. The excess is concentrated in the large-equity and other portal groups and in events to
2021. In the debt portals it runs the other way: issuers that raised again close more often than those that went dark.

## Run

- **Frozen** 2026-11-29 23:59 UTC, before any lookup: design `docs/CLOSURE_LABELS_STAGE1.md` (sha256 `e20ad138…d254`),
  fetch script `src/refresh/regcf_closure_stage1.py` (`ee12ab1b…ce9f`), label script
  `src/refresh/regcf_closure_stage1_label.py` (`760db3a0…2947`), tests `tests/test_closure_stage1.py` (`d01d8852…e591`).
  Two post-freeze changes are disclosed below; the fetch script that completed the run is `1468e5b5…c8f2`. The committed
  test file (`11ac52f7…`) differs from the run's (`000637d7…`) only in one fixture, whose real issuer domain was replaced
  with a placeholder for this public repo; every test still passes (76).
- **Fetch:** 2026-11-29 23:59 → 2026-11-30 14:28 UTC, 600 of 600 issuers, 0 failed CDX queries. The archive stopped the
  run once on rate limits, overnight; a resume refused at the same issuer three times led to fix 1 below.
- **Labels:** one Message Batches run of 539 requests (`claude-haiku-5-5`), 0 model failures, plus the 9-request pilot.
  **Cost $0.097** of the $10 cap.
- **Hand audit:** 100 issuers read blind by four Claude agents; 30 of them read again by Codex, with one split decided by
  the user (fix 2 below). Scored 2026-11-30 22:21 UTC.
- Records (gitignored, under `data/processed/closure_stage1/`): `manifest.json`, `ledger.json`, `summary.json`,
  `audit.csv`, `POST_FREEZE_FIXES.md`, `FREEZE.txt` and the run log.

## Quality bars

| Bar | Result | Frozen bar |
|---|---|---|
| Rule vs model on fetched pages, binary kappa (n = 427) | 0.443 (3-class 0.446) | ≥ 0.4: model trusted |
| Rule vs model on all issuers both label (n = 440), reported only | 0.736 | none |
| Model vs hand audit on closure, kappa (n = 70 both determine) | **0.714** (86% exact) | ≥ 0.6: model primary |
| Model vs audit, exact label (5 classes) | 75% | none |
| Spot check vs agent pre-read, exact label (n = 30) | 97% (29 of 30) | none |
| CDX queries failed | 0 of 600 | under 10% |

## Labels

| Primary label (the model's) | Dark (n = 400) | Alive (n = 200) |
|---|---:|---:|
| operating | 257 | 145 |
| different_business | 13 | 4 |
| parked_or_for_sale | 9 | 1 |
| error_or_empty | 22 | 9 |
| unresolved | 99 | 41 |

- **Unresolved, why** (dark / alive): the model answered unclear 50 / 28; no capture in the window 29 / 8; fetch failed
  14 / 4; an archived blocked status (403 or 429) 2 / 0.
- **Turnover** (a domain registered again after the PRE capture): flagged 34 / 13, applies 7 / 1, closes an issuer on
  its own 4 / 1.
- **Domains another issuer also names in a Form C:** dark 16 (3 closed, 10 open), alive 12 (0 closed, 11 open).

## Estimates

P(closure) among determined issuers; cells weighted by eligible counts. Interval: issuers resampled within cells
(primary); cluster: portal clusters resampled (degenerate in the debt group, never decides); bounds: every undetermined
issuer counted open or closed.

| Margin | Dark | Alive | Dark − alive | Cluster | Bounds | Two-phase (audit) |
|---|---|---|---|---|---|---|
| All | 0.16 [0.12, 0.20] | 0.08 [0.04, 0.12] | **+0.08 [0.02, 0.14]** | [0.00, 0.15] | [−0.15, 0.29] | +0.04 [−0.02, 0.08] |
| Debt portals | 0.13 | 0.34 | −0.21 [−0.43, −0.00] | [−0.44, 0.02] | [−0.36, −0.02] | −0.18 [−0.25, −0.10] |
| Large-equity portals | 0.17 | 0.07 | +0.10 [0.02, 0.18] | [0.02, 0.23] | [−0.16, 0.34] | +0.05 [−0.01, 0.11] |
| Other portals | 0.18 | 0.04 | +0.14 [0.03, 0.25] | [−0.07, 0.32] | [−0.06, 0.40] | +0.07 [0.03, 0.11] |
| Events to 2021 | 0.17 | 0.04 | +0.13 [0.04, 0.22] | [−0.00, 0.26] | [−0.12, 0.35] | +0.07 [0.01, 0.12] |
| Events from 2022 | 0.16 | 0.12 | +0.03 [−0.05, 0.12] | [−0.06, 0.13] | [−0.18, 0.25] | +0.01 [−0.04, 0.06] |

The six cells are in `summary.json` and the run log. The largest excess is in the other-portal group to 2021 (+0.19,
interval 0.00 to 0.38); the debt group from 2022 has the largest reversal (−0.27, −0.54 to −0.01).

**Reading the difference** (the design's own caveat). The alive control's closure rate is not pure measurement error:
it holds real closures in the year after a follow-on raise, sites left up after closing, and the measure's misses. Dark
minus alive is the excess closure among dark issuers over a group known to be operating at its event. It is not a
corrected closure rate.

## Post-freeze changes (disclosed in `POST_FREEZE_FIXES.md`, approved by the user)

1. **An archived 429 or 5xx is the capture's own status, not throttling.** One issuer's only post-event capture replays
   the 429 its site answered when it was crawled, so the frozen client read it as the archive rate-limiting and stopped
   the run three times. The fixed client treats a transient status carrying the archive's `Memento-Datetime` header as
   the capture's status, as the design already defines a blocked capture. That issuer is scored unresolved (blocked
   429), the label a failed fetch would also have given, so the fix changed no label. No label existed at the fix.
2. **The 30-issuer spot check was read by Codex, not the user.** Every other reader is a Claude model, so the spot check
   went to a different model family. Codex and the Claude agents agreed on 29 of 30. On the one split, a script-only
   page the archive opens blank, the user ruled unresolved. The audit is therefore a model audit with one human
   decision, weaker than the design's human spot check: a blind spot both model families share would pass unseen.

## What this does not show, and limits

- **A live homepage is not proof the firm trades**, so these closure rates are lower bounds on closing in that sense. A
  business that moved to a new domain without a redirect reads as closed; the audit found pre-event pages announcing
  such moves.
- **About a fifth of issuers are undetermined** (dark 24%, alive 20%), so the bounds are wide.
- **Capture dates.** 8 of 588 PRE captures are dated after the event by the archive's own memento date, and for one
  issuer PRE and POST are the same capture. POST, which closure rests on, is unaffected.
- **One issuer's recorded domain is the root of a website platform**, not its own site (an extraction artifact; it is
  unresolved).
- **The audit read some script-only pages from their markup** (parking-page builds, embedded shop data) where a
  visible-text reading would say unresolved; the sheet notes the strict alternative on each.
- **Five alive issuers' POST windows end after 2026-11-29**, so the late part of their window is missing (design,
  *What stage 1 cannot show*).
- **Acquisitions are not separated** from other outcomes; their notices are labelled unresolved.
