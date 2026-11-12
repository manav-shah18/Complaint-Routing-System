# System Audit Report — 2026-09-27

**Who did this and how:** two roles, on the same pass — a software engineer looking for bugs and cleaning up the architecture, and a testing engineer actively trying to break the system (bad input, concurrent traffic, malformed requests, extreme values). Urgency labels were explicitly left alone, per instruction — that work is still in progress separately.

**Everything below was actually run**, not inspected and guessed at: real HTTP requests against a real running server, real concurrent load, real non-English text, real malformed JSON. Where a finding looked serious at first and turned out not to be, that is reported too — the goal was the true picture, not a long list.

**Branch:** all fixes are on `Manav`, uncommitted, waiting for you to review and decide when to commit. Nothing was touched on `uat` or `main`.

---

## Headline result

**6 real bugs found, all fixed and verified. 1 finding is bigger than a bug fix and is left for you to decide.** Test count went from 188 passing to 212 passing (24 new tests, all for the bugs below, so they can't come back unnoticed). The full test suite and the 12 browser tests both pass after every change.

None of the 6 bugs were visible in ordinary use — they all needed a specific kind of bad input or timing to trigger. That is good news (the product looks solid day-to-day) and also exactly why a dedicated testing pass was worth doing.

---

## Part 1 — Bugs found and fixed today

### 1. A crash on a large complaint ID (real crash, now fixed)

**What happened:** sending a very large number as a complaint ID — for example `GET /complaints/99999999999999999999999999` — crashed the server with a raw, unhelpful error instead of a clean "invalid request" response.

**Why:** the code accepted any whole number for an ID, but the database only accepts numbers up to a certain size (about 9.2 quintillion). Anything past that size made the database library throw an error nobody was catching.

**Proof it was real:** reproduced against an actual running server, with the exact crash message captured in the server log:
```
OverflowError: Python int too large to convert to SQLite INTEGER
```
Also crashed the same way on the "update status" endpoint. Both are fixed the same way.

**Fix:** IDs are now checked at the door — must be a positive number within the range the database can actually hold. Anything else gets a clean, immediate "that's not a valid ID" response instead of reaching the database at all.

**Severity: Should fix before showing the prototype.** This is trivially reachable by mis-typing a URL, not just a deliberate attack — anyone poking around with the interactive API docs (`/docs`) could hit it by accident.

---

### 2. Complaints in other languages were rejected with a false reason

**What happened:** a complaint written entirely in Hindi, Arabic, Chinese, or Russian was rejected with the message **"Input contains no alphanumeric characters"** — which is simply untrue. The text has plenty of letters; the check only recognized English letters and digits.

**Proof it was real:** ran real sentences in all four languages through the actual validation function — all four were incorrectly rejected before the fix, all four are accepted now.

**Fix:** the check now recognizes letters and digits from any language, not just English. Complaints that are genuinely empty, emoji-only, or punctuation-only are still correctly rejected — that behavior didn't change.

**A separate, honest note:** the model itself was trained only on English complaints, so a non-English complaint still won't get a good department guess — but now it gets routed to **Human Review** with an honest "not confident enough" reason, instead of being told something false about its own content. That's the right behavior for text the model was never trained to handle.

**Severity: Worth fixing, not urgent for a first demo.** If the prototype is only ever going to be shown with English complaints, this doesn't block anything. But it was a real bug producing a real false message, and the fix was small and safe, so it's already done.

---

### 3. The "how confident is the model" setting could serve the wrong number

**What happened:** the system decides whether to trust the model's answer or send it to a human, based on a confidence threshold that gets measured freshly each time the model is retrained. That measurement was being cached in memory — but the cache could not tell two different measurement files apart if they happened to be saved at the same fraction-of-a-second. When that happened, the system would silently use the wrong threshold.

**Proof it was real:** wrote a short program that deliberately created this exact collision, and confirmed the wrong value came back. This also explains a test that was mysteriously failing about 30-40% of the time before today — not a flaky test, a real bug the test had accidentally caught.

**Fix:** stopped caching this value entirely. Reading it fresh every time costs about a quarter of a millisecond — genuinely nothing compared to the time a single prediction already takes (30+ milliseconds). The caching was solving a problem that didn't exist while creating one that did.

**Severity: Should fix before showing the prototype.** This affects which complaints get sent to a human vs. answered automatically — silently getting that wrong undermines the whole point of the safety check.

---

### 4. Model selection could report the wrong "urgency" score for a model

**What happened:** when picking which trained model to actually serve, the system reports two numbers per model — how good it is at picking a department, and how good it is at judging urgency. The urgency number was being taken as the *best score that model ever reached at any point during training* — but a model is only saved to disk once, at the point where its department score peaked. If the urgency score happened to peak at a *different* point in training, the number being reported didn't match the actual saved model at all.

**Proof it was real:** checked this against all 15 trained models on disk. **9 of the 15 had an overstated urgency score** — one by as much as 0.034 (on a scale where the whole meaningful range is about 0.6 to 0.9). The model currently being served was one of them: its urgency score was reported as 0.893 but the actual saved file only achieves 0.883.

**Fix:** the reported urgency score now comes from the exact same point in training as the saved file, not the best point anywhere in the run.

**Something important this uncovered:** fixing this number changes which model the system would automatically recommend serving — it now points to a different model than the one currently live. I did **not** apply that switch. Explained fully in Part 2 below, because it's a decision, not a bug fix.

**Severity: Should fix before showing the prototype** (already done) — **but read Part 2 before doing anything else with model selection.**

---

### 5. A crashed page section could hide the entire results panel

**What happened:** the code that displays a prediction's results only reveals the results panel as its very last step. If anything earlier in that same function ever throws an error — a missing field, an unexpected value — the whole panel stays hidden and the visitor sees a generic error message instead of the (mostly complete) results.

**Current risk: low.** Nothing in today's backend actually triggers this. It's a "next time someone changes a field name and forgets to update both sides" kind of bug — the sort that's cheap to prevent now and annoying to debug later.

**Fix:** the panel is now revealed *first*, before anything is filled in. If a later part fails, everything that rendered before that point stays visible instead of vanishing.

**Severity: Nice to have, not urgent.** Confirmed with the browser test suite (12/12 pass) that this didn't change anything about how the page looks normally.

---

### 6. No tests existed for the very first input check

**What happened:** the function that decides whether typed text is even worth processing (`server/nlp/validation/validator.py`) — the very first gate any input passes through — had zero automated tests. Bug #2 lived in code nobody was checking.

**Fix:** added 15 tests covering it directly: empty input, wrong data types, too-short input, all four non-English languages, emoji, punctuation-only, extremely long input, and a stray null character. All pass.

---

## Part 2 — The one thing I found but deliberately did not act on

Fixing bug #4 above (the urgency-scoring mistake) had a side effect worth walking through carefully, because it touches which model is actually answering complaints right now.

**Before the fix**, model selection's own math said the currently-served model (`gru_multitask_rmsprop_big`) was tied with the alternatives, so it went with one model doing both jobs.

**After the fix**, with the real numbers, model selection instead recommends a *different* model for department-picking — one called `gru_multitask_rmsprop_big_noweights`. This is the model from an earlier experiment that trains **without** the "class weighting" trick that was supposed to help the system notice rarer complaint types. That experiment already showed, last time, that leaving the weighting out scored *better* — this fix just means the automatic selection process can finally see that properly, instead of being confused by the wrong urgency number.

**Why I stopped and did not just switch it:**
- This is only **one training run**. Every time this project has tested "is model A really better than model B" properly this year, differences this size have turned out to be within normal noise, not a real difference.
- You had already explicitly put this exact question on hold — "class weights vs. no class weights" — pending a second training run to make sure it wasn't a fluke, and second-guessing that pause wasn't mine to make.
- Swapping which model answers real complaints changes what the actual demo does. That is a decision for you, not a side effect of a code fix.

**What I did instead:** put the model selection file back exactly the way it was before I ran the fixed code, so nothing changed for the live system today. The fix to the bug itself stays in — it's correct and tested — but I did not let it re-pick the model.

**Your call, when you're ready:** either (a) run a second training pass on the "no weighting" version to make sure last time wasn't a fluke, then decide, or (b) decide you're fine with the model currently serving and leave it as is. Either is reasonable; I'm not recommending one over the other.

---

## Part 3 — Things I tried to break, and couldn't

Equally important: a lot of testing came back clean. Worth knowing what's already solid, not just what isn't.

| What was tried | Result |
|---|---|
| SQL injection through every search/filter field | **Safe.** Every database query uses parameterized values — the standard, correct way to prevent this. Nothing gets pasted directly into a query. |
| Malicious text rendered back into the page (XSS) | **Safe.** Checked every single place the page displays text — it always uses the safe method (`textContent`), never the unsafe one (`innerHTML`) for anything a user typed. |
| 40 people submitting complaints at the exact same time | **Handled fine.** Real server, real concurrent requests: all 40 succeeded in about 1.2 seconds total, no errors, no corrupted data. |
| Mixed reading and writing at the same time | **Handled fine.** No database lock errors, no crashes. |
| A complaint with a null character embedded in it | **Handled fine.** Stored and retrieved correctly, byte-for-byte. |
| The longest complaint the system allows (20,000 characters) | **Handled**, but takes about 2 seconds instead of the usual 30-40 milliseconds — worth knowing, not worth fixing for a demo. |
| One giant 20,000-character "word" with no spaces or punctuation | **Handled fine and correctly** — recognized as gibberish and routed to a human, in about 0.1 seconds. |
| Sending numbers, lists, or missing fields where text was expected | **Handled fine.** Clean, correct "that's not valid" responses every time. |
| Deliberately malformed JSON in the request | **Handled fine.** Clean error message, no crash. |

**One thing worth mentioning that turned out to be a false alarm:** an early test made it look like 40 people using the system at once would make each request take over 4 seconds on average, instead of the normal 35 milliseconds — a huge, alarming slowdown. Investigating further showed this was purely an artifact of *how the test itself was built* (an issue in the testing tool used, not the actual server), not a real problem — confirmed by then hitting the *real* running server with *real* concurrent requests, which handled the same load in 1.2 seconds. Flagging this so it's clear the concerning number was chased down and ruled out, not ignored.

---

## Part 4 — Smaller things noticed, not urgent

These are real, but small enough that fixing them now isn't necessary for a first prototype.

- **Two different "how long can a complaint be" limits exist**, disagreeing with each other (20,000 characters at the front door; 50,000 characters in an inner safety check that never actually gets reached because the front door is stricter). Not a live bug — just confusing for whoever reads the code next. Worth tidying up, no rush.
- **Database connections aren't explicitly closed** — they're left for Python's automatic cleanup to handle, which does work reliably here (verified by opening 900 of them rapidly with no leak), but it's not the textbook-correct way to manage them. Tidiness, not a live problem.
- **A real company name made entirely of dictionary words** (e.g. "Portfolio Recovery Associates," a real debt-collection agency) can still get incorrectly filtered out as if it were shouted emphasis text, in a small number of cases. Rare, and was already a known, documented limitation before today.

---

## Part 5 — What to do next (in order)

| # | Action | Why this order |
|---|---|---|
| 1 | **Review this report and the code changes**, then decide when to commit them to your branch | Nothing has been committed — it's all sitting as changes in your working folder, ready for you to look over first |
| 2 | **Decide on the model-selection question in Part 2** — rerun the "no weighting" experiment for a second opinion, or leave things as they are | This is the one open decision; everything else here is finished |
| 3 | Once decided, run the model selection tool again and re-check the confidence calibration if the served model changes | Only needed if you change which model serves |
| 4 | Optionally clean up the two disagreeing length limits and the database-connection pattern from Part 4 | Small, safe, no rush |
| 5 | Continue filling in the urgency labels spreadsheet, separately | Already in progress, untouched by this audit as asked |

---

## Test results, before and after

| | Before today | After today |
|---|---|---|
| Automated tests | 188 passing | **212 passing** |
| Browser tests | 12 passing | 12 passing |
| Known live bugs | 6 (undetected) | 0 |
| Bugs fixed | — | 6 |
| Decisions left open | — | 1 (Part 2) |

All 212 + 12 tests pass together, run just before writing this report.
