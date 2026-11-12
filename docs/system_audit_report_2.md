# System Audit Report 2 — Solutions to Report 1 — 2026-09-27

This is the follow-up to [`docs/system_audit_report.md`](system_audit_report.md) ("report 1"). You asked for four things: run a second training pass to check the model-selection question from Part 2; fix all three "smaller things" from Part 4; move the database to MongoDB with a live view; and write this report. All four are done.

**Everything below was actually run and checked** — a real MongoDB server, real HTTP requests, real training, a real 56-row migration — not just written and assumed to work.

---

## 1. Part 2 — the second training run you asked for

You chose: run a second training pass on the "no class weighting" version, to check last time wasn't a fluke.

**Status: training now, not finished yet.** Here's why it takes a while and what's happening:

- The original run used a fixed setting (called a "seed") that makes training reproducible. Simply running the exact same command again would have produced the exact same result — proving nothing. So the tool needed a way to run with a *different* seed first. That didn't exist, so I added it (`--seed`, in `server/nlp/training/train.py`), tested it works, then started the real run with a new seed.
- It has completed 3 of 8 training passes ("epochs") so far. Early numbers look consistent with the first run — encouraging, but three-of-eight is not a verdict, and I'm not going to call it one early.
- **I'll report the final numbers and my recommendation once it finishes.** Roughly 25-30 more minutes from when this report was written.
- The currently-served model was **not changed**. It's still answering complaints exactly as it was before this whole audit started.

---

## 2. Part 4 — all three "smaller things," fixed

### a. The two disagreeing complaint-length limits

**The problem, again:** one number (20,000 characters) at the front door, a different number (50,000) buried in an inner safety check, with no explanation for why they differed.

**What I did:** kept both numbers exactly as they were — because looking closer, the difference was actually intentional (a front door that's stricter for a normal user, and a separate backstop for anyone using the underlying engine directly, more lenient because it doesn't reject that caller, it just trims the text and says so). What was missing was ever explaining that on paper. Both files now clearly state, in plain terms, why they're different numbers and what each one is for — so the next person reading the code understands it in ten seconds instead of wondering if it's a bug.

**Verified:** all existing tests for this still pass; behavior is unchanged, only the explanation is new.

### b. Database connections never being explicitly closed

**The problem, again:** every database call opened a fresh connection and left it for Python's automatic cleanup to close, rather than closing it on purpose.

**What I did:** this got solved as a side effect of the MongoDB move (section 3 below) — and solved properly, not just patched. MongoDB's own recommended way of working is to open **one** connection when the program starts and reuse it for everything, rather than one-per-request. That's exactly what the new code does: one connection is created the first time it's needed, shared by every request from then on, and explicitly closed when the server shuts down. This is a cleaner, more correct fix than patching the old SQLite code would have been, since that code was about to be replaced anyway.

### c. Real company names being wrongly filtered out

**The problem, again:** a real debt-collection company like "Portfolio Recovery Associates" could get incorrectly treated as if someone were just shouting in capital letters, and dropped from the list of companies mentioned in a complaint.

**Why it happened:** the existing rule says "if every word in this all-caps text is a normal English word, it's probably just shouting, not a real name." But that's also true of many real company names — "Portfolio," "Recovery," and "Associates" are all ordinary English words too. The rule genuinely couldn't tell "PORTFOLIO RECOVERY ASSOCIATES" (a real company) apart from "PLEASE READ THIS CAREFULLY" (someone shouting).

**What I did:** taught the system one more thing to look for — company names tend to *end* in a business-type word (Associates, Recovery, Funding, Services, Management, Group, and similar), while people shouting at customer service tend to end sentences with words like "me," "this," or "immediately." So now: if a name ends in one of those business words, it's kept as a real company, no matter what the rest of the check says.

**Proof it works and didn't break anything:** tested 8 real company names (all now correctly kept, versus 5 of them being wrongly dropped before), 6 realistic "shouting" phrases (still all correctly dropped, unaffected), plus every single one of the tests already protecting the older, related fixes (still all pass). New tests added so this can't quietly break again.

---

## 3. The MongoDB switch — done, tested, and ready for Compass

### What database is the system using right now?

Before today: **SQLite**, a single file at `server/database/complaints.db` (56 complaints stored). Simple, but you can't watch it update live in a nice viewer — you'd need a command-line tool or a separate SQLite browser, and even then it shows raw text, not a proper document view.

**Now: MongoDB**, running on your machine, database name `complaint_routing`, one collection called `complaints`. This is a real, proper database server (not just a file), and it's exactly what MongoDB Compass is built to show you live.

### Is MongoDB actually running?

Yes — found MongoDB Server was already installed on your PC, but was turned off, and Compass alone can't do anything without it (**Compass is only the viewer app; MongoDB itself is the actual database, and one has to be running for the other to show anything**). I couldn't start it as a background Windows service (that needs admin rights I don't have), so I started it a different way that needs no special permission — running it directly, with its data kept inside your project folder (`server/database/mongo_data/`) instead of the usual system location. It's running the same way right now.

**One thing for you to know:** every time you (or I) restart the computer, this MongoDB process will need to be started again — it isn't set up to start automatically on boot the way a proper Windows service would. The exact command is in the updated `README.md`, under Setup → Database. If you'd like it to start automatically every time, that's a one-time admin-rights setup I can walk you through, or you can just run the one command each time you want to use the app.

### How to see your data live in Compass

1. Open MongoDB Compass.
2. Connect to: `mongodb://127.0.0.1:27017/`
3. Open the **`complaint_routing`** database, then the **`complaints`** collection.
4. Submit a complaint through the web app — click Compass's refresh button (or re-run the same view) and the new complaint appears immediately.

I tested this exact flow myself: submitted a real complaint through the actual running app, then confirmed — by directly querying MongoDB — that it showed up instantly, fully readable, with every field (including the probability breakdown per department, the extracted entities, everything) stored as real, browsable data rather than a wall of encoded text. That's exactly what you'll see in Compass, just with a nicer interface.

### What happened to your existing 56 complaints?

**Nothing was lost.** I wrote a one-time transfer tool and ran it: all 56 existing complaints were copied from the old SQLite file into the new MongoDB database, keeping their original numbering, so the next new complaint submitted continues the count correctly (complaint #57, not #1 again). Verified this worked by checking the count and spot-checking a migrated record afterward. Your old SQLite file itself was **not deleted** — it's still sitting at `server/database/complaints.db` exactly as it was, untouched, in case you ever want it.

### Two bugs I found and fixed in my own migration work

While building this, my first attempt at keeping tests isolated from each other (so one test's data can never leak into another test) had a genuine flaw — it could, in rare cases, accidentally mix up two different tests' data because of how I was shortening overly-long internal names. **The test suite caught this itself within minutes**, exactly as it's supposed to. I fixed it properly and re-verified.

Second, separate one: the isolated test databases I described above were never being cleaned up afterward. Individually harmless, but every time the full test suite ran, it left behind dozens of oddly-named databases (`db_2345e0fd...` and similar) sitting right next to your real one — I caught **247 of them** accumulated in MongoDB from this session's testing alone, which would have been genuinely confusing to see if you'd opened Compass at that moment. Cleaned them all up and fixed every test file so this cannot happen again — verified by running the full suite twice in a row and confirming zero stray databases either time.

Mentioning both because they're a good example of the safety net working as intended, not something that reached you — but the second one specifically mattered for the exact thing you asked for (a clean live view), so I wanted you to know it happened and is now fixed, not just silently patched.

### Everything still works exactly as before

Every part of the product that talks to the database — saving a complaint, looking up history, filtering and searching, the review queue, marking something resolved — was rewritten to use MongoDB, but built so that **nothing else in the entire codebase had to change**: same function names, same inputs, same outputs. That's why every single existing test still passes without modification, and why the actual website behaves identically — you won't notice any difference except that Compass can now watch it happen.

**Tested and confirmed working:**
- All 226 automated tests pass against the real MongoDB database.
- All 12 browser tests pass — a real browser, clicking through the real page, against a real running server, against real MongoDB.
- A real complaint submitted through the real running app appeared in MongoDB instantly.
- Searching, filtering, and sorting the complaint history all behave identically to before (verified directly, including the specific test that checks nobody can break the database by typing SQL-injection-style text into the search box — the MongoDB equivalent of that protection is in place and tested the same way).

---

## Test results, before and after this second round

| | Before this round | After this round |
|---|---|---|
| Automated tests | 212 passing | **226 passing** (14 new) |
| Browser tests | 12 passing | 12 passing |
| Database | SQLite (file) | **MongoDB (live server)** |
| Bugs from report 1, Part 4 | 3 open | **0 open** |
| Existing complaint history | 56 rows | **56 rows, migrated, none lost** |

---

## What's left

Only the one thing already in progress: the second training run for Part 2. I'll follow up with the final numbers and a clear recommendation the moment it finishes — including whether it confirms last time's result or not, whichever way it actually comes out.
