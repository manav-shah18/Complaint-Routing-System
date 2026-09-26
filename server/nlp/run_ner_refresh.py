"""
Refresh the NER-derived columns of the handoff dataset with the ALL-CAPS
emphasis fix applied.

The problem
-----------
`datasets/processed/Consumer_Complaints_nlp_final.csv` was generated before
`nlp/ner/ner_model.py` learned to drop ALL-CAPS emphasis words that spaCy
mis-tags as organisations ("URGENT", "FRAUD", "OMBUDSMAN"). The batch script
that built the file reads `doc.ents` directly and so never applied that filter.
Its `has_org_mention` / `org_count` / `mentioned_orgs` columns are therefore
stale, and CFPB complaints use all-caps emphasis constantly.

Why a sidecar file and not an edit in place
-------------------------------------------
`CLAUDE.md` states that `datasets/` is the source of truth and is never edited,
and the handoff file is 1.9GB - rewriting it risks the one artifact the whole
project depends on for a column no model consumes (training reads
`processed_text`, not `mentioned_orgs`). So the corrected columns are written
to a small sidecar keyed by `Complaint ID`, which anyone can join on:

    datasets/processed/ner_orgs_corrected.csv

`--write-full-copy` is offered for whoever wants a single merged file; it writes
a NEW path and still never touches the original.

Reuse, not reimplementation
---------------------------
The emphasis decision comes from `ner_model._is_emphasis_false_positive` and
`RELEVANT_LABELS` - the same code the live prediction path uses. Only the
batching differs: `extract_entities()` calls spaCy once per string, which is far
too slow for 199,950 rows, so this uses `nlp.pipe` with the tagger, parser and
lemmatizer disabled (NER needs none of them).

Usage:
    python -m server.nlp.run_ner_refresh                      # build the sidecar
    python -m server.nlp.run_ner_refresh --limit 2000         # quick check first
    python -m server.nlp.run_ner_refresh --write-full-copy
"""

import argparse
import csv
import os
import time
from multiprocessing import cpu_count

import pandas as pd
import spacy

from server.nlp.ner.ner_model import RELEVANT_LABELS, _is_emphasis_false_positive
from server.nlp.ner.text_prep import get_clean_text_cased

INPUT_PATH = os.path.join("datasets", "processed", "Consumer_Complaints_nlp_final.csv")
SIDECAR_PATH = os.path.join("datasets", "processed", "ner_orgs_corrected.csv")
FULL_COPY_PATH = os.path.join("datasets", "processed", "Consumer_Complaints_nlp_final_ner_fixed.csv")

ID_COLUMN = "Complaint ID"
RAW_COLUMN = "Consumer complaint narrative"
STALE_COLUMN = "mentioned_orgs"

# Where the time goes, measured on 2,000 rows: CSV reading 0.2s, text prep 5.5s,
# the emphasis filter 4.5s - and spaCy NER 126.7s, i.e. 92% of the total. That
# works out to ~15 rows/s, so a full pass over 199,950 rows takes ~3.7 hours.
#
# spaCy's own `n_process` was tried and abandoned: on this Windows setup, under
# `python -m`, it never spawned a worker and the run simply blocked (no workers
# in the process list, the parent accumulating almost no CPU time). The
# `--processes` flag is kept but defaults to 1 and is documented as unreliable
# here. To parallelise, run several copies over disjoint `--start/--end` row
# ranges instead - separate OS processes, no shared multiprocessing machinery.
CHUNK_SIZE = 2000
SPACY_BATCH = 64


def load_ner_only_pipeline():
    """spaCy with everything NER does not need switched off."""
    nlp = spacy.load("en_core_web_md", exclude=["tagger", "parser", "lemmatizer", "attribute_ruler"])
    print(f"spaCy pipeline: {nlp.pipe_names}")
    return nlp


def orgs_for_batch(nlp, cased_texts, processes: int = 1):
    """Organisations per text, with the emphasis filter applied."""
    results = []
    for doc in nlp.pipe(cased_texts, batch_size=SPACY_BATCH, n_process=processes):
        orgs = [
            ent.text for ent in doc.ents
            if ent.label_ in RELEVANT_LABELS and not _is_emphasis_false_positive(ent.text)
        ]
        # Preserve order, drop duplicates - the original column did not
        # deduplicate, but repeated mentions carry no extra signal.
        seen, unique = set(), []
        for org in orgs:
            if org not in seen:
                seen.add(org)
                unique.append(org)
        results.append(unique)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N rows (for a quick check).")
    parser.add_argument("--start", type=int, default=0, help="First data row to process (0-based).")
    parser.add_argument("--end", type=int, default=None, help="Stop before this data row. With --start, gives one shard.")
    parser.add_argument("--out", default=SIDECAR_PATH, help="Where to write the corrected columns.")
    parser.add_argument("--processes", type=int, default=1,
                        help="spaCy n_process. Left at 1: it never spawned workers on this Windows setup. "
                             "Parallelise with several --start/--end shards instead.")
    parser.add_argument("--write-full-copy", action="store_true",
                        help="Also write a complete corrected copy to a NEW file (never overwrites the original).")
    args = parser.parse_args()

    if not os.path.exists(INPUT_PATH):
        raise SystemExit(f"{INPUT_PATH} not found.")

    end = args.end
    if args.limit is not None:
        end = args.start + args.limit if end is None else min(end, args.start + args.limit)

    nlp = load_ner_only_pipeline()
    print(f"Rows: {args.start} to {end if end is not None else 'end'} "
          f"(spaCy n_process={args.processes} of {cpu_count()} cores)")

    usecols = [ID_COLUMN, RAW_COLUMN, STALE_COLUMN]
    reader = pd.read_csv(INPUT_PATH, usecols=usecols, chunksize=CHUNK_SIZE,
                         dtype={ID_COLUMN: "str"}, skiprows=range(1, args.start + 1) if args.start else None)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out = open(args.out, "w", newline="", encoding="utf-8")
    writer = csv.writer(out)
    writer.writerow([ID_COLUMN, "has_org_mention", "org_count", "mentioned_orgs"])

    processed = changed = dropped_total = 0
    started = time.time()
    wanted = None if end is None else end - args.start

    try:
        for chunk in reader:
            if wanted is not None and processed >= wanted:
                break
            if wanted is not None and processed + len(chunk) > wanted:
                chunk = chunk.head(wanted - processed)

            cased = [get_clean_text_cased(t) if isinstance(t, str) else "" for t in chunk[RAW_COLUMN]]
            org_lists = orgs_for_batch(nlp, cased, processes=args.processes)

            for (_, row), orgs in zip(chunk.iterrows(), org_lists):
                joined = " | ".join(orgs)
                writer.writerow([row[ID_COLUMN], len(orgs) > 0, len(orgs), joined])

                stale = row[STALE_COLUMN] if isinstance(row[STALE_COLUMN], str) else ""
                if stale != joined:
                    changed += 1
                    stale_count = len([p for p in stale.split(" | ") if p])
                    dropped_total += max(0, stale_count - len(orgs))

            processed += len(chunk)
            rate = processed / max(1e-9, time.time() - started)
            print(f"  {processed:,} rows   {changed:,} changed   {rate:.0f} rows/s", flush=True)
    finally:
        out.close()

    elapsed = (time.time() - started) / 60
    print(f"\nProcessed {processed:,} rows in {elapsed:.1f} min")
    print(f"Rows whose organisation list changed: {changed:,} ({changed / max(1, processed):.1%})")
    print(f"Net entity mentions removed as emphasis: {dropped_total:,}")
    print(f"Corrected columns written to {args.out}")
    print(f"\nJoin on {ID_COLUMN!r} to use them, e.g.:")
    print("    corrected = pd.read_csv('datasets/processed/ner_orgs_corrected.csv')")
    print("    df = df.drop(columns=['has_org_mention','org_count','mentioned_orgs'])"
          f".merge(corrected, on={ID_COLUMN!r})")

    if args.write_full_copy:
        print(f"\nWriting a full corrected copy to {FULL_COPY_PATH} (the original is untouched)...")
        corrected = pd.read_csv(args.out, dtype={ID_COLUMN: "str"})
        first = True
        for chunk in pd.read_csv(INPUT_PATH, chunksize=CHUNK_SIZE, dtype={ID_COLUMN: "str"}):
            merged = (chunk.drop(columns=["has_org_mention", "org_count", "mentioned_orgs"])
                      .merge(corrected, on=ID_COLUMN, how="left"))
            merged.to_csv(FULL_COPY_PATH, mode="w" if first else "a", header=first, index=False)
            first = False
        print(f"Done: {FULL_COPY_PATH}")


if __name__ == "__main__":
    main()
