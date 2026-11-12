"""
One-time migration: copy existing complaint history from the old SQLite
database into MongoDB, so switching backends does not lose the demo history
already on disk (per the project rule against deleting existing data).

Usage:
    python -m server.database.migrate_sqlite_to_mongo
    python -m server.database.migrate_sqlite_to_mongo --sqlite-path server/database/complaints.db --mongo-db complaint_routing
"""

import argparse
import json
import os
import sqlite3

from server.database import db

JSON_COLUMNS = (
    "department_probabilities", "urgency_probabilities", "entities",
    "order_ids", "extracted_information", "explanation",
    "review_reasons", "input_quality",
)


def migrate(sqlite_path: str, mongo_db: str) -> int:
    if not os.path.exists(sqlite_path):
        print(f"No SQLite database at {sqlite_path} - nothing to migrate.")
        return 0

    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM complaints ORDER BY id ASC").fetchall()
    conn.close()

    if not rows:
        print(f"{sqlite_path} has no rows - nothing to migrate.")
        return 0

    collection = db.get_collection(mongo_db)
    counters = db.get_client()[db._resolve(mongo_db)]["counters"]

    migrated = 0
    for row in rows:
        record = dict(row)
        for column in JSON_COLUMNS:
            raw = record.get(column)
            record[column] = json.loads(raw) if raw else ([] if column in
                ("entities", "order_ids", "review_reasons") else {})

        old_id = record.pop("id")
        record["_id"] = old_id
        record["urgency_rank"] = db._URGENCY_RANK.get(record.get("urgency"), 99)

        if collection.find_one({"_id": old_id}):
            print(f"  id {old_id} already exists in MongoDB, skipping")
            continue

        collection.insert_one(record)
        migrated += 1

    # Keep the auto-increment counter ahead of every migrated id, so the next
    # complaint submitted through the live app gets a fresh, non-colliding id.
    max_id = max((int(r["id"]) for r in rows), default=0)
    counters.update_one(
        {"_id": "complaint_id"},
        {"$max": {"seq": max_id}},
        upsert=True,
    )

    print(f"Migrated {migrated} of {len(rows)} rows from {sqlite_path} "
          f"into MongoDB database '{db._resolve(mongo_db)}'.")
    print(f"Next id issued by the live app will be {max_id + 1} or higher.")
    return migrated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sqlite-path", default=os.path.join("server", "database", "complaints.db"))
    parser.add_argument("--mongo-db", default=None,
                        help="Target MongoDB database name (default: same as the live app).")
    args = parser.parse_args()
    migrate(args.sqlite_path, args.mongo_db)


if __name__ == "__main__":
    main()
