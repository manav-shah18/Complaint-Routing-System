"""
One command to run the whole product:

    python run.py                # http://127.0.0.1:8000 (or the next free port)
    python run.py --port 8080
    python run.py --no-reload    # don't restart on code changes

It does the two things people otherwise trip over before starting the server:
  1. MongoDB not running -> starts a local `mongod` with its data in
     server/database/mongo_data/ (and stops it again when you press Ctrl+C).
     Skipped if MongoDB is already up, e.g. installed as a Windows service.
  2. Port already in use -> moves to the next free port and says so.

Then it runs exactly what you'd type by hand:
    python -m uvicorn server.backend.main:app --reload
"""

import argparse
import glob
import os
import shutil
import socket
import subprocess
import sys
import time

from pymongo import MongoClient

from server.database.db import MONGO_URI

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MONGO_DATA = os.path.join(PROJECT_ROOT, "server", "database", "mongo_data")
MONGO_LOG_DIR = os.path.join(PROJECT_ROOT, "server", "database", "mongo_log")
HOST = "127.0.0.1"


def mongo_is_up(timeout_ms: int = 1500) -> bool:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=timeout_ms)
        client.admin.command("ping")
        client.close()
        return True
    except Exception:  # noqa: BLE001 - any failure means "not reachable"
        return False


def find_mongod():
    """mongod on PATH, else the newest standard Windows install."""
    found = shutil.which("mongod")
    if found:
        return found
    installs = sorted(glob.glob(r"C:\Program Files\MongoDB\Server\*\bin\mongod.exe"))
    return installs[-1] if installs else None


def start_mongo():
    """Starts a local mongod and waits for it. Returns the process, or exits with help."""
    if "127.0.0.1" not in MONGO_URI and "localhost" not in MONGO_URI:
        sys.exit(f"MongoDB at {MONGO_URI} is not reachable, and it isn't local, so it can't be started from here.")

    mongod = find_mongod()
    if mongod is None:
        sys.exit(
            "MongoDB is not running and `mongod` was not found.\n"
            "Install MongoDB Community Server (see START.md, step 3), then run this again."
        )

    os.makedirs(MONGO_DATA, exist_ok=True)
    os.makedirs(MONGO_LOG_DIR, exist_ok=True)
    print(f"MongoDB isn't running - starting it ({mongod})", flush=True)
    process = subprocess.Popen([
        mongod, "--dbpath", MONGO_DATA,
        "--logpath", os.path.join(MONGO_LOG_DIR, "mongod.log"), "--logappend",
        "--port", "27017", "--bind_ip", "127.0.0.1",
    ], stdout=subprocess.DEVNULL)

    for _ in range(30):
        if mongo_is_up(timeout_ms=1000):
            print("MongoDB is up.", flush=True)
            return process
        if process.poll() is not None:
            break
        time.sleep(0.5)
    process.terminate()
    sys.exit(
        "MongoDB failed to start. Its log is in server/database/mongo_log/mongod.log.\n"
        "Common cause: another mongod is already using that data folder."
    )


def port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((HOST, port))
            return True
        except OSError:
            return False


def pick_port(preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        if port_is_free(port):
            if port != preferred:
                print(f"Port {preferred} is in use - using {port} instead.", flush=True)
            return port
    sys.exit(f"Ports {preferred}-{preferred + 19} are all in use. Pass a free one with --port.")


def main():
    parser = argparse.ArgumentParser(description="Run the Complaint Routing System.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-reload", action="store_true", help="Don't restart the server when code changes.")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)  # the server resolves model/data paths from the project root
    mongo_process = None if mongo_is_up() else start_mongo()
    port = pick_port(args.port)

    print(f"\n  Open http://{HOST}:{port}   (API docs: http://{HOST}:{port}/docs)   Ctrl+C to stop\n", flush=True)
    try:
        import uvicorn

        uvicorn.run(
            "server.backend.main:app",
            host=HOST,
            port=port,
            reload=not args.no_reload,
            reload_dirs=[os.path.join(PROJECT_ROOT, "server"), os.path.join(PROJECT_ROOT, "client")],
        )
    finally:
        if mongo_process is not None:
            print("Stopping the MongoDB this script started.", flush=True)
            mongo_process.terminate()
            mongo_process.wait(timeout=15)


if __name__ == "__main__":
    main()
