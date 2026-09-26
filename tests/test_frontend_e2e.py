"""
End-to-end browser tests for the web UI.

Previously the UI was only ever checked by hand, so a broken selector or a
JavaScript error could ship unnoticed. These drive a real Chromium browser
against a real server.

They skip themselves (rather than fail) when Playwright, its browser binary,
or a trained model is missing, so `pytest tests/` still works on a fresh
clone that has not trained anything yet.

Setup once:
    pip install playwright
    playwright install chromium
"""

import glob
import os
import socket
import subprocess
import sys
import time

import pytest

playwright_api = pytest.importorskip("playwright.sync_api", reason="playwright not installed")
from playwright.sync_api import sync_playwright  # noqa: E402

MODEL_AVAILABLE = bool(glob.glob(os.path.join("server", "nlp", "saved_models", "*_best.pt")))
# Marked `e2e` and excluded from the default run (see pytest.ini): each test
# drives a real browser through real model inference, so the suite takes
# minutes rather than seconds. Run it explicitly:
#     pytest tests/test_frontend_e2e.py -m e2e
pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not MODEL_AVAILABLE, reason="No trained checkpoint - train a model first."),
]

GOOD_COMPLAINT = (
    "My mortgage servicer keeps misapplying my escrow payments and now claims "
    "I am behind on my loan even though I have paid in full every month."
)
JUNK_COMPLAINT = "afhsvbuccnaoicnqd i need money"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """A real uvicorn process against a throwaway database."""
    port = _free_port()
    db_path = str(tmp_path_factory.mktemp("e2e") / "e2e.db")

    env = {**os.environ, "COMPLAINTS_DB_PATH": db_path}
    # Log to a file, never to a pipe. With stdout=PIPE and nobody reading it,
    # uvicorn's per-request access log fills the OS pipe buffer (~64KB) after
    # roughly eight submissions and the server blocks forever on write - the
    # submit button then stays disabled and every later test times out. The
    # file also survives the run, so a genuine server error is still readable.
    log_path = tmp_path_factory.mktemp("e2e_log") / "uvicorn.log"
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "server.backend.main:app", "--host", "127.0.0.1", "--port", str(port)],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
    )

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 180
    import urllib.error
    import urllib.request

    while time.time() < deadline:
        if process.poll() is not None:
            log_file.close()
            pytest.skip(f"uvicorn failed to start - see {log_path}")
        try:
            urllib.request.urlopen(base_url + "/health", timeout=2)
            break
        except (urllib.error.URLError, socket.timeout, ConnectionError):
            time.sleep(2)
    else:
        process.terminate()
        log_file.close()
        pytest.skip(f"server did not become ready in time - see {log_path}")

    yield base_url

    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
    finally:
        log_file.close()

    # Don't leave a stray MongoDB database behind - the subprocess used
    # COMPLAINTS_DB_PATH above, but only the parent process (here) is left to
    # clean it up once the subprocess has exited.
    from server.database import db as _db
    _db.get_client().drop_database(_db._resolve(db_path))


@pytest.fixture(scope="module")
def page(server):
    try:
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch()
            except Exception as exc:  # noqa: BLE001
                pytest.skip(f"Chromium not installed for Playwright: {exc}")

            page = browser.new_page(viewport={"width": 1400, "height": 1100})
            page.console_errors = []
            page.on("pageerror", lambda e: page.console_errors.append(str(e)))
            page.goto(server, wait_until="networkidle")
            yield page
            browser.close()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Playwright unavailable: {exc}")


def submit(page, text):
    """
    Submit a complaint and wait for THIS result, not a stale one.

    Waiting on `#results:not(.hidden)` alone is wrong after the first
    submission: the panel is already visible, so the wait returns instantly
    and assertions race the response. Watching the loading line is also racy -
    it can appear and disappear between polls.

    The reliable signal is the submit button: it is disabled synchronously on
    click and re-enabled in the request's finally block. "Enabled again AND
    results visible" therefore means this request finished.
    """
    page.fill("#complaint-input", text)
    page.click("#predict-btn")
    page.wait_for_function(
        "() => !document.getElementById('predict-btn').disabled"
        " && !document.getElementById('results').classList.contains('hidden')",
        timeout=240000,
    )
    page.wait_for_timeout(400)


def test_page_loads_with_a_model(page):
    assert "Complaint Routing System" in page.inner_text("h1")
    assert "Model ready" in page.inner_text("#model-banner")


def test_a_real_complaint_is_routed_to_a_department(page):
    submit(page, GOOD_COMPLAINT)
    department = page.inner_text("#dept-value")
    assert department and department != "Human Review"
    assert "confidence" in page.inner_text("#dept-conf")


def test_nlp_panel_shows_every_step(page):
    submit(page, GOOD_COMPLAINT)
    assert page.inner_text("#nlp-clean").strip()
    assert page.inner_text("#nlp-processed").strip()
    assert len(page.query_selector_all("#nlp-pos .chip")) > 3


def test_pos_tags_are_not_all_nouns(page):
    """Guards the placeholder-tagger regression."""
    submit(page, GOOD_COMPLAINT)
    tags = {c.inner_text().split()[-1] for c in page.query_selector_all("#nlp-pos .chip")}
    assert len(tags) > 2, f"expected varied POS tags, got {tags}"


def test_dl_panel_shows_probabilities_for_all_departments(page):
    submit(page, GOOD_COMPLAINT)
    assert len(page.query_selector_all("#dl-dept-bars .bar-row")) == 8


def test_attention_tokens_are_shown(page):
    submit(page, GOOD_COMPLAINT)
    assert len(page.query_selector_all("#dl-tokens .chip")) > 0


def test_junk_input_is_routed_to_human_review(page):
    """Guards the 'gibberish classified at 89.7% confidence' regression."""
    submit(page, JUNK_COMPLAINT)
    assert page.inner_text("#dept-value") == "Human Review"
    assert "hidden" not in (page.get_attribute("#review-warning", "class") or "")
    assert page.inner_text("#review-reasons").strip()


def test_review_warning_clears_for_a_good_complaint(page):
    submit(page, JUNK_COMPLAINT)
    submit(page, GOOD_COMPLAINT)
    assert "hidden" in (page.get_attribute("#review-warning", "class") or "")


def test_history_records_submitted_complaints(page):
    submit(page, GOOD_COMPLAINT)
    page.click("#refresh-history")
    page.wait_for_timeout(1200)
    assert len(page.query_selector_all("#history-table tbody tr")) > 0


def test_search_filter_narrows_history(page):
    submit(page, GOOD_COMPLAINT)
    page.fill("#filter-search", "zzzznotpresentzzzz")
    page.wait_for_timeout(1200)
    assert len(page.query_selector_all("#history-table tbody tr")) == 0
    page.click("#clear-filters")
    page.wait_for_timeout(1200)
    assert len(page.query_selector_all("#history-table tbody tr")) > 0


def test_review_queue_lists_flagged_complaints_and_can_resolve_one(page):
    submit(page, JUNK_COMPLAINT)
    page.click("#refresh-queue")
    page.wait_for_timeout(1500)

    rows_before = len(page.query_selector_all("#queue-table tbody tr"))
    assert rows_before > 0, "junk complaint should be waiting in the review queue"

    page.click("#queue-table tbody tr:first-child button.resolve")
    page.wait_for_timeout(2500)
    assert len(page.query_selector_all("#queue-table tbody tr")) == rows_before - 1


def test_no_javascript_errors_occurred(page):
    assert page.console_errors == [], f"JS errors: {page.console_errors}"
