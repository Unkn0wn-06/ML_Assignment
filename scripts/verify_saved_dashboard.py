"""Exercise the actual offline dashboard twice using a temporary copy of the local library."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from socket import socket
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

from data_centre_rl import experiment_store as store


@contextmanager
def server(library):
    with socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.headless=true",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--browser.gatherUsageStats=false",
        ],
        cwd=store.ROOT,
        env=os.environ | {"COOLING_RL_LIBRARY": str(library)},
    )
    try:
        for _ in range(100):
            try:
                if urlopen(url + "/_stcore/health", timeout=1).status == 200:
                    break
            except OSError:
                time.sleep(0.25)
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def main():
    images = store.ROOT / "artifacts/ui_redesign/20261208/saved"
    images.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as driver:
        library = Path(tmp) / "library"
        shutil.copytree(store.library(), library)
        browser = driver.chromium.launch(channel="msedge", args=["--enable-unsafe-swiftshader"])
        with server(library) as url:
            page = browser.new_page(viewport={"width": 1600, "height": 1000})
            page.goto(url)
            page.get_by_text("Simulation control room", exact=True).wait_for(timeout=60000)
            page.get_by_text("Saved Experiments", exact=True).first.click()

            def select(label, text):
                widget = (
                    page.locator('[data-testid="stSelectbox"],[data-testid="stMultiSelect"]')
                    .filter(has=page.get_by_text(label, exact=True))
                    .get_by_role("combobox")
                )
                try:
                    widget.click(timeout=15000)
                except Exception:
                    print(page.locator("body").inner_text()[:4500], flush=True)
                    raise
                page.get_by_role("option", name=text, exact=False).first.click()

            select("Experiment", "four-pilot-65897")
            page.get_by_text("four-pilot-65897d71c7b9 · Complete", exact=False).wait_for()
            page.get_by_role("button", name="Load Experiment").wait_for()
            page.locator('[data-testid="stDataFrame"] canvas').first.wait_for()
            page.screenshot(path=images / "library.png")
            with page.expect_download() as pending:
                page.get_by_text("Export experiment", exact=True).click()
            package = Path(tmp) / "pilot.zip"
            pending.value.save_as(package)
            select("Compare saved experiments", "four-pilot-65897")
            select("Compare saved experiments", "single-smoke-af7")
            page.get_by_text("Evaluation settings differ", exact=False).wait_for()
            page.get_by_text("Evaluation settings differ", exact=False).scroll_into_view_if_needed()
            page.screenshot(path=images / "cross-comparison.png")
            load_start = time.perf_counter()
            page.get_by_role("button", name="Load Experiment").click()
            page.get_by_text("Joint energy and safety benchmark", exact=False).wait_for()
            print(f"Pilot click to benchmark: {time.perf_counter() - load_start:.3f} s", flush=True)
            page.get_by_text("Mean facility power", exact=True).wait_for()
            page.locator('[data-testid="stDataFrame"] canvas').first.wait_for()
            page.screenshot(path=images / "overview.png")
            page.get_by_text("Compare controllers", exact=True).click()
            page.get_by_text("Comparison split", exact=True).wait_for()
            page.locator(".js-plotly-plot").first.wait_for()
            page.screenshot(path=images / "controllers.png")
            page.get_by_text("Diagnostics", exact=True).click()
            page.get_by_text("No model diagnostics", exact=False).wait_for()
            page.get_by_text("3D replay", exact=True).click()
            page.get_by_text("This experiment has no recorded replay", exact=False).wait_for()
            page.get_by_text("Browse Saved Experiments", exact=True).click()
            select("Experiment", "Recorded AAU cooling replay")
            page.get_by_role("button", name="Load Experiment").click()
            page.get_by_text("3D replay", exact=True).click()
            select("Replay controller", "Rule-based")
            frame = page.frame_locator("iframe[srcdoc]").first
            frame.locator("#room canvas").wait_for(timeout=60000)
            frame.locator("#step").evaluate("el=>{el.value=3;el.dispatchEvent(new Event('input'))}")
            frame.locator("#room canvas").scroll_into_view_if_needed()
            page.screenshot(path=images / "replay.png")
            page.get_by_text("Presentation Mode", exact=True).click()
            select("Default presentation experiment", "four-pilot-65897")
            page.get_by_text(
                "Viewing saved experiment — No retraining required · four-pilot-65897", exact=False
            ).wait_for()
            page.get_by_text("Overview", exact=True).click()
            page.get_by_text("Joint energy and safety benchmark", exact=False).wait_for()
            page.close()
        with server(library) as url:
            page = browser.new_page(viewport={"width": 1600, "height": 1000})
            page.goto(url)
            page.get_by_text("Joint energy and safety benchmark", exact=False).wait_for()
            assert not page.get_by_role("button", name="Run experiment").count()
            page.get_by_text("Mean facility power", exact=True).wait_for()
            page.locator('[data-testid="stDataFrame"] canvas').first.wait_for()
            page.screenshot(path=images / "presentation.png")
            page.close()
        clean = Path(tmp) / "clean"
        with server(clean) as url:
            page = browser.new_page()
            page.goto(url)
            page.get_by_text("Simulation control room", exact=True).wait_for(timeout=60000)
            page.get_by_text("Saved Experiments", exact=True).first.click()
            page.locator("input[type=file]").set_input_files(package)
            page.get_by_text("Import package", exact=True).click()
            page.get_by_role("button", name="Load Experiment").wait_for()
            imported = next(clean.glob("*/metadata.json")).parent
            assert store.meta(imported)["name"] == "four-pilot-65897d71c7b9", store.meta(imported)[
                "name"
            ]
            original = library / imported.name
            assert all(
                (imported / path.name).read_bytes() == path.read_bytes()
                for path in original.glob("*.csv")
            )
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
