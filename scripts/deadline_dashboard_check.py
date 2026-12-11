"""Verify live Streamlit evidence views and save local screenshots."""

import argparse
import os
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import sleep
from urllib.request import urlopen

from playwright.sync_api import sync_playwright


@contextmanager
def local_dashboard():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with (Path("artifacts/ui_redesign/20261208") / "dashboard_capture.log").open("w") as log:
        server = subprocess.Popen(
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
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ | {"PYTHONPATH": str(Path("src").resolve())},
        )
        try:
            for _ in range(60):
                try:
                    with urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    sleep(1)
            yield url
        finally:
            server.terminate()
            server.wait(timeout=15)


def check(ready):
    out = Path("artifacts/ui_redesign/20261208")
    with local_dashboard() as url, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1550, "height": 1000})
        page.goto(url, timeout=90000)
        page.get_by_text("Simulation control room", exact=True).wait_for(timeout=90000)
        page.get_by_text("Compare", exact=True).first.click()
        page.get_by_text("84 / 84", exact=True).wait_for()
        if ready:
            page.screenshot(path=out / "deadline_development.png")
            page.get_by_text("Development · four V2 folds", exact=True).last.click()
            page.get_by_role("option", name="Final · 100% IT load").click()
            page.get_by_text("21 / 21", exact=True).wait_for()
            page.screenshot(path=out / "deadline_final.png")
        assert not page.locator('[data-testid="stException"]').count()
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ready", action="store_true")
    check(p.parse_args().ready)
