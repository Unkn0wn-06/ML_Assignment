"""Check the real dashboard with a temporary library and no training or model fitting."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright
from verify_saved_dashboard import server

from data_centre_rl import experiment_store as store


def capture(out):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        library = Path(tmp) / "library"
        original = store.record("ca3b5acad0fa42209979d2c3493539dd")
        shutil.copytree(original, library / original.name)
        with server(library) as url:
            browser = pw.chromium.launch(channel="msedge", args=["--enable-unsafe-swiftshader"])
            page = browser.new_page(viewport={"width": 1580, "height": 1080})
            page.set_default_timeout(30000)
            page.goto(url)

            def select(label, value):
                slot = page.locator('[data-testid="stSelectbox"]').filter(
                    has=page.get_by_text(label, exact=True)
                )
                slot.get_by_role("combobox").click()
                page.get_by_role("option", name=value, exact=True).click()

            def settled():
                page.wait_for_function("!document.querySelector('[data-stale=\"true\"]')")
                assert not page.locator('[data-testid="stException"]').count()

            def snap(name):
                settled()
                page.locator('[data-testid="stMain"]').evaluate("el=>el.scrollTop=0")
                page.screenshot(path=out / (name + ".png"), animations="disabled")
                print(name, flush=True)

            frame = page.frame_locator("iframe[srcdoc]").first
            frame.locator("#step").wait_for(timeout=60000)
            snap("home")
            assert frame.locator("#compare").is_disabled()
            select("Compare with", "DQN")
            frame.locator("#duel").get_by_text("B · DQN").wait_for()
            frame.locator("#step").evaluate("e=>{e.value=7;e.dispatchEvent(new Event('input'))}")
            frame.locator("#duel").get_by_text("Step 7", exact=True).wait_for()
            frame.locator("#compare").uncheck()
            assert frame.locator("#duel").is_hidden()
            frame.locator("#compare").check()
            frame.locator("#reset").click()
            frame.locator("#play").click()
            frame.get_by_role("button", name="Pause replay").wait_for()
            frame.locator("#play").click()
            frame.locator("#speed").select_option(label="4×")
            frame.get_by_role("button", name="LOOP", exact=True).click()
            assert frame.locator("#loop").is_visible()
            frame.get_by_role("button", name="PLAN", exact=True).click()
            frame.get_by_role("button", name="3D", exact=True).click()
            frame.locator("#home").click()
            frame.locator("#step").evaluate("e=>{e.value=7;e.dispatchEvent(new Event('input'))}")
            frame.locator("#reset").click()
            frame.locator("#step").evaluate(
                "e=>{e.value=e.max-1;e.dispatchEvent(new Event('input'))}"
            )
            frame.locator("#speed").select_option(label="4×")
            frame.locator("#play").click()
            frame.get_by_role("button", name="Play replay").wait_for()
            assert frame.locator("#step").input_value() == frame.locator("#step").get_attribute(
                "max"
            )
            frame.locator("#step").evaluate("e=>{e.value=7;e.dispatchEvent(new Event('input'))}")
            snap("home_compare")
            select("Compare with", "SARSA")
            frame.locator("#duel").get_by_text("B · SARSA").wait_for()
            # Isolated DOM fixture for unequal termination lengths and WebGL fallback.
            html = page.locator("iframe[srcdoc]").first.get_attribute("srcdoc")
            import re

            match = re.search(
                r'<script id="payload" type="application/json">(.*?)</script>', html, re.DOTALL
            )
            payload = json.loads(match[1])
            payload["frames"] = payload["frames"][:3]
            payload["frames"][-1]["terminated"] = True
            fixture = browser.new_page()
            fixture.set_content(html[: match.start(1)] + json.dumps(payload) + html[match.end(1) :])
            fixture.locator("#step").evaluate("e=>{e.value=4;e.dispatchEvent(new Event('input'))}")
            assert (
                fixture.locator("#ended").is_visible()
                and "Thermal termination" in fixture.locator("#duel").inner_text()
            )
            fixture.close()
            fixture = browser.new_page()
            fixture.set_content(
                html.replace(
                    "room=buildRoom(", "throw new Error('test WebGL unavailable');room=buildRoom("
                )
            )
            fixture.get_by_text("3D view unavailable").wait_for()
            fixture.get_by_role("button", name="LOOP", exact=True).click()
            assert fixture.locator("#loop").is_visible()
            fixture.close()
            for dest, expected, file in [
                ("Dataset & Surrogate", "Median interval", "dataset"),
                ("Controllers", "Learned policies", "controllers"),
                ("Training", "Training evidence", "training"),
                ("Compare", "Matched runs", "compare_development"),
                ("Diagnostics", "Held-out target", "diagnostics"),
                ("About", "Energy-efficient cooling under a thermal limit", "about"),
            ]:
                page.get_by_text(dest, exact=True).first.click()
                page.get_by_text(expected, exact=True).first.wait_for()
                snap(file)
                if dest == "Compare":
                    page.get_by_text("84 / 84", exact=True).wait_for()
                    select("Evaluation partition", "Final · 100% IT load")
                    page.get_by_text("21 / 21", exact=True).wait_for()
                    snap("compare_final")
                    page.get_by_text("Controller and run filters", exact=True).click()
                    page.get_by_role("button", name="Clear controllers").click()
                    page.get_by_text("0 / 21", exact=True).wait_for()
                    page.get_by_role("button", name="Select all controllers").click()
                    page.get_by_text("21 / 21", exact=True).wait_for()
                    with page.expect_download() as download:
                        page.get_by_text("Export filtered runs", exact=True).click()
                    import pandas as pd

                    assert len(pd.read_csv(download.value.path())) == 21
            page.get_by_text("Saved Experiments", exact=True).first.click()
            page.get_by_role("button", name="Load Experiment").wait_for()
            snap("saved_experiments")
            page.get_by_role("button", name="Load Experiment").click()
            page.get_by_text("Viewing saved experiment", exact=False).first.wait_for()
            page.get_by_text("Presentation Mode", exact=True).click()
            page.get_by_text("Default presentation experiment", exact=True).wait_for()
            assert not page.get_by_text("Confirm research execution", exact=True).count()
            browser.close()


if __name__ == "__main__":
    os.environ.setdefault("PYTHONPATH", str((Path.cwd() / "src").resolve()))
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("artifacts/ui_redesign/20261208"))
    capture(parser.parse_args().out)
