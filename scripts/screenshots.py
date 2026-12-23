"""Capture README screenshots from a running app.

    pip install playwright && python -m playwright install chromium   # or use an installed Chrome
    python scripts/screenshots.py http://localhost:8000
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
HIGH = {"Pregnancies": "6", "Glucose": "175", "BloodPressure": "80", "SkinThickness": "38",
        "Insulin": "", "BMI": "38.5", "DiabetesPedigreeFunction": "0.9", "Age": "52"}
LOW = {"Pregnancies": "1", "Glucose": "92", "BloodPressure": "68", "SkinThickness": "22",
       "Insulin": "80", "BMI": "23.4", "DiabetesPedigreeFunction": "0.25", "Age": "27"}


def fill(page, values):
    for name, value in values.items():
        page.fill(f"#{name}", value)
    page.click("button[type=submit]")
    page.wait_for_selector(".verdict, .alert")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception:
            browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 860})
        page.goto(BASE)
        page.screenshot(path=OUT / "home.png", full_page=True)
        fill(page, HIGH)
        page.screenshot(path=OUT / "result-high-risk.png", full_page=True)
        page.goto(BASE)
        fill(page, LOW)
        page.screenshot(path=OUT / "result-low-risk.png", full_page=True)
        page.goto(BASE)
        fill(page, {**HIGH, "Glucose": "1400", "BMI": "4", "Pregnancies": "2.5", "Age": ""})
        page.screenshot(path=OUT / "validation-errors.png", full_page=True)
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        mobile.goto(BASE)
        fill(mobile, HIGH)
        mobile.locator("#result").screenshot(path=OUT / "mobile-result.png")
        dark = browser.new_page(viewport={"width": 1280, "height": 860}, color_scheme="dark")
        dark.goto(BASE)
        fill(dark, HIGH)
        dark.screenshot(path=OUT / "dark-mode.png", full_page=True)
        browser.close()
    print("Saved screenshots to", OUT)


if __name__ == "__main__":
    main()
