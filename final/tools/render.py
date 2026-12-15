"""Render the poster, report and slides from HTML to PDF with a headless Chromium browser.

Usage:  python final/tools/render.py poster|report|slides|all [--shot PNG]

Needs Microsoft Edge or Google Chrome. Set BROWSER to override the executable path.
--shot also saves a screenshot of the poster (for a quick visual check).
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1]
TARGETS = {
    "poster": (FINAL / "poster" / "poster.html", FINAL / "poster" / "QTIP_vLLM_poster.pdf"),
    "report": (FINAL / "report" / "report.html", FINAL / "report" / "QTIP_vLLM_report.pdf"),
    "slides": (FINAL / "slides" / "slides.html", FINAL / "slides" / "QTIP_vLLM_slides.pdf"),
}
CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]


def browser():
    if os.environ.get("BROWSER"):
        return os.environ["BROWSER"]
    for c in CANDIDATES:
        if Path(c).exists():
            return c
    for name in ("google-chrome", "chromium", "chromium-browser", "msedge"):
        if shutil.which(name):
            return shutil.which(name)
    sys.exit("No Chromium-based browser found; set BROWSER.")


def run(args):
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--allow-file-access-from-files",
                    *args], check=True, capture_output=True)


def pages(pdf):
    try:
        import pypdf
    except ImportError:
        return "?"
    return len(pypdf.PdfReader(str(pdf)).pages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=[*TARGETS, "all"])
    ap.add_argument("--shot", help="also save a poster screenshot to this PNG path")
    a = ap.parse_args()
    for name in TARGETS if a.target == "all" else [a.target]:
        html, pdf = TARGETS[name]
        run(["--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()])
        print(f"{name}: {pdf} ({pages(pdf)} pages)")
        if a.shot and name == "poster":
            run(["--hide-scrollbars", "--window-size=4608,3456", f"--screenshot={a.shot}", html.as_uri()])
            print("screenshot:", a.shot)


if __name__ == "__main__":
    main()
