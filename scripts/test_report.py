"""Run pytest with JUnit XML output and convert it to docs/test_report.md.

    python -m scripts.test_report            # all tests (slow ones load models)
    python -m scripts.test_report --fast     # skip tests marked slow
Every row comes from the XML produced by the actual run; nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import xml.etree.ElementTree as ET

from common.config import resolve

EXPECT = {
    "test_phase1": "Transformer internals behave as specified (shapes, masks, gradients, generation)",
    "test_phase2": "Ingestion, chunking, metadata, retrieval, citation validation and fallback behave as specified",
    "test_phase3": "Dataset format/size, no leakage, prompt masking, LoRA config and adapter reload work",
    "test_integration": "End-to-end Copilot answers, refuses and logs correctly",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    xml = resolve("results/logs/pytest_junit.xml")
    cmd = [sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}"] + (["-m", "not slow"] if a.fast else [])
    t0 = dt.datetime.now()
    proc = subprocess.run(cmd, cwd=resolve("."), capture_output=True, text=True)
    (resolve("results/logs/pytest_output.txt")).write_text(proc.stdout + proc.stderr, encoding="utf-8")
    root = ET.parse(xml).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    rows = []
    for tc in suite.iter("testcase"):
        mod = tc.get("classname", "").split(".")[-1]
        name = tc.get("name")
        if tc.find("failure") is not None or tc.find("error") is not None:
            el = tc.find("failure") if tc.find("failure") is not None else tc.find("error")
            res, detail = "FAIL", (el.get("message") or "")[:120].replace("|", "/")
        elif tc.find("skipped") is not None:
            res, detail = "SKIPPED", (tc.find("skipped").get("message") or "")[:120].replace("|", "/")
        else:
            res, detail = "PASS", ""
        rows.append((mod, name, res, float(tc.get("time", 0)), detail))
    n = {k: sum(r[2] == k for r in rows) for k in ("PASS", "FAIL", "SKIPPED")}
    lines = [f"# Test report\n", f"Run: {t0:%Y-%m-%d %H:%M}, command: `{' '.join(['python'] + cmd[1:])}`  ",
             f"Result: **{n['PASS']} passed, {n['FAIL']} failed, {n['SKIPPED']} skipped** "
             f"(raw output: `results/logs/pytest_output.txt`, JUnit XML: `results/logs/pytest_junit.xml`).\n",
             "| Module | Test | Expected outcome | Actual | Time (s) | Error details |", "|---|---|---|---|---|---|"]
    for mod, name, res, t, det in rows:
        lines.append(f"| {mod} | `{name}` | {EXPECT.get(mod, '')} | {res} | {t:.2f} | {det} |")
    (resolve("docs/test_report.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{n} -> docs/test_report.md")


if __name__ == "__main__":
    main()
