#!/usr/bin/env python3

import subprocess, sys, textwrap

TARGET = "main.py"
PASS   = "\033[92m✔\033[0m"
FAIL   = "\033[91m✘\033[0m"

def run(label, cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    ok  = r.returncode == 0
    sym = PASS if ok else FAIL
    print(f"\n{'─'*60}")
    print(f"  {sym}  {label}")
    print(f"{'─'*60}")
    if out:
        print(textwrap.indent(out, "    "))
    else:
        print("    (no output — clean)")
    return ok

results = {}

results["pyflakes"]  = run("pyflakes  (undef names / unused imports)",
                            ["python3", "-m", "pyflakes", TARGET])

results["ruff-E-F"]  = run("ruff E/F  (errors + pyflakes rules)",
                            ["python3", "-m", "ruff", "check",
                             "--select=E,F,W", "--no-cache", TARGET])

results["ruff-C90"]  = run("ruff C90  (cyclomatic complexity, limit 12)",
                            ["python3", "-m", "ruff", "check",
                             "--select=C90",
                             "--no-cache", TARGET])

results["mypy"]      = run("mypy      (type checking, lenient)",
                            ["python3", "-m", "mypy",
                             "--ignore-missing-imports",
                             "--no-strict-optional",
                             "--allow-untyped-defs",
                             TARGET])

print(f"\n{'═'*60}")
print("SUMMARY")
print(f"{'═'*60}")
for name, ok in results.items():
    sym = PASS if ok else FAIL
    print(f"  {sym}  {name}")

all_ok = all(results.values())
print(f"\n  Overall: {'PASS' if all_ok else 'FAIL'}")
sys.exit(0 if all_ok else 1)
