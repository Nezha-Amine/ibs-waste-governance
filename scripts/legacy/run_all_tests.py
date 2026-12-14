import subprocess
import sys
import os
from datetime import datetime

SCRIPTS = [
    "scripts/test_registry.py",
    "scripts/test_governance.py",
    "scripts/test_stage_c.py",
    "scripts/test_integration.py",
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_PATH = os.path.join(BASE_DIR, "TEST_REPORT.md")


def run_script(rel_path):
    script_path = os.path.join(BASE_DIR, rel_path)
    status = "ERROR"
    exit_code = None
    stdout = ""
    stderr = ""
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=BASE_DIR,
        )
        exit_code = result.returncode
        stdout = result.stdout
        stderr = result.stderr
        status = "PASS" if exit_code == 0 else "FAIL"
    except subprocess.TimeoutExpired as e:
        status = "ERROR"
        stdout = e.stdout or ""
        stderr = e.stderr or ""
        stderr += "\n[ERROR] Script timed out after 120 seconds."
    except Exception as e:
        status = "ERROR"
        stderr = f"[ERROR] Exception while running script: {e}"
    return {
        "script": rel_path,
        "status": status,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
    }


def build_report(results, run_time):
    lines = []
    lines.append("# Blockchain PoC - Test Report")
    lines.append("")
    lines.append(f"**Run timestamp:** {run_time}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Script | Status | Exit Code |")
    lines.append("|--------|--------|-----------|")
    for r in results:
        ec = str(r["exit_code"]) if r["exit_code"] is not None else " - "
        lines.append(f"| `{r['script']}` | {r['status']} | {ec} |")
    lines.append("")
    lines.append("---")
    lines.append("")
    for r in results:
        lines.append(f"## {r['script']}")
        lines.append("")
        lines.append(f"**Status:** {r['status']}")
        ec = str(r["exit_code"]) if r["exit_code"] is not None else " - "
        lines.append(f"**Exit code:** {ec}")
        lines.append("")
        lines.append("### stdout")
        lines.append("")
        lines.append("```")
        lines.append(r["stdout"] if r["stdout"] else "(no output)")
        lines.append("```")
        lines.append("")
        lines.append("### stderr")
        lines.append("")
        lines.append("```")
        lines.append(r["stderr"] if r["stderr"] else "(no output)")
        lines.append("```")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def main():
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[run_all_tests] Starting at {run_time}")
    results = []
    for rel_path in SCRIPTS:
        print(f"[run_all_tests] Running {rel_path} ...", end=" ", flush=True)
        r = run_script(rel_path)
        results.append(r)
        print(r["status"])

    report = build_report(results, run_time)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n[run_all_tests] Report written to {REPORT_PATH}")

    print("\nSummary:")
    for r in results:
        ec = str(r["exit_code"]) if r["exit_code"] is not None else " - "
        print(f"  {r['script']:<35} {r['status']}  (exit {ec})")


if __name__ == "__main__":
    main()
