"""Run the complete CPU suite once against the frozen user-background-study source."""
from pathlib import Path
import argparse
import datetime
import json
import os
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from causal_guidance.utils.provenance import source_digest

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-subdir", default="cpu_validation")
args = parser.parse_args()
if Path(args.output_subdir).name != args.output_subdir or args.output_subdir in (".", ".."):
    raise ValueError("Use a single new evidence directory name")
OUT = Path(__file__).parent / args.output_subdir
OUT.mkdir(exist_ok=False)
record = {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "source_digest_before": source_digest(ROOT), "gpu_inference": False, "suites": []}
for suite in ("unit", "integration"):
    command = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests/" + suite, "-v"]
    started = time.monotonic()
    log = OUT / (suite + ".txt")
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
            env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
                     PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")))
    matches = re.findall(r"Ran (\d+) tests?", log.read_text())
    record["suites"].append({"suite": suite, "command": command, "exit_code": result.returncode,
        "tests": int(matches[-1]) if matches else None, "elapsed_seconds": time.monotonic() - started,
        "log": str(log.relative_to(ROOT))})
record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
record["source_digest_after"] = source_digest(ROOT)
record["sources_unchanged"] = record["source_digest_before"] == record["source_digest_after"]
record["total_tests"] = sum(item["tests"] or 0 for item in record["suites"])
record["status"] = "passed" if record["sources_unchanged"] and all(item["exit_code"] == 0 and item["tests"] for item in record["suites"]) else "failed"
(OUT / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
if record["status"] != "passed":
    raise SystemExit(1)
