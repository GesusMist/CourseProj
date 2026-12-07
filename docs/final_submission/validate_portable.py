#!/usr/bin/env python3
"""Run existing CPU tests from a source ZIP; report external-upstream skips."""

import argparse
import json
import os
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_TESTS = frozenset({
    "test_candidates.CandidateInventory.test_official_records_preserve_unknowns_and_exclude_current_slot",
    "test_candidates.CandidateInventory.test_candidate_serialization_is_deterministic_and_strict_json",
    "test_expanded_inputs.ExpandedInputTests.test_real_prepared_cohorts_preserve_scope_and_sources",
})
UPSTREAM_REASON = (
    "Requires the genuine pinned third_party/Ctrl-World Git checkout and its "
    "official source/metadata (plus twelve materialized videos for candidate inventory); source ZIP "
    "does not contain that external checkout. Use --with-upstream when installed."
)


def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test


def discover(suite_name, with_upstream=False):
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests" / suite_name))
    if loader.errors:
        raise RuntimeError("Test discovery failed:\n" + "\n".join(loader.errors))
    tests = list(flatten(suite))
    excluded = []
    for test in tests:
        if not with_upstream and test.id() in UPSTREAM_TESTS:
            excluded.append(test.id())
            method = getattr(test, test._testMethodName)
            setattr(test, test._testMethodName, unittest.skip(UPSTREAM_REASON)(method))
    if suite_name == "integration" and not with_upstream and set(excluded) != UPSTREAM_TESTS:
        raise RuntimeError("Expected upstream-only tests changed; inspect exclusions before validation")
    return unittest.TestSuite(tests), excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-upstream", action="store_true",
                        help="Run the three real-upstream checks as well; requires pinned Git checkout and data")
    parser.add_argument("--list", action="store_true", help="Discover and list tests without executing them")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    os.chdir(ROOT)
    for key, value in {
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "WANDB_MODE": "disabled", "SWANLAB_MODE": "disabled",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    }.items():
        os.environ[key] = value
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    summaries = []
    success = True
    for name in ("unit", "integration"):
        suite, excluded = discover(name, args.with_upstream)
        summary = {"suite": name, "discovered": suite.countTestCases(), "external_upstream_exclusions": excluded}
        if args.list:
            summary["tests"] = [test.id() for test in flatten(suite)]
        else:
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            summary.update(tests_run=result.testsRun, skips=[{"test": test.id(), "reason": reason}
                           for test, reason in result.skipped], failures=len(result.failures), errors=len(result.errors),
                           status="passed" if result.wasSuccessful() else "failed")
            success &= result.wasSuccessful()
        summaries.append(summary)
    print(json.dumps({"mode": "discovery_only" if args.list else "cpu_validation",
                      "upstream_tests_enabled": args.with_upstream, "suites": summaries}, indent=2))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
