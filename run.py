#!/usr/bin/env python3
"""
run.py — orchestrator for the 5-stage VN30 price-direction pipeline.

Runs the whole pipeline, or any subset, in the correct order, with the correct
working directory and paths, as a single command. Each stage is launched as a
subprocess against its existing entry-point script — no stage module is imported
or modified.

    Stage 1  Scrape          Web_Scrape/run_backfill.py | run_incremental.py
    Stage 2  NLP             NLP/src/run_pipeline.py
    Stage 3  TA              TA_pipeline/ta_pipeline.py
    Stage 4  Feature Matrix  Feature_Matrix/feature_matrix.py
    Stage 5  Predict         Predict Pipeline/predict_pipeline.py

Dependency order: 1 -> 2, 3 is independent, (2, 3) -> 4 -> 5.

A bare `python run.py` is idempotent: every stage runs only if its output
artifacts are missing. Use --force to rebuild, or --only/--from/--to/--stages to
target a subset. See `python run.py --help` for examples.
"""

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

# Every stage runs as a subprocess with cwd = project root (Stage 4 reads
# relative paths and Stage 3's default output is cwd-relative) and with the
# active interpreter (propagates the .comp4040_proj venv to every child).
PROJECT_ROOT = Path(__file__).resolve().parent
PY = sys.executable

DEFAULT_START = "2025-01-01"
DEFAULT_END = "2026-05-26"

# Deleting this lets the NLP wrapper (which ignores --force) do a full rebuild.
NLP_CHECKPOINT = PROJECT_ROOT / "data" / "nlp" / "checkpoint_articles_scored.parquet"

ALL_STAGES = [1, 2, 3, 4, 5]
STAGE_NAMES = {
    1: "Scrape",
    2: "NLP",
    3: "TA",
    4: "Feature Matrix",
    5: "Predict",
}

# Stage N must not run until each producer here has its outputs on disk.
DEPS = {1: [], 2: [1], 3: [], 4: [2, 3], 5: [4]}


# ── Output sentinels: a stage is "already built" if its artifacts exist ────────
def _has_parquet(rel_dir: str) -> bool:
    return any((PROJECT_ROOT / rel_dir).rglob("*.parquet"))


def _exists(rel_path: str) -> bool:
    return (PROJECT_ROOT / rel_path).exists()


OUTPUTS = {
    1: lambda: _has_parquet("data/output/articles"),
    2: lambda: _exists("data/nlp/articles_nlp.parquet"),
    3: lambda: _exists("data/TA/ochlv.csv"),
    4: lambda: _exists("data/feature_matrix/feature_matrix.parquet"),
    5: lambda: _exists("data/predict/metrics.json"),
}


# ── Per-stage command builders (argv lists, cwd = project root) ────────────────
def _cmd_scrape(args: argparse.Namespace) -> list[str]:
    if args.scrape == "incremental":
        return [PY, "-m", "Web_Scrape.run_incremental",
                "--output", "data/output", "--state", "data/output/state.db"]
    # backfill (default): requires concrete start/end; falls back to the window.
    return [PY, "-m", "Web_Scrape.run_backfill",
            "--site", *args.scrape_site,
            "--start", args.scrape_start or args.start,
            "--end", args.scrape_end or args.end,
            "--output", "data/output"]


def _cmd_nlp(args: argparse.Namespace) -> list[str]:
    cmd = [PY, "NLP/src/run_pipeline.py"]
    if args.nlp_limit is not None:
        cmd += ["--limit", str(args.nlp_limit)]
    if args.enable_topics:
        cmd += ["--enable-topics"]
    elif args.enable_topics_gpt:
        cmd += ["--enable-topics-gpt"]
    elif args.enable_topics_gemini:
        cmd += ["--enable-topics-gemini"]
    return cmd


def _cmd_ta(args: argparse.Namespace) -> list[str]:
    cmd = [PY, "TA_pipeline/ta_pipeline.py",
           "--start", args.start, "--end", args.end,
           "--output", "data/TA/ochlv.csv"]  # default would land in cwd, not data/TA
    if args.tickers:
        cmd += ["--tickers", *args.tickers]
    return cmd


def _cmd_fm(args: argparse.Namespace) -> list[str]:
    cmd = [PY, "Feature_Matrix/feature_matrix.py", "--start", args.start, "--end", args.end]
    if args.macro_exclude_vn30:
        cmd += ["--macro-exclude-vn30"]
    return cmd


def _cmd_predict(args: argparse.Namespace) -> list[str]:
    return [PY, "Predict Pipeline/predict_pipeline.py",
            "--model", args.model, "--source", args.predict_source]


BUILDERS = {1: _cmd_scrape, 2: _cmd_nlp, 3: _cmd_ta, 4: _cmd_fm, 5: _cmd_predict}


# ── CLI ───────────────────────────────────────────────────────────────────────
EXAMPLES = """
examples:
  python run.py                          # idempotent: build only what's missing
  python run.py --dry-run                # show the plan, run nothing
  python run.py --force                  # rebuild every stage from scratch
  python run.py --only 5 --model xgboost # retrain just the predictor
  python run.py --from 4                 # rebuild Feature Matrix + Predict
  python run.py --only 1 --scrape incremental   # fast RSS scrape only
  python run.py --stages 3,4,5           # TA -> Feature Matrix -> Predict
"""


def _stage_list(text: str) -> list[int]:
    try:
        nums = sorted({int(x) for x in text.split(",") if x.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError("--stages expects comma-separated integers, e.g. 3,4,5")
    bad = [n for n in nums if n not in ALL_STAGES]
    if bad or not nums:
        raise argparse.ArgumentTypeError(f"--stages must be within 1..5 (got: {text})")
    return nums


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Orchestrate the 5-stage VN30 prediction pipeline.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=EXAMPLES,
    )

    sel = p.add_argument_group("stage selection (default: idempotent over all 5 stages)")
    sel.add_argument("--only", type=int, choices=ALL_STAGES, metavar="N", help="Run only stage N (1-5).")
    sel.add_argument("--from", dest="from_", type=int, choices=ALL_STAGES, metavar="A", help="Run from stage A onward.")
    sel.add_argument("--to", type=int, choices=ALL_STAGES, metavar="B", help="Run up to stage B.")
    sel.add_argument("--stages", type=_stage_list, metavar="LIST", help="Explicit set, e.g. 3,4,5.")
    sel.add_argument("--force", action="store_true",
                     help="Run selected stages unconditionally (ignore existing outputs;\nalso bypasses the NLP checkpoint).")
    sel.add_argument("--skip-existing", action="store_true",
                     help="Apply the idempotent skip even within an explicit selection.")
    sel.add_argument("--dry-run", "--list", dest="dry_run", action="store_true",
                     help="Print the resolved plan and exit without running anything.")

    scr = p.add_argument_group("scrape (stage 1)")
    scr.add_argument("--scrape", choices=["backfill", "incremental"], default="backfill",
                     help="Scrape mode when stage 1 runs (default: backfill).")
    scr.add_argument("--scrape-start", metavar="YYYY-MM-DD", help="Backfill start (default: --start).")
    scr.add_argument("--scrape-end", metavar="YYYY-MM-DD", help="Backfill end (default: --end).")
    scr.add_argument("--scrape-site", nargs="+", default=["all"], metavar="SITE", help="Sites to backfill (default: all).")

    sh = p.add_argument_group("shared / pass-through")
    sh.add_argument("--start", default=DEFAULT_START, metavar="YYYY-MM-DD",
                    help=f"Window start for TA, Feature Matrix, backfill (default: {DEFAULT_START}).")
    sh.add_argument("--end", default=DEFAULT_END, metavar="YYYY-MM-DD",
                    help=f"Window end (default: {DEFAULT_END}).")
    sh.add_argument("--tickers", nargs="+", metavar="TICKER", help="TA ticker subset (default: full VN30).")
    sh.add_argument("--nlp-limit", type=int, metavar="N", help="NLP debug row limit (stage 2).")
    topic = sh.add_mutually_exclusive_group()
    topic.add_argument("--enable-topics", action="store_true",
                       help="Enable GPT topic classification in NLP (stage 2); feeds the B5 topic feature.")
    topic.add_argument("--enable-topics-gpt", action="store_true",
                       help="Enable topic classification with OpenAI GPT.")
    topic.add_argument("--enable-topics-gemini", action="store_true",
                       help="Enable topic classification with Google Gemini.")
    sh.add_argument("--macro-exclude-vn30", action="store_true",
                    help="Feature Matrix: build macro features from non-VN30 articles only.")
    sh.add_argument("--model", choices=["logistic", "tree", "xgboost"], default="tree", help="Stage 5 model (default: tree).")
    sh.add_argument("--predict-source", choices=["auto", "local", "hf"], default="auto", help="Stage 5 data source (default: auto).")

    rob = p.add_argument_group("robustness")
    rob.add_argument("--continue-on-error", action="store_true", help="Keep going if a stage fails (default: stop).")
    rob.add_argument("--log-file", metavar="PATH", help="Tee combined stage output to a log file.")

    return p.parse_args()


def resolve_selection(args: argparse.Namespace) -> tuple[list[int], bool]:
    """Return (ordered stage numbers, explicit) where explicit means the user
    named stages (so they intend to run them even if outputs already exist)."""
    if args.only is not None:
        return [args.only], True
    if args.stages:
        return list(args.stages), True
    if args.from_ is not None or args.to is not None:
        lo, hi = args.from_ or 1, args.to or 5
        if lo > hi:
            sys.exit(f"error: --from {lo} is greater than --to {hi}")
        return list(range(lo, hi + 1)), True
    return list(ALL_STAGES), False


def should_run(num: int, args: argparse.Namespace, explicit: bool) -> bool:
    if args.force:
        return True
    if OUTPUTS[num]():
        # Outputs already exist: skip by default; an explicit selection still
        # runs (the user asked for it) unless they opted into --skip-existing.
        return explicit and not args.skip_existing
    return True


def unmet_deps(num: int, args: argparse.Namespace, planned: set[int]) -> list[int]:
    """Producer stages whose outputs are absent and that won't run this pass."""
    if num == 5 and args.predict_source != "local":
        return []  # Stage 5 can pull the feature matrix from HuggingFace
    return [p for p in DEPS[num] if p not in planned and not OUTPUTS[p]()]


def _fmt_cmd(cmd: list[str]) -> str:
    shown = ["python" if c == PY else c for c in cmd]
    return " ".join(shlex.quote(c) for c in shown)


def _fmt_dur(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def print_plan(selection: list[int], decisions: dict[int, bool], args: argparse.Namespace) -> None:
    print("\nPlanned pipeline:")
    for num in selection:
        verb = "RUN " if decisions[num] else "skip"
        reason = "" if decisions[num] else "  (outputs present)"
        print(f"  [{verb}] Stage {num} — {STAGE_NAMES[num]}{reason}")
        if decisions[num]:
            print(f"         $ {_fmt_cmd(BUILDERS[num](args))}")
    print()


def run_stage(num: int, args: argparse.Namespace, log_fh) -> tuple[int, float]:
    cmd = BUILDERS[num](args)
    bar = "=" * 70
    print(f"\n{bar}\n  STAGE {num} — {STAGE_NAMES[num]}\n{bar}")
    print(f"$ {_fmt_cmd(cmd)}\n", flush=True)

    start = time.monotonic()
    if log_fh is None:
        rc = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode
    else:
        proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_fh.write(line)
            log_fh.flush()
        rc = proc.wait()
    return rc, time.monotonic() - start


def main() -> int:
    args = parse_args()
    selection, explicit = resolve_selection(args)

    decisions = {num: should_run(num, args, explicit) for num in selection}
    planned = {num for num, run in decisions.items() if run}

    if args.dry_run:
        print_plan(selection, decisions, args)
        return 0

    # Fail fast: a stage that will run must have its upstream inputs available.
    for num in sorted(planned):
        missing = unmet_deps(num, args, planned)
        if missing:
            names = ", ".join(f"Stage {p} ({STAGE_NAMES[p]})" for p in missing)
            sys.exit(
                f"error: Stage {num} ({STAGE_NAMES[num]}) needs outputs from {names}, "
                f"which are missing and not part of this run.\n"
                f"       Include them (e.g. --from {min(missing)}) or build them first."
            )

    if not planned:
        print("Nothing to do — all selected stages already have outputs. Use --force to rebuild.")
        return 0

    if 2 in planned and args.force and NLP_CHECKPOINT.exists():
        print(f"--force: removing NLP checkpoint for a full rebuild → {NLP_CHECKPOINT.name}")
        NLP_CHECKPOINT.unlink()

    if 1 in planned and args.scrape == "backfill":
        print("WARNING: Stage 1 backfill crawls live news sites across a date range "
              "and can take a long time. Use --scrape incremental for a quick run, "
              "or --dry-run to preview.")

    log_fh = open(args.log_file, "w", encoding="utf-8") if args.log_file else None
    results: list[tuple[int, str, float]] = []
    try:
        for num in sorted(selection):
            if not decisions[num]:
                print(f"\n--- Stage {num} ({STAGE_NAMES[num]}): skipped (outputs present) ---")
                results.append((num, "skip", 0.0))
                continue
            rc, dur = run_stage(num, args, log_fh)
            status = "ok" if rc == 0 else "FAIL"
            results.append((num, status, dur))
            if rc != 0 and not args.continue_on_error:
                print(f"\nStage {num} ({STAGE_NAMES[num]}) failed (exit {rc}). Stopping.")
                break
    finally:
        if log_fh is not None:
            log_fh.close()

    print("\n" + "=" * 70 + "\n  SUMMARY\n" + "=" * 70)
    for num, status, dur in results:
        when = _fmt_dur(dur) if status != "skip" else "-"
        print(f"  Stage {num:<1} {STAGE_NAMES[num]:<15} {status:<5} {when}")
    if args.log_file:
        print(f"\n  Log written to {args.log_file}")

    failed = any(status == "FAIL" for _, status, _ in results)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
