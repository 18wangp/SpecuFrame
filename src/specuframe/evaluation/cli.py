"""CLI for controlled device runs and read-only analysis of existing runs."""

from dataclasses import replace
from pathlib import Path

from .plan import load_tasks, manifest, Plan
from .report import build
from .runner import batch


def add_commands(commands):
    run = commands.add_parser("evaluate", help="Run an isolated evaluation batch")
    run.add_argument("file")
    run.add_argument("--config")
    run.add_argument("--evaluation", help="Evaluation TOML, separate from agent settings")
    run.add_argument("--output", required=True)
    run.add_argument("--tasks", nargs="+", default=[])
    run.add_argument("--repeats", type=int)
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--retry-failed", action="store_true", help="Retry failed or interrupted runs on resume"
    )
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--simulate", action="store_true", help="Synthetic harness check only")
    report = commands.add_parser("evaluate-report", help="Recompute metrics and optionally a PDF")
    report.add_argument("directory")
    report.add_argument("--reviews", help="Session-keyed CSV with human evaluations")
    report.add_argument("--pdf", action="store_true")


async def main(args, cfg, emit):
    if args.mode == "evaluate-report":
        import asyncio

        emit(await asyncio.to_thread(build, args.directory, args.reviews, args.pdf))
        return
    tasks = load_tasks(args.file, args.tasks)
    plan = Plan.load(args.evaluation)
    if args.repeats is not None:
        plan = replace(plan, repeats=args.repeats)
    if args.retry_failed and not args.resume:
        raise ValueError("--retry-failed requires --resume")
    if args.dry_run:
        emit(manifest(tasks, cfg, plan, False))
        return
    root = Path(args.output).expanduser()
    await batch(
        root,
        tasks,
        cfg,
        plan,
        simulate=args.simulate,
        resume=args.resume,
        retry_failed=args.retry_failed,
        emit=emit,
    )
    emit(build(root))
