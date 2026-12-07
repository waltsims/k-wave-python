"""JSON CLI over the public library interface."""

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

from kwave.agent import KWaveInputError, plan, run
from kwave.errors import error_record

EXIT_INPUT = 2
EXIT_IO = 3
EXIT_BACKEND = 4
EXIT_SOLVER = 5


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise KWaveInputError(message, code="CLI_USAGE", field="arguments")


def _build_parser():
    parser = Parser(
        prog="kwpy",
        description="Plan and run k-Wave acoustic simulations.",
        epilog=Path(__file__).with_name("help.txt").read_text(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan", help="Validate and resolve a JSON configuration without time stepping")
    planning.add_argument("config")
    planning.add_argument("--array-dir", help="Directory for inline arrays (default: <config stem>.arrays)")
    execution = commands.add_parser("run", help="Execute a config into a new output directory")
    execution.add_argument("config")
    execution.add_argument("--out", required=True)
    execution.add_argument("--events", help="Write JSONL progress to a new file instead of stderr")
    return parser


def _write_event(stream, event):
    stream.write(json.dumps(event, allow_nan=False) + "\n")
    stream.flush()


def _run_command(args):
    with contextlib.ExitStack() as stack:
        stream = stack.enter_context(open(args.events, "x")) if args.events else sys.stderr
        return run(args.config, args.out, progress_callback=_event_writer(stream))


def _dispatch(args):
    if args.command == "plan":
        resolved = plan(args.config, array_dir=args.array_dir)
        return resolved.to_dict(), resolved.warnings
    manifest = _run_command(args)
    return manifest, manifest["warnings"]


def _classify_error(error):
    record = error_record(error)
    if record["code"] == "BACKEND_UNAVAILABLE":
        return record, EXIT_BACKEND
    if isinstance(error, KWaveInputError):
        return record, EXIT_INPUT
    return record, EXIT_IO if isinstance(error, OSError) else EXIT_SOLVER


def _event_writer(stream):
    last_progress = float("-inf")

    def emit(event):
        nonlocal last_progress
        if event["event"] == "progress":
            now = time.monotonic()
            if event["step"] not in (1, event["total"]) and now - last_progress < 0.1:
                return
            last_progress = now
        _write_event(stream, event)

    return emit


def main(argv=None):
    parser = _build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        parser.print_help()
        return 0
    envelope = {"status": "ok", "step": "", "result": {}, "warnings": [], "errors": []}
    exit_code = 0
    diagnostics = io.StringIO()
    try:
        args = parser.parse_args(argv)
        envelope["step"] = args.command
        with contextlib.redirect_stdout(diagnostics):
            envelope["result"], envelope["warnings"] = _dispatch(args)
        if envelope["warnings"]:
            envelope["status"] = "warning"
    except Exception as exc:
        error, exit_code = _classify_error(exc)
        envelope.update(status="error", warnings=getattr(exc, "kwave_warnings", []), errors=[error])
    finally:
        for line in diagnostics.getvalue().splitlines():
            _write_event(sys.stderr, {"event": "diagnostic", "message": line})
    print(json.dumps(envelope, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
