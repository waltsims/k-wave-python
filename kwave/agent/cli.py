"""Thin JSON CLI over the public library interface."""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

from kwave.agent import KWaveInputError, inspect_run, plan, run

EXIT_INPUT = 2
EXIT_IO = 3
EXIT_BACKEND = 4
EXIT_SOLVER = 5


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise KWaveInputError(message, code="CLI_USAGE", field="arguments")


def main(argv=None):
    parser = Parser(prog="kwpy", description="Stateless k-Wave plan/run/inspect interface. stdout is one JSON document.")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan", help="Validate and resolve a JSON configuration without time stepping")
    p.add_argument("config")
    p = commands.add_parser("run", help="Execute into a new directory with an immutable input snapshot")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.add_argument("--events", help="Write JSONL progress to a new file instead of stderr")
    p = commands.add_parser("inspect", help="Verify and inspect saved outputs")
    p.add_argument("directory")
    commands.add_parser("docs", help="Return the packaged agent guide")
    envelope = {"status": "ok", "step": "", "result": {}, "derived": {}, "warnings": [], "errors": []}
    exit_code = 0
    diagnostics = io.StringIO()
    try:
        args = parser.parse_args(argv)
        envelope["step"] = args.command
        with contextlib.redirect_stdout(diagnostics):
            if args.command == "plan":
                doc = plan(args.config).to_dict()
                envelope.update(result=doc, derived=doc["derived"], warnings=doc["warnings"])
            elif args.command == "run":
                with contextlib.ExitStack() as stack:
                    stream = stack.enter_context(open(args.events, "x")) if args.events else sys.stderr

                    def emit(event):
                        stream.write(json.dumps(event, allow_nan=False) + "\n")
                        stream.flush()

                    manifest = run(args.config, args.out, progress_callback=emit)
                envelope.update(result=manifest, warnings=manifest["warnings"])
            elif args.command == "inspect":
                manifest = inspect_run(args.directory)
                envelope.update(result=manifest, warnings=manifest["warnings"])
            else:
                envelope["result"] = {"guide": Path(__file__).with_name("guide.md").read_text()}
        if envelope["warnings"]:
            envelope["status"] = "warning"
    except KWaveInputError as exc:
        envelope.update(status="error", errors=[exc.to_dict()])
        exit_code = EXIT_BACKEND if exc.code == "BACKEND_UNAVAILABLE" else EXIT_INPUT
    except (OSError, UnicodeError) as exc:
        envelope.update(status="error", errors=[{"code": "IO_ERROR", "message": str(exc)}])
        exit_code = EXIT_IO
    except (json.JSONDecodeError, KeyError) as exc:
        envelope.update(status="error", errors=[{"code": "INVALID_DOCUMENT", "message": str(exc)}])
        exit_code = EXIT_INPUT
    except Exception as exc:
        envelope.update(status="error", errors=[{"code": "SIMULATION_ERROR", "message": str(exc)}])
        exit_code = EXIT_SOLVER
    finally:
        for line in diagnostics.getvalue().splitlines():
            sys.stderr.write(json.dumps({"event": "diagnostic", "message": line}) + "\n")
    print(json.dumps(envelope, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
