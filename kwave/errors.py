"""Machine-readable diagnostics shared by Python callers and command-line tools."""

import json
import subprocess


class KWaveInputError(ValueError):
    """Invalid input, retaining compatibility with existing ValueError handlers."""

    def __init__(
        self,
        message,
        *,
        code="INVALID_INPUT",
        field="",
        value=None,
        constraint="",
        suggestion="Correct the indicated input and plan again.",
    ):
        super().__init__(message)
        self.code = code
        self.field = field
        self.value = value
        self.constraint = constraint or message
        self.suggestion = suggestion

    def to_dict(self):
        value = self.value
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            value = repr(value)
        return dict(
            code=self.code, field=self.field, value=value, constraint=self.constraint, suggestion=self.suggestion, message=str(self)
        )


class KWaveWarning(UserWarning):
    """A non-fatal simulation diagnostic with a stable code and field."""

    def __init__(self, message, *, code="SIMULATION_WARNING", field=""):
        super().__init__(message)
        self.code = code
        self.field = field

    def to_dict(self):
        return dict(code=self.code, field=self.field, message=str(self))


def warning_record(message):
    if isinstance(message, KWaveWarning):
        return message.to_dict()
    return {"code": "SIMULATION_WARNING", "message": str(message)}


def error_record(error):
    if isinstance(error, KWaveInputError):
        return error.to_dict()
    if isinstance(error, subprocess.CalledProcessError):
        detail = (error.stderr or error.stdout or str(error)).strip()
        return {
            "code": "BACKEND_UNAVAILABLE" if error.returncode == 127 else "BACKEND_FAILED",
            "message": f"Backend exited with status {error.returncode}: {detail}",
            "returncode": error.returncode,
            "stdout": error.stdout or "",
            "stderr": error.stderr or "",
        }
    if isinstance(error, FloatingPointError):
        code = "NONFINITE_RESULT"
    elif isinstance(error, OSError):
        code = "IO_ERROR"
    else:
        code = "SIMULATION_ERROR"
    return {"code": code, "message": str(error)}
