"""Library-first, stateless agent interface.

Use plan(config), run(config_or_plan, out), and inspect_run(out).
See the packaged guide with: kwpy docs
"""

from kwave.agent.artifacts import inspect_run, run
from kwave.agent.config import ResolvedSimulation, plan
from kwave.errors import KWaveInputError, KWaveWarning

__all__ = ["plan", "run", "inspect_run", "ResolvedSimulation", "KWaveInputError", "KWaveWarning"]
