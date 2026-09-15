"""ALFWorld environment tools.

The ``Act`` tool steps the *active* environment session.  The active
session is bound per-episode via a contextvar, so the same serializable
RuntimeConfig (and therefore the same AgentBundle YAML) drives every
episode — the run loop needs no per-task configuration surgery.

Usage (evaluator / runner side)::

    from benchmarks.alfworld.tools import bind_session

    with bind_session(session):
        result = await runtime.run(task)
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar

from layerevo.tools.base import tool

_active_session: ContextVar = ContextVar("alfworld_active_session", default=None)

ACT_TOOL_TARGET = "benchmarks.alfworld.tools.Act"


@contextlib.contextmanager
def bind_session(session):
    """Bind ``session`` as the active ALFWorld episode for the block."""
    token = _active_session.set(session)
    try:
        yield session
    finally:
        _active_session.reset(token)


def get_active_session():
    """Return the bound AlfWorldSession (or None outside a bound block)."""
    return _active_session.get()


def _act(action: str) -> str:
    session = _active_session.get()
    if session is None:
        raise RuntimeError(
            "No active ALFWorld session. Wrap runtime.run() in "
            "benchmarks.alfworld.tools.bind_session(session)."
        )
    obs, reward, done = session.step(action)
    parts = [obs]
    if reward >= 1.0:
        parts.append("\n[Task completed successfully]")
    elif done:
        parts.append("\n[Episode ended]")
    return "\n".join(parts)


Act = tool(
    name="Act",
    description=(
        "Execute ONE action in the ALFWorld household environment.\n"
        "Action types:\n"
        "- go to <receptacle>  (e.g. go to drawer 1)\n"
        "- take <object> from <receptacle>\n"
        "- put <object> in/on <receptacle>\n"
        "- open/close <receptacle>\n"
        "- use <object>\n"
        "- clean <object> with <receptacle>\n"
        "- heat <object> with <receptacle>\n"
        "- cool <object> with <receptacle>\n"
        "- examine <object> with <receptacle>\n"
        "- look, inventory\n"
        "- done  (call when the task is complete)\n"
        "Issue exactly one action per call."
    ),
)(_act)