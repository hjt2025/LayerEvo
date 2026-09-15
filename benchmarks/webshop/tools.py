"""WebShop environment tools.

Same contextvar pattern as the ALFWorld adapter: the ``Act`` tool steps the
*active* session, bound per-episode by the evaluator/runner, so one
serializable RuntimeConfig (and one AgentBundle YAML) drives every episode.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar

from layerevo.tools.base import tool

_active_session: ContextVar = ContextVar("webshop_active_session", default=None)

ACT_TOOL_TARGET = "benchmarks.webshop.tools.Act"


@contextlib.contextmanager
def bind_session(session):
    """Bind ``session`` as the active WebShop episode for the block."""
    token = _active_session.set(session)
    try:
        yield session
    finally:
        _active_session.reset(token)


def get_active_session():
    """Return the bound WebShopSession (or None outside a bound block)."""
    return _active_session.get()


def _act(action: str) -> str:
    session = _active_session.get()
    if session is None:
        raise RuntimeError(
            "No active WebShop session. Wrap runtime.run() in "
            "benchmarks.webshop.tools.bind_session(session)."
        )
    obs, reward, done = session.step(action)
    parts = [obs]
    if done:
        parts.append(f"\n[Episode ended — reward: {reward:.3f}]")
    return "\n".join(parts)


Act = tool(
    name="Act",
    description=(
        "Execute ONE action in the WebShop store.\n"
        "Action forms:\n"
        "- search[<query>]   e.g. search[blue running shoes size 10]\n"
        "- click[<button>]   e.g. click[buy now], click[item B09LF3JLM4], "
        "click[next >], click[< attribute option >]\n"
        "Issue exactly one action per call. Click 'buy now' only on a product "
        "that satisfies ALL instruction constraints."
    ),
)(_act)