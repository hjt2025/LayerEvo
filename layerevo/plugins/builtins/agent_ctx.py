# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
from __future__ import annotations

import sys
import uuid
from typing import TYPE_CHECKING, Any

from ..base import RuntimePlugin

if TYPE_CHECKING:
    from ...core.runtime import AgentRuntime


class AgentContextPlugin(RuntimePlugin):
    """Built-in plugin providing /agent, /project, and /home slash commands."""

    name = "_builtin.agent_ctx"
    version = "0.1.0"
    description = "Switch agent/project context and inspect AGENT_HOME"

    slash_commands: dict[str, str | None] = {
        "/agent": None,
        "/project": None,
        "/home": None,
    }

    commands = [
        {
            "name": "agent",
            "description": "Print or switch the active agent  (/agent [name])",
        },
        {
            "name": "project",
            "description": "Print or switch the active project (/project [name])",
        },
        {"name": "home", "description": "Show AGENT_HOME and current workspace path"},
    ]

    # ── helpers ────────────────────────────────────────────────────────────────

    def _current_workspace(self, runtime: "AgentRuntime"):
        """Return the Workspace attached to runtime config, or None."""
        return getattr(runtime.config, "workspace", None)

    def _restart_with_workspace(
        self,
        agent_id: str,
        project: str,
        runtime: "AgentRuntime",
        make_runtime_fn: Any,
    ) -> None:
        """Switch workspace and restart with a fresh session."""
        from layerevo.home import agent_home
        from layerevo.workspace.workspace import Workspace

        new_ws = Workspace(
            agent_id=agent_id,
            project=project,
            home=agent_home(),
            mode=None,  # CLI: full filesystem access
        )
        from layerevo.core.runtime import _runtime_workspace_to_config

        new_config = runtime.config.copy(workspace=_runtime_workspace_to_config(new_ws))
        new_sid = str(uuid.uuid4())
        if make_runtime_fn is not None:
            _new_runtime = make_runtime_fn(new_sid)
            runtime.config = new_config
        else:
            runtime.config = new_config
        runtime._new_session_id = new_sid  # type: ignore[attr-defined]
        print(
            f"Switched to agent='{agent_id}' project='{project}' → workspace: {new_ws.root}",
            file=sys.stderr,
        )

    # ── handlers ───────────────────────────────────────────────────────────────

    def _handle_agent(
        self,
        args: list[str],
        session_id: str,
        runtime: "AgentRuntime",
        make_runtime_fn: Any,
    ) -> None:
        ws = self._current_workspace(runtime)
        if not args:
            current = ws.agent_id if ws else "(unknown)"
            print(f"Agent: {current}", file=sys.stderr)
            return
        new_agent = args[0]
        current_project = ws.project if ws is not None else "default"
        self._restart_with_workspace(new_agent, current_project, runtime, make_runtime_fn)

    def _handle_project(
        self,
        args: list[str],
        session_id: str,
        runtime: "AgentRuntime",
        make_runtime_fn: Any,
    ) -> None:
        ws = self._current_workspace(runtime)
        if not args:
            current_project = ws.project if ws is not None else "default"
            print(f"Project: {current_project}", file=sys.stderr)
            return
        new_project = args[0]
        current_agent = ws.agent_id if ws else "default"
        self._restart_with_workspace(current_agent, new_project, runtime, make_runtime_fn)

    def _handle_home(
        self,
        args: list[str],
        session_id: str,
        runtime: "AgentRuntime",
        make_runtime_fn: Any,
    ) -> None:
        from layerevo.home import agent_home

        home = agent_home()
        ws = self._current_workspace(runtime)
        print(f"AGENT_HOME : {home}", file=sys.stderr)
        print(f"Agent      : {ws.agent_id if ws else '(none)'}", file=sys.stderr)
        print(f"Project    : {ws.project if ws else '(none)'}", file=sys.stderr)
        print(f"Workspace  : {ws.root if ws else '(none)'}", file=sys.stderr)
