# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT
"""Task boundary used by the common GRPO sampler; no trainer dependencies."""

from typing import Protocol


class GRPOEnvironment(Protocol):
    """One isolated episode created by an injected factory for each prompt.

    step returns an observation string and a done flag. score returns a finite
    scalar under 'reward', including when a sampler budget ends the episode.
    Judge information belongs in score, never in the step observation.
    close must release the episode's resources on success and on exceptions.
    """

    def step(self, response: str) -> dict: ...

    def score(self) -> dict: ...

    def close(self) -> None: ...


class GRPOPolicy(Protocol):
    """Token sampler supplied by a trainer adapter; weights stay fixed per group."""

    tokenizer: object
    max_action_tokens: int

    def generate(self, prompt_ids: list[int], max_new_tokens: int) -> list[int]: ...
