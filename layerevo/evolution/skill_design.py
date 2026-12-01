# Copyright 2026 LayerEvo Contributors
# SPDX-License-Identifier: MIT

SKILL_DESIGN = '''A skill is a reusable operating procedure for a recurring task or subtask.
Design each skill so another executor can follow it from the stated starting conditions
to an observable result. Its claimed scope determines the required procedural coverage.

Shared design principles
1. Applicability and boundaries. State the recognizable goal and current-state conditions
that trigger the skill, including conditions requiring a different procedure.
2. Preconditions and state. Specify required inputs, access, resources or prior subgoals.
Explain what must be observed before taking a dependent action.
3. Ordered procedure. Cover the necessary subgoals within the stated scope. Each step
identifies the relevant observation or action, its purpose and the condition for advancing.
Use conditional branches when different observed states require different actions.
4. State tracking. Preserve the facts needed by later steps, such as acquired inputs,
checked resources, completed transformations and remaining work.
5. Completion. Define success through observable task or subtask postconditions. Separate
successful completion, a bounded unsuccessful attempt and switching recovery strategies.
6. Recovery. Identify the failed condition, an evidence-supported diagnostic check and
a concrete alternative action. Label unverified remedies as hypotheses.
7. Transfer and evidence. Parameterize entities, locations and values from the current
task. Ground successful procedures and corrections in the supplied training observations.

For example, a reusable batch-processing skill can specify the input set and operation,
check that each input is available, process each pending item, verify its output, record
completed items, recover a failed item through a stated diagnostic, and finish when the
required output set passes the task's checks. Domain-specific actions come from evidence.

Library-level design
Preserve effective procedures and prioritize missing supported capabilities. A successful
trajectory can supply a full procedure even when no failure needs correction. Treat the
actual skill entries as the source of truth about library contents. An empty library has
no existing procedures to preserve. Use no_op when the supplied evidence cannot justify
a transferable addition or correction, or when existing entries already cover it.

Quality audit
Check whether a fresh executor has enough information to choose, execute and verify each
procedure. Identify unsupported claims, missing essential transitions, ambiguous recovery,
contradictory conditions and scope exceeding the described steps. Review library coverage
as well as individual entries. Judge operational content in addition to schema validity.'''
