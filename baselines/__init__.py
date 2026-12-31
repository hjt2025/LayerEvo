"""Isolated external skill-evolution baselines sharing the unified evaluation protocol.

Included methods (frozen-weight, single-model, empty initial skill, no L2/L3):
- WikiSkill: persistent evidence cards with gated skill proposals
- SkillOpt: bounded block-level text edits with rejected-proposal buffer and compression
- Trace2Skill: per-trajectory rule extraction with 4-way tree merge consolidation
"""
