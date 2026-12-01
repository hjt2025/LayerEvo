from recipe.alfworld.text_baseline import initial_skill, system_prompt


def test_no_skill_ablation_retains_format_and_removes_strategy():
    original = system_prompt()
    prompt = system_prompt(include_initial_skill=False)
    assert initial_skill() in original
    assert initial_skill() not in prompt
    assert 'General Principles' not in prompt
    assert 'Task Types' not in prompt
    assert 'Common Mistakes' not in prompt
    assert '<think>...</think>' in prompt and '<action>...</action>' in prompt
    assert 'current admissible commands' in prompt
    assert 'Do not invent environment feedback' in prompt
