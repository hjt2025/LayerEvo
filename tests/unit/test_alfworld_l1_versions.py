from recipe.alfworld.l1_versions import ALIASES, METHODS, canonical
from recipe.alfworld.queue_monitor import UNITS


def test_version_names_follow_method_parents_and_keep_legacy_aliases():
    assert canonical('v4') == 'v1.2' and METHODS['v1.2']['parent'] == 'v1'
    assert canonical('v5') == 'v0.1' and METHODS['v0.1']['parent'] == 'v0'
    assert canonical('v6') == 'v1.3' and METHODS['v1.3']['parent'] == 'v1'
    assert canonical('v1.1') == 'v1.1' and METHODS['v1.1']['parent'] == 'v1'
    for version in ('v0', 'v1', 'v2', 'v3'):
        assert canonical(version) == version
    assert all(new in UNITS for new in ALIASES.values())
