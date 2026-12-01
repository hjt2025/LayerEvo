"""Method versions follow algorithm ancestry rather than queue order."""

ALIASES = {'v4': 'v1.2', 'v5': 'v0.1', 'v6': 'v1.3'}
METHODS = {
    'v0': {'parent': None, 'method': 'paired reflection and structured skill entries'},
    'v0.1': {'parent': 'v0', 'method': 'complete task operation handbook'},
    'v1': {'parent': None, 'method': 'per-task online reflection and accumulated experience memory'},
    'v1.1': {'parent': 'v1', 'method': 'full epoch roll, then reflection and serial skill updates'},
    'v1.2': {'parent': 'v1', 'method': 'intermediate explanation documents before reflection'},
    'v1.3': {'parent': 'v1', 'method': 'direct reflection to skill, with per-update validation'},
    'v1.4': {'parent': 'v1.1', 'method': 'full epoch roll and serial updates; no validation; test after every epoch'},
    'v1.5': {'parent': 'v1', 'method': 'per-task online updates; no validation; test after every epoch'},
    'v1.6': {'parent': 'v1.1', 'method': 'full epoch roll; 24000-character skills; epoch-level test selection'},
    'v1.7': {'parent': 'v1.1', 'method': '57 train+val tasks; full epoch roll; 24000-character skills; epoch-level test selection'},
    'v1.7.1': {'parent': 'v1.7', 'method': 'continue retained v1.7 state and memory through epochs 4..6'},
    'v1.7.2': {'parent': 'v1.7', 'method': 'whole epoch memory organization and one skill edit cycle per epoch'},
    'v1.7.3': {'parent': 'v1.7.2', 'method': 'repair missing outline assignments without rejecting the whole epoch'},
    'v1.8': {'parent': 'v1.5', 'method': '57 train+val tasks; per-task online updates; 2400-character skills; no validation or rollback'},
    'v1.9': {'parent': 'v1.1', 'method': 'full epoch roll; coherent three-part operating guide; validation rollback'},
    'v1.9.1': {'parent': 'v1.9', 'method': '57 train+val tasks; 24000-character coherent three-part guide; epoch test rollback'},
    'v1.9.2': {'parent': 'v1.9', 'method': 'whole-epoch memory; persistent procedure catalog; one three-part guide per epoch; validation rollback'},
    'v1.9.3': {'parent': 'v1.9.2', 'method': '57 train+val tasks; whole-epoch catalog guide; 24000 characters; epoch test rollback'},
    'v2': {'parent': None, 'method': 'SkillOpt-style document editing'},
    'v3': {'parent': None, 'method': 'WikiSkill-style wiki maintenance and skill proposal'},
}


def canonical(version):
    return ALIASES.get(version, version)
