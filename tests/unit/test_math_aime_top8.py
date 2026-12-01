from recipe.math_evolution.run_aime_top8 import comparison_row,select_candidates


def test_selection_freezes_four_per_mode_and_uses_validation_only():
    outcomes=[]
    for index in range(10):
        outcomes.append({'candidate':{'name':f'candidate_{index}','samples':1024,'epochs':1,
            'learning_rate':1e-5},'training':{},'standalone_validation':{'correct':200-index},
            'validation':{'correct':190+index},'aime_score':1000 if index==5 else 0})
    selected=select_candidates(outcomes,'mixed')
    assert len(selected)==8
    assert [row['candidate']['name'] for row in selected[:4]]==[
        'candidate_0','candidate_1','candidate_2','candidate_3']
    assert [row['candidate']['name'] for row in selected[4:]]==[
        'candidate_9','candidate_8','candidate_7','candidate_6']
    assert [row['mode'] for row in selected]==['standalone']*4+['combined']*4
    assert select_candidates(list(reversed(outcomes)),'mixed')==selected


def test_combined_result_compares_with_l2_and_also_reports_raw_delta():
    import pytest
    candidate={'name':'candidate_combined','mode':'combined','validation_correct':206,'candidate':{}}
    measured={'average_at_12':.7,'pass_at_12':.9,'correct':252}
    l2={'average_at_12':.72,'pass_at_12':.9}
    raw={'average_at_12':.65,'pass_at_12':.8}
    row=comparison_row(candidate,'aime2024',measured,l2,raw)
    assert row['reference']=='L2'
    assert row['delta_average_at_12']==pytest.approx(-.02)
    assert row['delta_vs_raw_average_at_12']==pytest.approx(.05)
    assert row['delta_vs_raw_pass_at_12']==pytest.approx(.1)
