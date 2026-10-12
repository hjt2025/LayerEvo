from recipe.math_evolution.watch_capacity import CapacityController


def metrics(kv=0.35, running=8, waiting=0, preemptions=100):
    return {'kv_cache_usage_perc':kv,'num_requests_running':running,
            'num_requests_waiting':waiting,'num_preemptions_total':preemptions}


def test_low_cache_restores_concurrency_after_three_checks():
    controller=CapacityController()
    assert controller.recommend(8,metrics(),300)[0]==8
    assert controller.recommend(8,metrics(),330)[0]==8
    assert controller.recommend(8,metrics(),360)[0]==12


def test_restore_waits_for_cooldown_and_respects_upper_limit():
    controller=CapacityController(last_change=300)
    for now in (330,360,390,420,450):
        assert controller.recommend(16,metrics(kv=0.4,running=16),now)[0]==16
    assert controller.recommend(16,metrics(kv=0.4,running=16),480)[0]==20
    for now in (660,690,720):
        assert controller.recommend(20,metrics(kv=0.4,running=20),now)[0]==20


def test_high_cache_reduces_limit_and_does_not_repeatedly_reduce_while_draining():
    controller=CapacityController()
    assert controller.recommend(20,metrics(kv=0.87,running=20),300)[0]==16
    assert controller.recommend(16,metrics(kv=0.95,running=18,waiting=2),600)[0]==16
    assert controller.recommend(16,metrics(kv=0.9,running=16),630)[0]==12


def test_preemption_prevents_restore_even_when_cache_is_low():
    controller=CapacityController()
    controller.recommend(12,metrics(running=12),300)
    assert controller.recommend(12,metrics(running=12,preemptions=101),330)[0]==8


def test_busy_cache_or_inactive_model_never_triggers_increase():
    for values in (metrics(kv=0.65), metrics(running=0), metrics(waiting=2)):
        controller=CapacityController()
        for now in (300,330,360,600):
            assert controller.recommend(8,values,now)[0]==8


def test_bounded_load_probe_does_not_trigger_capacity_changes():
    controller=CapacityController()
    assert controller.recommend(32,metrics(kv=0.99,running=20,waiting=12),300,True)[0]==32
