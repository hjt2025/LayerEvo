from recipe.alfworld.grpo_adapter import TextEnvironment, load_training_rows, training_metadata


def create_environment(messages,config):
    environment=TextEnvironment(messages,config)
    environment.segmented_rollout=True
    environment.dynamic_case_state=config['dynamic_case_state']
    if not config.get('omit_initial_skill') or not environment.dynamic_case_state.get('_case_memory_dynamic'):
        environment.close()
        raise ValueError('v4 requires empty initial skill and online dynamic L2')
    return environment
