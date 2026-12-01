"""Export an FSDP LoRA checkpoint using verl's native shard reconstruction."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def export_adapter(checkpoint, output, base_model, exclude_modules=None):
    from verl.model_merger.base_model_merger import ModelMergerConfig
    from verl.model_merger.fsdp_model_merger import FSDPModelMerger
    from safetensors.torch import load_file
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    meta = json.loads((checkpoint / 'lora_train_meta.json').read_text())
    if meta.get('r', 0) <= 0 or meta.get('lora_alpha', 0) <= 0:
        raise ValueError('Missing LoRA rank/alpha; refusing to export an inactive adapter')
    config = ModelMergerConfig(operation='merge', backend='fsdp', local_dir=str(checkpoint),
                               target_dir=str(output), hf_model_config_path=str(checkpoint / 'huggingface'))
    merger = FSDPModelMerger(config)
    world = merger._get_world_size()
    rank_zero = merger._load_rank_zero_state_dict(world)
    mesh, names = merger._extract_device_mesh_info(rank_zero, world)
    shards, shape = merger._calculate_shard_configuration(mesh, names)
    del rank_zero
    state = merger._load_and_merge_state_dicts(world, shards, shape, names)
    path = merger.save_lora_adapter(state)
    del state
    if path is None:
        raise RuntimeError('Checkpoint contains no LoRA weights')
    adapter = Path(path)
    config_path = adapter / 'adapter_config.json'
    settings = json.loads(config_path.read_text())
    settings['base_model_name_or_path'] = str(Path(base_model).resolve())
    settings['exclude_modules'] = exclude_modules
    config_path.write_text(json.dumps(settings, indent=2) + '\n')
    weights = load_file(adapter / 'adapter_model.safetensors')
    model_config = AutoConfig.from_pretrained(base_model)
    auto = AutoModelForImageTextToText if getattr(model_config, 'vision_config', None) else AutoModelForCausalLM
    with init_empty_weights():
        model = auto.from_config(model_config)
        model = get_peft_model(model, LoraConfig.from_pretrained(adapter))
    expected = get_peft_model_state_dict(model)
    if set(expected) != set(weights):
        raise RuntimeError(f'Adapter key mismatch: missing={sorted(set(expected)-set(weights))[:5]}, '
                           f'unexpected={sorted(set(weights)-set(expected))[:5]}')
    if any(tuple(expected[key].shape) != tuple(value.shape) for key, value in weights.items()):
        raise RuntimeError('Adapter tensor shapes do not match base model')
    norm = sum(float(value.float().abs().sum()) for key, value in weights.items() if 'lora_B' in key)
    if norm == 0:
        raise RuntimeError('All LoRA B weights are zero; refusing to evaluate an untrained adapter')
    receipt = {'checkpoint': str(checkpoint), 'adapter': str(adapter), 'world_size': world,
               'physical_shards_used': shards, 'mesh_dim_names': list(names),
               'rank': settings['r'], 'alpha': settings['lora_alpha'],
               'tensor_count': len(weights), 'keys_and_shapes_validated': True,
               'lora_b_absolute_sum': norm,
               'weights_sha256': digest(adapter / 'adapter_model.safetensors'),
               'checkpoint_files': {f'model_world_size_{world}_rank_{rank}.pt':
                                    (checkpoint / f'model_world_size_{world}_rank_{rank}.pt').stat().st_size
                                    for rank in range(shards)}}
    (output / 'export.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--base-model', required=True)
    parser.add_argument('--exclude-modules')
    args = parser.parse_args()
    export_adapter(args.checkpoint, args.output, args.base_model, args.exclude_modules)


if __name__ == '__main__':
    main()
