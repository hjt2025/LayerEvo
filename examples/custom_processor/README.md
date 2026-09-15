# Custom Processor Example

This example shows how to add a custom processor with `_target_`.

## Files

- `runtime_config.yaml`: example runtime config using a custom processor.
- `processors/simple_guard.py`: `SimpleGuardProcessor` implementation.

## Run

From repo root:

```bash
layerevo -d examples/custom_processor/runtime_config.yaml
```

## Key idea

Any importable class that subclasses `layerevo.core.processor.MultiHookProcessor`
can be referenced in `processors` via `_target_`.

For `step_start` processors, read user input from `event.messages or event.raw_messages`.
In minimal runtimes, `messages` may be empty before context-assembly processors run.
