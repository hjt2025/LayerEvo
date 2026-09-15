"""Dimension plugins — optional behavioral dimensions as RuntimePlugin classes.

Each plugin corresponds to one of the eight runtime dimensions and encapsulates
all the processors needed for that dimension.  Use them in place of the legacy
``make_xxx()`` bundle functions when you want lifecycle management (setup/stop).

Quick reference::

    from layerevo.plugins.dimensions import LightMemoryPlugin

    config = (
        RuntimeBuilder()
        .slot(model_provider=provider)
        .plugin(LightMemoryPlugin())
    ).build()
"""

from .light_memory import LightMemoryPlugin

__all__ = [
    "LightMemoryPlugin",
]
