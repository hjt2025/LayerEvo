"""LayerEvo plugin system.

A plugin bundles processors, tools, and slash commands into a single
installable unit that integrates with the RuntimeBuilder pipeline.

Quick start::

    from layerevo.plugins import RuntimePlugin, plugin_registry

    class MyPlugin(RuntimePlugin):
        name = "my-plugin"
        processors = [MyProcessor()]
        slash_commands = {"/mycommand": "_my_slot"}

    plugin_registry.register(MyPlugin())

For manifest-based plugins (``plugin.json``)::

    from layerevo.plugins.loader import load_plugin
    plugin = load_plugin("./path/to/plugin_dir")
    plugin_registry.register(plugin)
"""

from .base import RuntimePlugin
from .registry import PluginRegistry, plugin_registry
from .loader import load_plugin

__all__ = [
    "RuntimePlugin",
    "PluginRegistry",
    "plugin_registry",
    "load_plugin",
]
