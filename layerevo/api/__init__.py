"""layerevo.api — LayerEvo Lab REST API.

Start with: ``layerevo lab``  (or programmatically via ``create_app()``).
"""

from .app import create_app

__all__ = ["create_app"]
