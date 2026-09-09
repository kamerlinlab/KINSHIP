"""Public WatCon API with lazy imports to avoid contact-analyzer cycles."""

from typing import TYPE_CHECKING

from kinship.watcon.models import (
    WaterAnalysisSummary,
    WaterCommonalityResult,
    WaterSite,
    WaterSiteResult,
)

if TYPE_CHECKING:
    from kinship.watcon.watcon_network import WatConNetwork

__all__ = [
    "WatConNetwork",
    "WaterSite",
    "WaterSiteResult",
    "WaterAnalysisSummary",
    "WaterCommonalityResult",
]


def __getattr__(name):
    if name == "WatConNetwork":
        from kinship.watcon.watcon_network import WatConNetwork
        return WatConNetwork
    raise AttributeError(name)