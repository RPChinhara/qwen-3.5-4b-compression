"""Magnitude-pruning compression components."""

__all__ = ["CompressionRecipe"]


def __getattr__(name: str):
    """Lazily expose the recipe without creating calibration import cycles."""
    if name == "CompressionRecipe":
        from .recipe import CompressionRecipe

        return CompressionRecipe
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
