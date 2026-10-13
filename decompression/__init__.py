""" Decompression functionality for the CS6013 project. """

__all__ = ["DecompressionRecipe"]

def __getattr__(name: str):
    """Lazily expose the recipe without creating calibration import cycles."""
    if name == "DecompressionRecipe":
        from .recipe import DecompressionRecipe
        return DecompressionRecipe
    
    raise AttributeError(f"module {__name__} has no attribute {name}")

