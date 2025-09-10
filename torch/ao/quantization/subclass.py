"""
Subclass-based quantization utilities (DEPRECATED).

This module contains old quantization flows using subclass patterns
that are not officially supported. These utilities are deprecated
and will be removed in a future version.

Use the new quantization APIs in torch.ao.quantization instead.
"""

import warnings
from typing import Any

import torch

# Issue deprecation warning when module is imported
warnings.warn(
    "torch.ao.quantization.subclass is deprecated and will be removed in a future version. "
    "Please use the newer quantization APIs in torch.ao.quantization.",
    FutureWarning,
    stacklevel=2
)


class _QuantizedTensorSubclass(torch.Tensor):
    """
    Legacy quantized tensor subclass implementation.
    
    This is an old approach to quantization that is no longer supported.
    Please use the standard quantization APIs instead.
    """
    
    @staticmethod
    def __new__(cls, data: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor):
        warnings.warn(
            "_QuantizedTensorSubclass is deprecated and will be removed. "
            "Use torch.quantized_tensor() or newer quantization APIs instead.",
            FutureWarning,
            stacklevel=2
        )
        return torch.Tensor._make_subclass(cls, data)
    
    def __init__(self, data: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor):
        self.scale = scale
        self.zero_point = zero_point


def apply_subclass_quantization(model: torch.nn.Module, **kwargs: Any) -> torch.nn.Module:
    """
    Apply legacy subclass-based quantization to a model.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.quantize() instead.
    """
    warnings.warn(
        "apply_subclass_quantization is deprecated and will be removed. "
        "Use torch.ao.quantization.quantize() or other standard quantization APIs.",
        FutureWarning,
        stacklevel=2
    )
    # Legacy implementation placeholder
    return model


def create_subclass_observer(**kwargs: Any):
    """
    Create a legacy subclass-based observer.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.observer classes instead.
    """
    warnings.warn(
        "create_subclass_observer is deprecated and will be removed. "
        "Use standard observer classes from torch.ao.quantization.observer.",
        FutureWarning,
        stacklevel=2
    )
    from torch.ao.quantization.observer import MinMaxObserver
    return MinMaxObserver(**kwargs)


# Legacy exports - all deprecated
__all__ = [
    "_QuantizedTensorSubclass",
    "apply_subclass_quantization", 
    "create_subclass_observer"
]