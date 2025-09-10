"""
Dynamic quantization utilities (DEPRECATED).

This module contains old dynamic quantization flows that are not
officially supported. These utilities are deprecated and will be
removed in a future version.

Use the new quantization APIs in torch.ao.quantization.quantize instead.
"""

import warnings
from typing import Any, Dict, Optional, Set

import torch
import torch.nn as nn

# Issue deprecation warning when module is imported
warnings.warn(
    "torch.ao.quantization.dynamic_quant is deprecated and will be removed in a future version. "
    "Please use torch.ao.quantization.quantize_dynamic() instead.",
    FutureWarning,
    stacklevel=2
)


def dynamic_quantize_linear(model: nn.Module, **kwargs: Any) -> nn.Module:
    """
    Apply legacy dynamic quantization to linear layers.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.quantize_dynamic() instead.
    """
    warnings.warn(
        "dynamic_quantize_linear is deprecated and will be removed. "
        "Use torch.ao.quantization.quantize_dynamic() with appropriate qconfig_spec.",
        FutureWarning,
        stacklevel=2
    )
    # Legacy implementation placeholder
    from torch.ao.quantization import quantize_dynamic
    return quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def prepare_dynamic_quantization(
    model: nn.Module, 
    inplace: bool = False,
    modules_to_quantize: Optional[Set[type]] = None
) -> nn.Module:
    """
    Prepare model for legacy dynamic quantization.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.prepare() with appropriate qconfig instead.
    """
    warnings.warn(
        "prepare_dynamic_quantization is deprecated and will be removed. "
        "Use torch.ao.quantization.prepare() with dynamic qconfig.",
        FutureWarning,
        stacklevel=2
    )
    # Legacy implementation placeholder
    if not inplace:
        model = model.copy() if hasattr(model, 'copy') else model
    return model


def convert_dynamic_quantization(model: nn.Module, **kwargs: Any) -> nn.Module:
    """
    Convert model with legacy dynamic quantization.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.convert() instead.
    """
    warnings.warn(
        "convert_dynamic_quantization is deprecated and will be removed. "
        "Use torch.ao.quantization.convert() after proper preparation.",
        FutureWarning,
        stacklevel=2
    )
    # Legacy implementation placeholder  
    return model


class DynamicQuantConfig:
    """
    Legacy dynamic quantization configuration.
    
    This class is deprecated and will be removed.
    Use torch.ao.quantization.QConfig with dynamic observers/fake_quantize instead.
    """
    
    def __init__(self, **kwargs: Any):
        warnings.warn(
            "DynamicQuantConfig is deprecated and will be removed. "
            "Use torch.ao.quantization.QConfig with appropriate observers.",
            FutureWarning,
            stacklevel=2
        )
        self.config = kwargs


def get_legacy_dynamic_qconfig_dict() -> Dict[str, Any]:
    """
    Get legacy dynamic quantization config dictionary.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.get_default_qconfig() or custom QConfig instead.
    """
    warnings.warn(
        "get_legacy_dynamic_qconfig_dict is deprecated and will be removed. "
        "Use torch.ao.quantization.get_default_qconfig() or create custom QConfig.",
        FutureWarning,
        stacklevel=2
    )
    return {}


# Legacy exports - all deprecated
__all__ = [
    "dynamic_quantize_linear",
    "prepare_dynamic_quantization",
    "convert_dynamic_quantization", 
    "DynamicQuantConfig",
    "get_legacy_dynamic_qconfig_dict"
]