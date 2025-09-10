"""
Weight-only quantization utilities (DEPRECATED).

This module contains old weight-only quantization flows that are not
officially supported. These utilities are deprecated and will be
removed in a future version.

Use the new quantization APIs in torch.ao.quantization.quantize instead.
"""

import warnings
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn

# Issue deprecation warning when module is imported
warnings.warn(
    "torch.ao.quantization.weight_only is deprecated and will be removed in a future version. "
    "Please use the standard quantization APIs with weight-only configurations.",
    FutureWarning,
    stacklevel=2
)


def weight_only_quantize_linear(
    model: nn.Module, 
    dtype: torch.dtype = torch.qint8,
    **kwargs: Any
) -> nn.Module:
    """
    Apply legacy weight-only quantization to linear layers.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.quantize_dynamic() with weight-only configuration instead.
    """
    warnings.warn(
        "weight_only_quantize_linear is deprecated and will be removed. "
        "Use torch.ao.quantization.quantize_dynamic() with appropriate weight-only qconfig.",
        FutureWarning,
        stacklevel=2
    )
    # Legacy implementation placeholder
    from torch.ao.quantization import quantize_dynamic
    return quantize_dynamic(model, {nn.Linear}, dtype=dtype)


def prepare_weight_only_quantization(
    model: nn.Module,
    qconfig_dict: Optional[Dict[str, Any]] = None,
    inplace: bool = False
) -> nn.Module:
    """
    Prepare model for legacy weight-only quantization.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.prepare() with weight-only qconfig instead.
    """
    warnings.warn(
        "prepare_weight_only_quantization is deprecated and will be removed. "
        "Use torch.ao.quantization.prepare() with weight-only QConfig.",
        FutureWarning,
        stacklevel=2
    )
    # Legacy implementation placeholder
    if not inplace:
        model = model.copy() if hasattr(model, 'copy') else model
    return model


class WeightOnlyQuantizedLinear(nn.Module):
    """
    Legacy weight-only quantized linear layer.
    
    This class is deprecated and will be removed.
    Use torch.ao.nn.quantized.Linear or standard quantization flows instead.
    """
    
    def __init__(self, in_features: int, out_features: int, **kwargs: Any):
        super().__init__()
        warnings.warn(
            "WeightOnlyQuantizedLinear is deprecated and will be removed. "
            "Use torch.ao.nn.quantized.Linear or standard quantization APIs.",
            FutureWarning,
            stacklevel=2
        )
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight)


def convert_to_weight_only_quantized(
    model: nn.Module,
    mapping: Optional[Dict[type, type]] = None
) -> nn.Module:
    """
    Convert model to legacy weight-only quantized version.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.convert() after proper preparation instead.
    """
    warnings.warn(
        "convert_to_weight_only_quantized is deprecated and will be removed. "
        "Use torch.ao.quantization.convert() with proper weight-only preparation.",
        FutureWarning,
        stacklevel=2
    )
    # Legacy implementation placeholder
    return model


class WeightOnlyQuantConfig:
    """
    Legacy weight-only quantization configuration.
    
    This class is deprecated and will be removed.
    Use torch.ao.quantization.QConfig with weight-only observers instead.
    """
    
    def __init__(self, weight_dtype: torch.dtype = torch.qint8, **kwargs: Any):
        warnings.warn(
            "WeightOnlyQuantConfig is deprecated and will be removed. "
            "Use torch.ao.quantization.QConfig with weight observers only.",
            FutureWarning,
            stacklevel=2
        )
        self.weight_dtype = weight_dtype
        self.config = kwargs


def get_weight_only_qconfig(dtype: torch.dtype = torch.qint8) -> Any:
    """
    Get legacy weight-only quantization config.
    
    This function is deprecated and will be removed.
    Use torch.ao.quantization.QConfig with weight-only observers instead.
    """
    warnings.warn(
        "get_weight_only_qconfig is deprecated and will be removed. "
        "Create QConfig with weight observer and None for activation observer.",
        FutureWarning,
        stacklevel=2
    )
    from torch.ao.quantization import QConfig
    from torch.ao.quantization.observer import MinMaxObserver
    return QConfig(
        activation=None,  # No activation quantization for weight-only
        weight=MinMaxObserver.with_args(dtype=dtype)
    )


# Legacy exports - all deprecated  
__all__ = [
    "weight_only_quantize_linear",
    "prepare_weight_only_quantization",
    "WeightOnlyQuantizedLinear",
    "convert_to_weight_only_quantized",
    "WeightOnlyQuantConfig", 
    "get_weight_only_qconfig"
]