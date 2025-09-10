"""
Test deprecated quantization flows to ensure deprecation warnings are properly emitted.
"""

import warnings
from torch.testing._internal.common_utils import run_tests, TestCase
import torch
import torch.nn as nn


class TestDeprecatedQuantizationFlows(TestCase):
    """Test that deprecated quantization modules emit appropriate warnings."""
    
    def test_subclass_module_import_warning(self):
        """Test that importing subclass module emits deprecation warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import torch.ao.quantization.subclass
            
            # Check that at least one warning was generated
            self.assertTrue(len(w) >= 1)
            # Check that the warning is a FutureWarning
            self.assertTrue(any(issubclass(warning.category, FutureWarning) for warning in w))
            # Check that the warning message contains expected text
            warning_messages = [str(warning.message) for warning in w]
            self.assertTrue(any("subclass is deprecated" in msg for msg in warning_messages))
    
    def test_dynamic_quant_module_import_warning(self):
        """Test that importing dynamic_quant module emits deprecation warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import torch.ao.quantization.dynamic_quant
            
            # Check that at least one warning was generated
            self.assertTrue(len(w) >= 1)
            # Check that the warning is a FutureWarning
            self.assertTrue(any(issubclass(warning.category, FutureWarning) for warning in w))
            # Check that the warning message contains expected text
            warning_messages = [str(warning.message) for warning in w]
            self.assertTrue(any("dynamic_quant is deprecated" in msg for msg in warning_messages))
    
    def test_weight_only_module_import_warning(self):
        """Test that importing weight_only module emits deprecation warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import torch.ao.quantization.weight_only
            
            # Check that at least one warning was generated
            self.assertTrue(len(w) >= 1)
            # Check that the warning is a FutureWarning
            self.assertTrue(any(issubclass(warning.category, FutureWarning) for warning in w))
            # Check that the warning message contains expected text
            warning_messages = [str(warning.message) for warning in w]
            self.assertTrue(any("weight_only is deprecated" in msg for msg in warning_messages))
    
    def test_subclass_function_warnings(self):
        """Test that deprecated functions in subclass module emit warnings."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            from torch.ao.quantization.subclass import apply_subclass_quantization, create_subclass_observer
            
            model = nn.Linear(10, 5)
            
            # Test apply_subclass_quantization warning
            _ = apply_subclass_quantization(model)
            # Test create_subclass_observer warning  
            _ = create_subclass_observer()
            
            # Check that warnings were generated for function calls
            function_warnings = [w_item for w_item in w if "apply_subclass_quantization" in str(w_item.message) or "create_subclass_observer" in str(w_item.message)]
            self.assertTrue(len(function_warnings) >= 2)
    
    def test_dynamic_quant_function_warnings(self):
        """Test that deprecated functions in dynamic_quant module emit warnings."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            from torch.ao.quantization.dynamic_quant import dynamic_quantize_linear, DynamicQuantConfig
            
            model = nn.Linear(10, 5)
            
            # Test dynamic_quantize_linear warning
            _ = dynamic_quantize_linear(model)
            # Test DynamicQuantConfig warning
            _ = DynamicQuantConfig()
            
            # Check that warnings were generated for function/class usage
            function_warnings = [w_item for w_item in w if "dynamic_quantize_linear" in str(w_item.message) or "DynamicQuantConfig" in str(w_item.message)]
            self.assertTrue(len(function_warnings) >= 2)
    
    def test_weight_only_function_warnings(self):
        """Test that deprecated functions in weight_only module emit warnings."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            from torch.ao.quantization.weight_only import weight_only_quantize_linear, WeightOnlyQuantConfig
            
            model = nn.Linear(10, 5)
            
            # Test weight_only_quantize_linear warning
            _ = weight_only_quantize_linear(model)
            # Test WeightOnlyQuantConfig warning
            _ = WeightOnlyQuantConfig()
            
            # Check that warnings were generated for function/class usage
            function_warnings = [w_item for w_item in w if "weight_only_quantize_linear" in str(w_item.message) or "WeightOnlyQuantConfig" in str(w_item.message)]
            self.assertTrue(len(function_warnings) >= 2)
    
    def test_deprecated_classes_still_functional(self):
        """Test that deprecated classes still work for backward compatibility."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore warnings for functionality test
            
            # Test subclass functionality
            from torch.ao.quantization.subclass import _QuantizedTensorSubclass
            data = torch.randn(3, 3)
            scale = torch.tensor(0.1)
            zero_point = torch.tensor(0)
            # Should not crash
            quantized = _QuantizedTensorSubclass(data, scale, zero_point)
            self.assertTrue(isinstance(quantized, torch.Tensor))
            
            # Test weight-only quantized linear
            from torch.ao.quantization.weight_only import WeightOnlyQuantizedLinear
            linear = WeightOnlyQuantizedLinear(10, 5)
            x = torch.randn(2, 10)
            output = linear(x)
            self.assertEqual(output.shape, (2, 5))


if __name__ == "__main__":
    run_tests()