//! # PRelu
//!
//! Applies the Parametric Rectified Linear Unit (PReLU) activation function element-wise.
//!
//! **ONNX Spec**: <https://onnx.ai/onnx/operators/onnx__PRelu.html>
//!
//! ## Type Constraints
//! - `T`: Constrained to numeric tensors (float16, float32, float64, bfloat16, uint8, uint16,
//!   uint32, uint64, int8, int16, int32, int64)
//!
//! ## Broadcasting
//! The slope tensor must be unidirectional broadcastable to the input tensor X.
//! Common patterns:
//! - Scalar slope (shape \[1\]): Same slope for all elements
//! - Per-channel slope (shape \[C, 1, 1\]): Different slope per channel
//!
//! ## Opset Versions
//! - **Opset 1-6**: A 1-D slope holds one value per channel; a slope of size 1 is shared
//! - **Opset 7-8**: Slope is unidirectionally broadcast to X, aligning trailing dimensions
//! - **Opset 9-15**: Expanded type support
//! - **Opset 16+**: Added bfloat16 support
//!
//! ## Implementation Notes
//! - The slope input is lifted to static during constant lifting phase
//! - This allows the slope to be embedded in the generated code

use crate::ir::{Argument, Node, RawNode};
use crate::processor::{
    InputSpec, NodeProcessor, NodeSpec, OutputPreferences, OutputSpec, ProcessError,
};
use onnx_ir_derive::NodeBuilder;

/// Configuration for PRelu operations
#[derive(Debug, Clone, Default)]
pub struct PReluConfig {
    /// Match a 1-D slope to the channel axis of X, as required before opset 7. Later opsets
    /// broadcast the slope, which aligns a 1-D slope with the last axis.
    pub channel_slope: bool,
}

/// Node representation for PRelu operation
#[derive(Debug, Clone, NodeBuilder)]
pub struct PReluNode {
    pub name: String,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    pub config: PReluConfig,
}

pub(crate) struct PReluProcessor;

impl NodeProcessor for PReluProcessor {
    type Config = PReluConfig;

    fn spec(&self) -> NodeSpec {
        NodeSpec {
            min_opset: 1,
            max_opset: None,
            inputs: InputSpec::Exact(2),
            outputs: OutputSpec::Exact(1),
        }
    }

    fn lift_constants(&self, node: &mut RawNode, _opset: usize) -> Result<(), ProcessError> {
        // Lift the slope input (input[1]) to static
        if node.inputs.len() > 1 && node.inputs[1].is_constant() {
            node.inputs[1].to_static()?;
        }
        Ok(())
    }

    fn infer_types(
        &self,
        node: &mut RawNode,
        opset: usize,
        _output_preferences: &OutputPreferences,
    ) -> Result<(), ProcessError> {
        // TODO: Validate broadcasting compatibility between X and slope inputs
        // Spec requires slope to be "unidirectional broadcastable" to X, but implementation
        // doesn't validate this constraint. Invalid broadcast shapes will fail at runtime.
        // Should validate: slope.shape can be broadcast to X.shape according to ONNX broadcast rules.
        // Location: After validate_output_count

        // TODO: Missing test coverage for broadcasting edge cases
        // Current test only uses per-channel slope (shape [1,3,1,1]). Missing tests for:
        // - Scalar slope with multi-dimensional input (test exists but limited)
        // - Invalid broadcast shapes (should fail validation)
        // - Slope shape larger than input (invalid broadcast, should fail)
        // Add tests: prelu_invalid_broadcast, prelu_slope_shape_mismatch

        // TODO: Missing test coverage for different data types
        // Tests only use f32. Spec supports float16, float64, bfloat16, int types.
        // Add tests: prelu_float64, prelu_int32 (if supported)

        // Validate no unexpected attributes
        if !node.attrs.is_empty() {
            let keys: Vec<String> = node.attrs.keys().cloned().collect();
            return Err(ProcessError::InvalidAttribute {
                name: keys[0].clone(),
                reason: format!("PRelu does not support any attributes, found: {:?}", keys),
            });
        }

        if opset < 7 {
            // A 1-D slope is per channel, so broadcasting it against the last axis would infer
            // the wrong shape.
            crate::processor::same_as_input(node);
        } else {
            // Output type follows broadcasting rules (same as input X)
            crate::processor::same_as_input_broadcast(node);
        }

        Ok(())
    }

    fn extract_config(&self, _node: &RawNode, opset: usize) -> Result<Self::Config, ProcessError> {
        Ok(PReluConfig {
            channel_slope: opset < 7,
        })
    }

    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError> {
        let config = self.extract_config(&builder, opset)?;

        Ok(Node::PRelu(PReluNode {
            name: builder.name,
            inputs: builder.inputs,
            outputs: builder.outputs,
            config,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{ArgType, NodeType};
    use crate::node::test_utils::TestNodeBuilder;
    use burn_tensor::DType;

    fn create_test_node() -> RawNode {
        TestNodeBuilder::new(NodeType::PRelu, "test_prelu")
            .input_tensor_f32("X", 4, Some(vec![1, 3, 224, 224]))
            .input_tensor_f32("slope", 4, Some(vec![1, 3, 1, 1])) // Per-channel slope
            .output_tensor_f32("Y", 0, None) // Rank will be inferred
            .build()
    }

    #[test]
    fn test_prelu_type_inference() {
        let mut node = create_test_node();
        let processor = PReluProcessor;
        let prefs = OutputPreferences::new();
        processor.infer_types(&mut node, 16, &prefs).unwrap();

        // Check output type matches input X
        match &node.outputs[0].ty {
            ArgType::Tensor(tensor) => {
                assert_eq!(tensor.dtype, DType::F32);
                assert_eq!(tensor.rank, 4);
                assert_eq!(
                    tensor.static_shape,
                    Some(vec![Some(1), Some(3), Some(224), Some(224)])
                );
            }
            _ => panic!("Expected tensor output"),
        }
    }

    #[test]
    fn test_prelu_no_attributes_allowed() {
        let mut node = create_test_node();
        node.attrs.insert(
            "invalid_attr".to_string(),
            crate::ir::AttributeValue::Float32(0.5),
        );
        let processor = PReluProcessor;
        let prefs = OutputPreferences::new();
        let result = processor.infer_types(&mut node, 16, &prefs);
        assert!(matches!(result, Err(ProcessError::InvalidAttribute { .. })));
    }

    #[test]
    fn test_prelu_scalar_slope() {
        let mut node = TestNodeBuilder::new(NodeType::PRelu, "test_prelu")
            .input_tensor_f32("X", 2, Some(vec![10, 20]))
            .input_tensor_f32("slope", 1, Some(vec![1])) // Scalar slope
            .output_tensor_f32("Y", 0, None)
            .build();

        let processor = PReluProcessor;
        let prefs = OutputPreferences::new();
        processor.infer_types(&mut node, 16, &prefs).unwrap();

        // Output shape should match input X
        if let ArgType::Tensor(tensor) = &node.outputs[0].ty {
            assert_eq!(tensor.static_shape, Some(vec![Some(10), Some(20)]));
        } else {
            panic!("Expected tensor output");
        }
    }

    #[test]
    fn test_prelu_lift_constants_dynamic_slope() {
        // Slope arriving as a dynamic graph input (not a constant) should not fail.
        // This happens in older ONNX models like ArcFace where weights are graph inputs.
        let mut node = create_test_node(); // inputs have Dynamic value_source
        let processor = PReluProcessor;
        // Should succeed without error (slope is not constant, so nothing to lift)
        processor.lift_constants(&mut node, 16).unwrap();
    }

    #[test]
    fn test_prelu_channel_slope_depends_on_opset() {
        let node = create_test_node();
        for opset in [1, 6, 7, 16] {
            let config = PReluProcessor.extract_config(&node, opset).unwrap();
            assert_eq!(config.channel_slope, opset < 7);
        }
    }

    #[test]
    fn test_prelu_legacy_channel_slope_keeps_input_shape() {
        // Aligned with the last axis, the slope would turn the trailing 1 into 3.
        let mut node = TestNodeBuilder::new(NodeType::PRelu, "test_prelu")
            .input_tensor_f32("X", 4, Some(vec![1, 3, 2, 1]))
            .input_tensor_f32("slope", 1, Some(vec![3]))
            .output_tensor_f32("Y", 0, None)
            .build();
        PReluProcessor
            .infer_types(&mut node, 6, &OutputPreferences::new())
            .unwrap();
        assert_eq!(node.outputs[0].ty, node.inputs[0].ty);
    }

    #[test]
    fn test_prelu_requires_two_inputs() {
        let node = TestNodeBuilder::new(NodeType::PRelu, "test_prelu")
            .input_tensor_f32("X", 2, Some(vec![10, 20]))
            .output_tensor_f32("Y", 0, None)
            .build();

        let processor = PReluProcessor;
        let spec = processor.spec();
        let result = crate::processor::validate_node_spec(&node, 16, &spec);
        assert!(matches!(
            result,
            Err(ProcessError::InvalidInputCount { .. })
        ));
    }
}
