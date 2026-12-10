//! # BatchNormalization
//!
//! Batch normalization operation.
//!
//! **ONNX Spec**: <https://onnx.ai/onnx/operators/onnx__BatchNormalization.html>
//!
//! ## Opset Versions
//! - **Opset 1-5**: Initial version with spatial attribute
//! - **Opset 6-8**: Removed spatial attribute, added consumed_inputs
//! - **Opset 9-13**: Removed consumed_inputs attribute
//! - **Opset 14-15**: Added training_mode attribute, expanded type support
//! - **Opset 15+**: Current version with full training mode support
use derive_new::new;
use onnx_ir_derive::NodeBuilder;

use crate::ir::Argument;

use crate::ir::{ArgType, Node, RawNode, TensorType};
use crate::processor::{
    InputSpec, NodeProcessor, NodeSpec, OutputPreferences, OutputSpec, ProcessError,
};

/// Configuration for BatchNorm operations.
///
/// When all weight inputs (scale, bias, mean, var) are static initializers,
/// we use `Static` which allows generating a `BatchNorm` module.
/// When any weight input comes from another node at runtime, we use `Runtime`
/// which calls burn's functional `batch_norm` in the forward pass.
#[derive(Debug, Clone)]
pub enum BatchNormConfig {
    /// All weights are static initializers → use BatchNorm module
    Static(BatchNormStaticConfig),
    /// Some weights are runtime tensors → call functional batch_norm
    Runtime(BatchNormRuntimeConfig),
}

/// Static BatchNorm config: all weights are known at build time.
#[derive(Debug, Clone, new)]
pub struct BatchNormStaticConfig {
    /// Small constant added for numerical stability
    pub epsilon: f64,
    /// Momentum for running statistics
    pub momentum: f64,
}

/// Runtime BatchNorm config: weights come from other nodes.
#[derive(Debug, Clone, new)]
pub struct BatchNormRuntimeConfig {
    /// Small constant added for numerical stability
    pub epsilon: f64,
    /// Momentum for running statistics
    pub momentum: f64,
}

/// Node representation for BatchNormalization operation
#[derive(Debug, Clone, NodeBuilder)]
pub struct BatchNormalizationNode {
    pub name: String,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    pub config: BatchNormConfig,
}

pub(crate) struct BatchNormProcessor;

impl NodeProcessor for BatchNormProcessor {
    type Config = BatchNormConfig;

    fn spec(&self) -> NodeSpec {
        NodeSpec {
            min_opset: 1,
            max_opset: None,
            inputs: InputSpec::Exact(5),
            // Opset <9 required up to 5 outputs (Y, mean, var, saved_mean, saved_var)
            // Opset 9-13: 1 output (Y) in inference, 3 in training
            // Opset 14+: 1-3 outputs (training_mode attribute)
            outputs: OutputSpec::Range(1, 5),
        }
    }

    fn lift_constants(&self, node: &mut RawNode, _opset: usize) -> Result<(), ProcessError> {
        // Only lift weight inputs to static if ALL four are constants.
        // Partially lifting would break: the Static path needs all 4 as snapshots,
        // and the Runtime path needs all 4 as forward inputs.
        let all_constant = (1..=4).all(|i| node.inputs.len() > i && node.inputs[i].is_constant());

        if all_constant {
            for input in &mut node.inputs[1..=4] {
                input.to_static()?;
            }
        }

        Ok(())
    }

    fn infer_types(
        &self,
        node: &mut RawNode,
        _opset: usize,
        _output_preferences: &OutputPreferences,
    ) -> Result<(), ProcessError> {
        // Reject training mode since training-specific outputs are not supported
        if let Some(training_mode) = node.attrs.get("training_mode")
            && training_mode.clone().into_i64()? != 0
        {
            return Err(ProcessError::Custom(
                "BatchNorm: training_mode=1 is not supported (only inference mode)".to_string(),
            ));
        }

        // Extract input tensor type
        let tensor = match &node.inputs[0].ty {
            ArgType::Tensor(tensor) => tensor,
            _ => {
                return Err(ProcessError::TypeMismatch {
                    expected: "Tensor".to_string(),
                    actual: format!("{:?}", node.inputs[0].ty),
                });
            }
        };

        // BatchNorm preserves rank and shape (same as input).
        // When input has no static_shape, we can still infer channels from scale/bias.
        let static_shape = {
            let mut shape = tensor
                .static_shape
                .clone()
                .unwrap_or_else(|| vec![None; tensor.rank]);
            // Channels dim (index 1) can be inferred from scale tensor (input[1])
            if shape.len() > 1 && shape[1].is_none() {
                let channels = node.inputs[1]
                    .value()
                    .and_then(|data| data.shape().first().copied())
                    .or_else(|| match &node.inputs[1].ty {
                        ArgType::Tensor(t) => t
                            .static_shape
                            .as_ref()
                            .and_then(|s| s.first().copied().flatten()),
                        _ => None,
                    });
                shape[1] = channels;
            }
            Some(shape)
        };

        // Optional outputs 1..=4 (running and saved mean/var, opset < 14) are per-channel
        // statistics of shape [C]
        let channels = static_shape
            .as_ref()
            .and_then(|s| s.get(1).copied().flatten());
        let stats_ty = ArgType::Tensor(TensorType {
            dtype: tensor.dtype,
            rank: 1,
            static_shape: Some(vec![channels]),
        });

        node.outputs[0].ty = ArgType::Tensor(TensorType {
            dtype: tensor.dtype,
            rank: tensor.rank,
            static_shape,
        });
        for output in node.outputs.iter_mut().skip(1) {
            output.ty = stats_ty.clone();
        }

        Ok(())
    }

    fn extract_config(&self, node: &RawNode, _opset: usize) -> Result<Self::Config, ProcessError> {
        // ONNX defaults, used when the attribute is absent
        let mut epsilon = 1e-5f32;
        let mut momentum = 0.9f32;

        for (key, value) in node.attrs.iter() {
            match key.as_str() {
                "momentum" => momentum = value.clone().into_f32()?,
                "epsilon" => epsilon = value.clone().into_f32()?,
                // Deprecated attributes from older opsets (safe to ignore)
                "spatial" | "consumed_inputs" | "is_test" | "training_mode" => {}
                _ => {}
            }
        }

        // Check if all weight inputs (1-4) have static values
        let all_static = (1..=4).all(|i| node.inputs[i].value().is_some());

        if all_static {
            Ok(BatchNormConfig::Static(BatchNormStaticConfig::new(
                epsilon as f64,
                momentum as f64,
            )))
        } else {
            Ok(BatchNormConfig::Runtime(BatchNormRuntimeConfig::new(
                epsilon as f64,
                momentum as f64,
            )))
        }
    }

    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError> {
        let config = self.extract_config(&builder, opset)?;

        Ok(Node::BatchNormalization(BatchNormalizationNode {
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
    use crate::ir::NodeType;
    use crate::node::test_utils::TestNodeBuilder;

    fn create_test_node(epsilon: f32, momentum: f32, num_features: usize) -> TestNodeBuilder {
        let ones = vec![1.0; num_features];
        let zeros = vec![0.0; num_features];

        TestNodeBuilder::new(NodeType::BatchNormalization, "test_batchnorm")
            .input_tensor_f32("X", 4, None) // NCHW format
            .input_tensor_f32_data("scale", ones.clone(), vec![num_features])
            .input_tensor_f32_data("bias", zeros.clone(), vec![num_features])
            .input_tensor_f32_data("mean", zeros.clone(), vec![num_features])
            .input_tensor_f32_data("var", ones.clone(), vec![num_features])
            .output_tensor_f32("output", 4, None)
            .attr_float("epsilon", epsilon)
            .attr_float("momentum", momentum)
    }

    fn create_runtime_test_node(epsilon: f32, momentum: f32) -> TestNodeBuilder {
        TestNodeBuilder::new(NodeType::BatchNormalization, "test_batchnorm")
            .input_tensor_f32("X", 4, None)
            .input_tensor_f32("scale", 1, None)
            .input_tensor_f32("bias", 1, None)
            .input_tensor_f32("mean", 1, None)
            .input_tensor_f32("var", 1, None)
            .output_tensor_f32("output", 4, None)
            .attr_float("epsilon", epsilon)
            .attr_float("momentum", momentum)
    }

    #[test]
    fn test_batch_norm_config_basic() {
        let node = create_test_node(1e-5, 0.9, 64).build_with_graph_data(16);
        let mut node = node;
        let processor = BatchNormProcessor;
        let prefs = OutputPreferences::new();
        let config = processor.extract_config(&node, 16).unwrap();
        processor.infer_types(&mut node, 16, &prefs).unwrap();

        match config {
            BatchNormConfig::Static(c) => {
                assert!(f64::abs(c.epsilon - 1e-5) < 1e-6);
                assert!(f64::abs(c.momentum - 0.9) < 1e-6);
            }
            _ => panic!("Expected Static config"),
        }
    }

    #[test]
    fn test_batch_norm_config_default_values() {
        let node = create_test_node(0.0, 0.0, 32).build_with_graph_data(16);
        let mut node = node;
        let processor = BatchNormProcessor;
        let prefs = OutputPreferences::new();
        let config = processor.extract_config(&node, 16).unwrap();
        processor.infer_types(&mut node, 16, &prefs).unwrap();

        match config {
            BatchNormConfig::Static(c) => {
                assert!(f64::abs(c.epsilon - 0.0) < 1e-6);
                assert!(f64::abs(c.momentum - 0.0) < 1e-6);
            }
            _ => panic!("Expected Static config"),
        }
    }

    #[test]
    fn test_batch_norm_config_absent_attributes_use_onnx_defaults() {
        let node = TestNodeBuilder::new(NodeType::BatchNormalization, "test_batchnorm")
            .input_tensor_f32("X", 4, None)
            .input_tensor_f32_data("scale", vec![1.0; 4], vec![4])
            .input_tensor_f32_data("bias", vec![0.0; 4], vec![4])
            .input_tensor_f32_data("mean", vec![0.0; 4], vec![4])
            .input_tensor_f32_data("var", vec![1.0; 4], vec![4])
            .output_tensor_f32("output", 4, None)
            .build_with_graph_data(16);
        let config = BatchNormProcessor.extract_config(&node, 16).unwrap();

        match config {
            BatchNormConfig::Static(c) => {
                assert!(f64::abs(c.epsilon - 1e-5) < 1e-9);
                assert!(f64::abs(c.momentum - 0.9) < 1e-6);
            }
            _ => panic!("Expected Static config"),
        }
    }

    #[test]
    fn test_batch_norm_config_runtime() {
        let node = create_runtime_test_node(1e-5, 0.9).build_with_graph_data(16);
        let processor = BatchNormProcessor;
        let config = processor.extract_config(&node, 16).unwrap();

        match config {
            BatchNormConfig::Runtime(c) => {
                assert!(f64::abs(c.epsilon - 1e-5) < 1e-6);
                assert!(f64::abs(c.momentum - 0.9) < 1e-6);
            }
            _ => panic!("Expected Runtime config"),
        }
    }

    #[test]
    fn test_batch_norm_propagates_static_shape() {
        let mut node = TestNodeBuilder::new(NodeType::BatchNormalization, "test")
            .input_tensor_f32("X", 4, Some(vec![1, 64, 32, 32]))
            .input_tensor_f32_data("scale", vec![1.0; 64], vec![64])
            .input_tensor_f32_data("bias", vec![0.0; 64], vec![64])
            .input_tensor_f32_data("mean", vec![0.0; 64], vec![64])
            .input_tensor_f32_data("var", vec![1.0; 64], vec![64])
            .output_tensor_f32("output", 4, None)
            .attr_float("epsilon", 1e-5)
            .attr_float("momentum", 0.9)
            .build_with_graph_data(16);

        let processor = BatchNormProcessor;
        let prefs = OutputPreferences::new();
        processor.infer_types(&mut node, 16, &prefs).unwrap();

        match &node.outputs[0].ty {
            ArgType::Tensor(t) => {
                assert_eq!(
                    t.static_shape,
                    Some(vec![Some(1), Some(64), Some(32), Some(32)])
                );
            }
            _ => panic!("Expected tensor output"),
        }
    }

    #[test]
    fn test_batch_norm_no_input_static_shape_infers_channels() {
        // Input has no static_shape but scale tensor has 64 channels
        let mut node = create_test_node(1e-5, 0.9, 64).build_with_graph_data(16);
        let processor = BatchNormProcessor;
        let prefs = OutputPreferences::new();
        processor.infer_types(&mut node, 16, &prefs).unwrap();

        match &node.outputs[0].ty {
            ArgType::Tensor(t) => {
                // Channels (dim 1) inferred from scale tensor, others unknown
                assert_eq!(t.static_shape, Some(vec![None, Some(64), None, None]));
            }
            _ => panic!("Expected tensor output"),
        }
    }

    #[test]
    fn test_batch_norm_training_mode_rejected() {
        let mut node = create_test_node(1e-5, 0.9, 64)
            .attr_int("training_mode", 1)
            .build_with_graph_data(16);

        let processor = BatchNormProcessor;
        let prefs = OutputPreferences::new();
        let result = processor.infer_types(&mut node, 16, &prefs);
        assert!(
            matches!(result, Err(ProcessError::Custom(ref msg)) if msg.contains("training_mode"))
        );
    }

    #[test]
    fn test_batch_norm_runtime_no_static_shape() {
        // Runtime weights have no tensor data, so no channels info available
        let mut node = create_runtime_test_node(1e-5, 0.9).build_with_graph_data(16);
        let processor = BatchNormProcessor;
        let prefs = OutputPreferences::new();
        processor.infer_types(&mut node, 16, &prefs).unwrap();

        match &node.outputs[0].ty {
            ArgType::Tensor(t) => {
                assert_eq!(t.static_shape, Some(vec![None, None, None, None]));
            }
            _ => panic!("Expected tensor output"),
        }
    }
}
