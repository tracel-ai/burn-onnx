//! # RMSNormalization
//!
//! Root mean square normalization over the trailing axes `[axis, rank)`, then a
//! multiplication by `scale`.
//!
//! **ONNX Spec**: <https://onnx.ai/onnx/operators/onnx__RMSNormalization.html>
//!
//! ## Opset Versions
//! - **Opset 23**: Initial version. Supports `axis`, `epsilon`, and `stash_type` attributes.
//!
//! **Implementation Note**: `stash_type` is the element type the first stage (the RMS and
//! the division) runs in; the normalized value is cast back to X's type before the
//! multiplication by `scale`.

use derive_new::new;
use onnx_ir_derive::NodeBuilder;

use crate::ir::{ArgType, Argument, DType, Node, RawNode};
use crate::processor::{
    InputSpec, NodeProcessor, NodeSpec, OutputPreferences, OutputSpec, ProcessError,
};
use crate::proto_conversion::element_type_from_proto;

/// Configuration for RMSNormalization
#[derive(Debug, Clone, new)]
pub struct RmsNormConfig {
    /// First normalized axis, as given in the model (negative counts from the end).
    pub axis: i64,
    /// Small constant added to the mean square for numerical stability.
    pub epsilon: f64,
    /// Element type of the first stage of the computation (`stash_type`).
    pub stash_type: DType,
}

impl Default for RmsNormConfig {
    fn default() -> Self {
        Self::new(-1, 1e-5, DType::F32)
    }
}

/// Node representation for RMSNormalization operation
#[derive(Debug, Clone, NodeBuilder)]
pub struct RmsNormalizationNode {
    pub name: String,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    pub config: RmsNormConfig,
}

pub(crate) struct RmsNormProcessor;

impl NodeProcessor for RmsNormProcessor {
    type Config = RmsNormConfig;

    fn spec(&self) -> NodeSpec {
        NodeSpec {
            min_opset: 23,
            max_opset: None,
            inputs: InputSpec::Exact(2),
            outputs: OutputSpec::Exact(1),
        }
    }

    fn infer_types(
        &self,
        node: &mut RawNode,
        opset: usize,
        _output_preferences: &OutputPreferences,
    ) -> Result<(), ProcessError> {
        let input = match &node.inputs[0].ty {
            ArgType::Tensor(tensor) => tensor.clone(),
            other => {
                return Err(ProcessError::TypeMismatch {
                    expected: "Tensor".to_string(),
                    actual: format!("{other:?}"),
                });
            }
        };

        let config = self.extract_config(node, opset)?;
        let rank = input.rank as i64;
        if config.axis < -rank || config.axis >= rank {
            return Err(ProcessError::Custom(format!(
                "RMSNormalization: axis {} is out of range for rank {rank}",
                config.axis
            )));
        }
        let axis = config.axis.rem_euclid(rank) as usize;

        // Scale broadcasts against the normalized axes X.shape[axis..].
        let normalized_rank = input.rank - axis;
        let scale_rank = node.inputs[1].ty.rank();
        if scale_rank > normalized_rank {
            return Err(ProcessError::Custom(format!(
                "RMSNormalization: scale must have at most rank {normalized_rank} for axis {}, got rank {scale_rank}",
                config.axis
            )));
        }

        crate::processor::same_as_input(node);
        Ok(())
    }

    fn extract_config(&self, node: &RawNode, _opset: usize) -> Result<Self::Config, ProcessError> {
        let mut config = RmsNormConfig::default();

        for (key, value) in node.attrs.iter() {
            match key.as_str() {
                "axis" => config.axis = value.clone().into_i64()?,
                "epsilon" => config.epsilon = value.clone().into_f32()? as f64,
                "stash_type" => {
                    let type_id = value.clone().into_i64()?;
                    config.stash_type = element_type_from_proto(type_id as i32)
                        .ok()
                        .filter(DType::is_float)
                        .ok_or_else(|| ProcessError::InvalidAttribute {
                            name: "stash_type".to_string(),
                            reason: format!("expected a float element type, got {type_id}"),
                        })?;
                }
                _ => {}
            }
        }

        Ok(config)
    }

    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError> {
        let config = self.extract_config(&builder, opset)?;

        Ok(Node::RMSNormalization(RmsNormalizationNode {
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

    fn create_test_node(scale_shape: Vec<usize>) -> TestNodeBuilder {
        let len = scale_shape.iter().product();
        TestNodeBuilder::new(NodeType::RMSNormalization, "test_rms_norm")
            .input_tensor_f32("X", 3, None)
            .input_tensor_f32_data("scale", vec![1.0; len], scale_shape)
            .output_tensor_f32("Y", 3, None)
    }

    #[test]
    fn test_rms_norm_config_defaults() {
        let node = create_test_node(vec![4]).build_with_graph_data(23);
        let config = RmsNormProcessor.extract_config(&node, 23).unwrap();

        assert_eq!(config.axis, -1);
        assert!((config.epsilon - 1e-5).abs() < 1e-9);
        assert_eq!(config.stash_type, DType::F32);
    }

    #[test]
    fn test_rms_norm_config_attributes() {
        let mut node = create_test_node(vec![3, 4])
            .attr_int("axis", 1)
            .attr_float("epsilon", 0.1)
            .attr_int("stash_type", 11) // DOUBLE
            .build_with_graph_data(23);
        let config = RmsNormProcessor.extract_config(&node, 23).unwrap();
        RmsNormProcessor
            .infer_types(&mut node, 23, &OutputPreferences::new())
            .unwrap();

        assert_eq!(config.axis, 1);
        assert!((config.epsilon - 0.1).abs() < 1e-6);
        assert_eq!(config.stash_type, DType::F64);
        assert!(matches!(&node.outputs[0].ty, ArgType::Tensor(t) if t.rank == 3));
    }

    #[test]
    fn test_rms_norm_rejects_integer_stash_type() {
        let node = create_test_node(vec![4])
            .attr_int("stash_type", 7) // INT64
            .build_with_graph_data(23);
        let result = RmsNormProcessor.extract_config(&node, 23);
        assert!(matches!(result, Err(ProcessError::InvalidAttribute { .. })));
    }

    #[test]
    fn test_rms_norm_rejects_axis_out_of_range() {
        let mut node = create_test_node(vec![4])
            .attr_int("axis", 3)
            .build_with_graph_data(23);
        let result = RmsNormProcessor.infer_types(&mut node, 23, &OutputPreferences::new());
        assert!(matches!(result, Err(ProcessError::Custom(_))));
    }

    #[test]
    fn test_rms_norm_rejects_scale_above_normalized_rank() {
        // axis=-1 normalizes a single axis, so a rank-2 scale cannot broadcast to it.
        let mut node = create_test_node(vec![3, 4]).build_with_graph_data(23);
        let result = RmsNormProcessor.infer_types(&mut node, 23, &OutputPreferences::new());
        assert!(matches!(result, Err(ProcessError::Custom(_))));
    }
}
