//! # ReverseSequence
//!
//! Reverses the first `sequence_lens[i]` elements along `time_axis` for each
//! slice `i` along `batch_axis`; elements past that length are copied as is.
//!
//! **ONNX Spec**: <https://onnx.ai/onnx/operators/onnx__ReverseSequence.html>
//!
//! ## Opset Versions
//! - **Opset 10**: Initial version

use derive_new::new;
use onnx_ir_derive::NodeBuilder;

use crate::ir::{ArgType, Argument, DType, Node, RawNode};
use crate::processor::{
    InputSpec, NodeProcessor, NodeSpec, OutputPreferences, OutputSpec, ProcessError,
};

/// Configuration for the ReverseSequence operation.
#[derive(Debug, Clone, new)]
pub struct ReverseSequenceConfig {
    /// Batch axis (0 or 1, default 1).
    pub batch_axis: i64,
    /// Time axis (0 or 1, default 0).
    pub time_axis: i64,
}

impl Default for ReverseSequenceConfig {
    fn default() -> Self {
        Self {
            batch_axis: 1,
            time_axis: 0,
        }
    }
}

/// Node representation for ReverseSequence operation
#[derive(Debug, Clone, NodeBuilder)]
pub struct ReverseSequenceNode {
    pub name: String,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    pub config: ReverseSequenceConfig,
}

pub(crate) struct ReverseSequenceProcessor;

impl NodeProcessor for ReverseSequenceProcessor {
    type Config = ReverseSequenceConfig;

    fn spec(&self) -> NodeSpec {
        NodeSpec {
            min_opset: 10,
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
        let config = self.extract_config(node, opset)?;

        match &node.inputs[0].ty {
            ArgType::Tensor(t) if t.rank >= 2 => {}
            other => {
                return Err(ProcessError::TypeMismatch {
                    expected: "Tensor of rank >= 2".to_string(),
                    actual: format!("{other:?}"),
                });
            }
        }

        match &node.inputs[1].ty {
            ArgType::Tensor(t) if t.rank == 1 && t.dtype == DType::I64 => {}
            other => {
                return Err(ProcessError::TypeMismatch {
                    expected: "rank 1 INT64 Tensor for 'sequence_lens'".to_string(),
                    actual: format!("{other:?}"),
                });
            }
        }

        let valid = |a: i64| a == 0 || a == 1;
        if !valid(config.batch_axis)
            || !valid(config.time_axis)
            || config.batch_axis == config.time_axis
        {
            return Err(ProcessError::Custom(format!(
                "ReverseSequence: batch_axis and time_axis must be 0 and 1 in some order, got batch_axis={} and time_axis={}",
                config.batch_axis, config.time_axis
            )));
        }

        let known_dim = |input: usize, axis: usize| {
            let shape = node.inputs[input].ty.static_shape()?;
            shape.get(axis).copied().flatten()
        };
        if let (Some(batch), Some(lens)) =
            (known_dim(0, config.batch_axis as usize), known_dim(1, 0))
            && batch != lens
        {
            return Err(ProcessError::Custom(format!(
                "ReverseSequence: 'sequence_lens' has {lens} elements but the batch axis has size {batch}"
            )));
        }

        crate::processor::same_as_input(node);
        Ok(())
    }

    fn extract_config(&self, node: &RawNode, _opset: usize) -> Result<Self::Config, ProcessError> {
        let mut config = ReverseSequenceConfig::default();
        if let Some(v) = node.attrs.get("batch_axis") {
            config.batch_axis = v.clone().into_i64()?;
        }
        if let Some(v) = node.attrs.get("time_axis") {
            config.time_axis = v.clone().into_i64()?;
        }
        Ok(config)
    }

    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError> {
        let config = self.extract_config(&builder, opset)?;

        Ok(Node::ReverseSequence(ReverseSequenceNode {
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

    fn build(batch_axis: Option<i64>, time_axis: Option<i64>) -> RawNode {
        let batch_size = if batch_axis == Some(0) { 4 } else { 2 };
        let mut builder = TestNodeBuilder::new(NodeType::ReverseSequence, "test_rs")
            .input_tensor_f32("input", 3, Some(vec![4, 2, 3]))
            .input_tensor_i64("sequence_lens", 1, Some(vec![batch_size]))
            .output_tensor_f32("output", 3, None);
        if let Some(b) = batch_axis {
            builder = builder.attr_int("batch_axis", b);
        }
        if let Some(t) = time_axis {
            builder = builder.attr_int("time_axis", t);
        }
        builder.build()
    }

    #[test]
    fn test_defaults() {
        let mut node = build(None, None);
        let processor = ReverseSequenceProcessor;
        processor
            .infer_types(&mut node, 10, &OutputPreferences::new())
            .unwrap();
        let config = processor.extract_config(&node, 10).unwrap();
        assert_eq!(config.batch_axis, 1);
        assert_eq!(config.time_axis, 0);
        match &node.outputs[0].ty {
            ArgType::Tensor(t) => {
                assert_eq!(t.dtype, DType::F32);
                assert_eq!(t.rank, 3);
                assert_eq!(t.static_shape, Some(vec![Some(4), Some(2), Some(3)]));
            }
            other => panic!("expected tensor output, got {other:?}"),
        }
    }

    #[test]
    fn test_swapped_axes() {
        let mut node = build(Some(0), Some(1));
        let processor = ReverseSequenceProcessor;
        processor
            .infer_types(&mut node, 10, &OutputPreferences::new())
            .unwrap();
        let config = processor.extract_config(&node, 10).unwrap();
        assert_eq!(config.batch_axis, 0);
        assert_eq!(config.time_axis, 1);
    }

    #[test]
    fn test_same_axes_rejected() {
        let mut node = build(Some(0), Some(0));
        let err = ReverseSequenceProcessor
            .infer_types(&mut node, 10, &OutputPreferences::new())
            .unwrap_err();
        assert!(matches!(err, ProcessError::Custom(ref m) if m.contains("batch_axis")));
    }

    #[test]
    fn test_axis_out_of_range_rejected() {
        let mut node = build(Some(2), Some(0));
        let err = ReverseSequenceProcessor
            .infer_types(&mut node, 10, &OutputPreferences::new())
            .unwrap_err();
        assert!(matches!(err, ProcessError::Custom(_)));
    }

    #[test]
    fn test_sequence_lens_length_mismatch_rejected() {
        // The default batch axis (1) has size 2.
        let mut node = TestNodeBuilder::new(NodeType::ReverseSequence, "test_rs")
            .input_tensor_f32("input", 3, Some(vec![4, 2, 3]))
            .input_tensor_i64("sequence_lens", 1, Some(vec![3]))
            .output_tensor_f32("output", 3, None)
            .build();
        let err = ReverseSequenceProcessor
            .infer_types(&mut node, 10, &OutputPreferences::new())
            .unwrap_err();
        assert!(matches!(err, ProcessError::Custom(ref m) if m.contains("has 3 elements")));
    }

    #[test]
    fn test_non_int64_sequence_lens_rejected() {
        let mut node = TestNodeBuilder::new(NodeType::ReverseSequence, "test_rs")
            .input_tensor_f32("input", 2, None)
            .input_tensor_i32("sequence_lens", 1, None)
            .output_tensor_f32("output", 2, None)
            .build();
        let err = ReverseSequenceProcessor
            .infer_types(&mut node, 10, &OutputPreferences::new())
            .unwrap_err();
        assert!(matches!(err, ProcessError::TypeMismatch { .. }));
    }

    #[test]
    fn test_rank_one_input_rejected() {
        let mut node = TestNodeBuilder::new(NodeType::ReverseSequence, "test_rs")
            .input_tensor_f32("input", 1, None)
            .input_tensor_i64("sequence_lens", 1, None)
            .output_tensor_f32("output", 1, None)
            .build();
        let err = ReverseSequenceProcessor
            .infer_types(&mut node, 10, &OutputPreferences::new())
            .unwrap_err();
        assert!(matches!(err, ProcessError::TypeMismatch { .. }));
    }
}
