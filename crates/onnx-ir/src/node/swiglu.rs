//! # SwiGLU
//!
//! Gated activation: `Y = Swish_alpha(A) * B`, where `Swish_alpha(a) = a * sigmoid(alpha * a)`.
//!
//! **ONNX Spec**: <https://onnx.ai/onnx/operators/onnx__SwiGLU.html>
//!
//! ## Attributes
//! - `alpha` (FLOAT, optional, default=1.0): Coefficient that scales the gate inside the sigmoid
//!
//! ## Opset Versions
//! - **Opset 28+**: Initial version
//!
//! A and B must have identical shapes; broadcasting is not applied.

use crate::ir::{ArgType, Argument, Node, RawNode};
use crate::processor::{
    InputSpec, NodeProcessor, NodeSpec, OutputPreferences, OutputSpec, ProcessError,
};
use derive_new::new;
use onnx_ir_derive::NodeBuilder;

/// Configuration for SwiGLU operations
#[derive(Debug, Clone, new)]
pub struct SwiGluConfig {
    /// Coefficient that scales the gate inside the sigmoid (default: 1.0)
    pub alpha: f64,
}

/// Node representation for SwiGLU operation
#[derive(Debug, Clone, NodeBuilder)]
pub struct SwiGluNode {
    pub name: String,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    pub config: SwiGluConfig,
}

pub(crate) struct SwiGluProcessor;

impl NodeProcessor for SwiGluProcessor {
    type Config = SwiGluConfig;

    fn spec(&self) -> NodeSpec {
        NodeSpec {
            min_opset: 28,
            max_opset: None,
            inputs: InputSpec::Exact(2),
            outputs: OutputSpec::Exact(1),
        }
    }

    fn infer_types(
        &self,
        node: &mut RawNode,
        _opset: usize,
        _output_preferences: &OutputPreferences,
    ) -> Result<(), ProcessError> {
        let (a, b) = match (&node.inputs[0].ty, &node.inputs[1].ty) {
            (ArgType::Tensor(a), ArgType::Tensor(b)) => (a, b),
            (a, b) => {
                return Err(ProcessError::TypeMismatch {
                    expected: "Tensor inputs".to_string(),
                    actual: format!("{a:?}, {b:?}"),
                });
            }
        };

        if a.dtype != b.dtype {
            return Err(ProcessError::TypeMismatch {
                expected: format!("B with the dtype of A ({:?})", a.dtype),
                actual: format!("B with dtype {:?}", b.dtype),
            });
        }

        // No broadcasting: ranks and known dimensions must agree.
        let shapes_conflict = a.rank != b.rank
            || a.static_shape
                .as_ref()
                .zip(b.static_shape.as_ref())
                .is_some_and(|(sa, sb)| {
                    sa.iter()
                        .zip(sb)
                        .any(|(da, db)| matches!((da, db), (Some(x), Some(y)) if x != y))
                });
        if shapes_conflict {
            return Err(ProcessError::Custom(format!(
                "SwiGLU: A and B must have identical shapes, got {:?} (rank {}) and {:?} (rank {})",
                a.static_shape, a.rank, b.static_shape, b.rank
            )));
        }

        crate::processor::same_as_input(node);
        Ok(())
    }

    fn extract_config(&self, node: &RawNode, _opset: usize) -> Result<Self::Config, ProcessError> {
        let mut alpha = 1.0;
        for (key, value) in node.attrs.iter() {
            if key.as_str() == "alpha" {
                alpha = value.clone().into_f32()? as f64;
            }
        }

        Ok(SwiGluConfig { alpha })
    }

    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError> {
        let config = self.extract_config(&builder, opset)?;

        Ok(Node::SwiGlu(SwiGluNode {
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

    fn create_test_node(b_shape: Vec<usize>) -> RawNode {
        TestNodeBuilder::new(NodeType::SwiGlu, "test_swiglu")
            .input_tensor_f32("A", 2, Some(vec![2, 4]))
            .input_tensor_f32("B", b_shape.len(), Some(b_shape))
            .output_tensor_f32("Y", 2, None)
            .attr_float("alpha", 0.5)
            .build()
    }

    #[test]
    fn test_swiglu_config() {
        let mut node = create_test_node(vec![2, 4]);
        let config = SwiGluProcessor.extract_config(&node, 28).unwrap();
        assert!((config.alpha - 0.5).abs() < 1e-6);

        node.attrs.clear();
        let config = SwiGluProcessor.extract_config(&node, 28).unwrap();
        assert_eq!(config.alpha, 1.0);
    }

    #[test]
    fn test_swiglu_infer_types() {
        let mut node = create_test_node(vec![2, 4]);
        SwiGluProcessor
            .infer_types(&mut node, 28, &OutputPreferences::new())
            .unwrap();
        assert_eq!(node.inputs[0].ty, node.outputs[0].ty);
    }

    #[test]
    fn test_swiglu_rejects_mixed_dtypes() {
        let mut node = TestNodeBuilder::new(NodeType::SwiGlu, "test_swiglu")
            .input_tensor_f32("A", 2, Some(vec![2, 4]))
            .input_tensor_f16("B", 2, Some(vec![2, 4]))
            .output_tensor_f32("Y", 2, None)
            .build();
        let result = SwiGluProcessor.infer_types(&mut node, 28, &OutputPreferences::new());
        assert!(matches!(result, Err(ProcessError::TypeMismatch { .. })));
    }

    #[test]
    fn test_swiglu_rejects_broadcast_shapes() {
        for b_shape in [vec![1, 4], vec![4]] {
            let mut node = create_test_node(b_shape);
            let result = SwiGluProcessor.infer_types(&mut node, 28, &OutputPreferences::new());
            assert!(matches!(result, Err(ProcessError::Custom(_))));
        }
    }
}
