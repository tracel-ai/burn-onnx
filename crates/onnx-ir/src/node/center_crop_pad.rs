//! # CenterCropPad
//!
//! Center crops or pads an input to the given dimensions. Axes listed in `axes`
//! (all axes by default) are resized to the matching entry of `shape`; other
//! axes are left unchanged. Crop windows start at `(in - out) / 2` (rounded
//! down); padding is split evenly with the extra element on the end side. The
//! pad value is zero.
//!
//! **ONNX Spec**: <https://onnx.ai/onnx/operators/onnx__CenterCropPad.html>
//!
//! ## Opset Versions
//! - **Opset 18**: Initial version

use derive_new::new;
use onnx_ir_derive::NodeBuilder;

use crate::ir::{ArgType, Argument, Node, RawNode, RuntimeInputRef, TensorDataExt, TensorType};
use crate::processor::{
    InputSpec, NodeProcessor, NodeSpec, OutputPreferences, OutputSpec, ProcessError,
};

/// Target dimensions for CenterCropPad, either known at import time or read at runtime.
#[derive(Debug, Clone)]
pub enum CenterCropPadShape {
    /// Target dimensions known at compile time (one per entry of `axes`).
    Static(Vec<i64>),
    /// Target dimensions supplied by a runtime input.
    Runtime(RuntimeInputRef),
}

impl Default for CenterCropPadShape {
    fn default() -> Self {
        CenterCropPadShape::Static(vec![])
    }
}

/// Configuration for the CenterCropPad operation.
#[derive(Debug, Clone, Default, new)]
pub struct CenterCropPadConfig {
    /// Target dimensions (the `shape` input).
    pub shape: CenterCropPadShape,
    /// Axes the target dimensions refer to, stored verbatim from the ONNX
    /// attribute (may be negative). `None` means all axes.
    pub axes: Option<Vec<i64>>,
}

/// Node representation for CenterCropPad operation
#[derive(Debug, Clone, NodeBuilder)]
pub struct CenterCropPadNode {
    pub name: String,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    pub config: CenterCropPadConfig,
}

pub(crate) struct CenterCropPadProcessor;

impl NodeProcessor for CenterCropPadProcessor {
    type Config = CenterCropPadConfig;

    fn spec(&self) -> NodeSpec {
        NodeSpec {
            min_opset: 18,
            max_opset: None,
            inputs: InputSpec::Exact(2),
            outputs: OutputSpec::Exact(1),
        }
    }

    fn lift_constants(&self, node: &mut RawNode, _opset: usize) -> Result<(), ProcessError> {
        if node.inputs[1].is_constant() {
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
        let config = self.extract_config(node, opset)?;

        let (rank, dtype, input_shape) = match &node.inputs[0].ty {
            ArgType::Tensor(t) => (t.rank, t.dtype, t.static_shape.clone()),
            other => {
                return Err(ProcessError::TypeMismatch {
                    expected: "Tensor".to_string(),
                    actual: format!("{other:?}"),
                });
            }
        };

        let shape_len = match &node.inputs[1].ty {
            ArgType::Tensor(t) if t.rank == 1 => t
                .static_shape
                .as_ref()
                .and_then(|s| s.first().copied().flatten()),
            ArgType::Shape(n) => Some(*n),
            other => {
                return Err(ProcessError::TypeMismatch {
                    expected: "rank 1 Tensor or Shape for 'shape'".to_string(),
                    actual: format!("{other:?}"),
                });
            }
        };

        let axes = normalize_axes(config.axes.as_deref(), rank)?;

        let static_values = match &config.shape {
            CenterCropPadShape::Static(values) => Some(values.as_slice()),
            CenterCropPadShape::Runtime(_) => None,
        };
        let shape_len = static_values.map(|v| v.len()).or(shape_len);
        if let Some(len) = shape_len
            && len != axes.len()
        {
            return Err(ProcessError::Custom(format!(
                "CenterCropPad: 'shape' has {len} elements but {} axes are selected",
                axes.len()
            )));
        }
        let static_dims = static_values
            .map(|values| {
                values
                    .iter()
                    .map(|&d| {
                        usize::try_from(d).map_err(|_| {
                            ProcessError::Custom(format!(
                                "CenterCropPad: 'shape' values must be non-negative and fit in usize, got {d}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;

        let mut static_shape = input_shape.unwrap_or_else(|| vec![None; rank]);
        static_shape.resize(rank, None);
        for (slot, &axis) in axes.iter().enumerate() {
            static_shape[axis] = static_dims.as_ref().map(|dims| dims[slot]);
        }

        node.outputs[0].ty = ArgType::Tensor(TensorType {
            dtype,
            rank,
            static_shape: Some(static_shape),
        });

        Ok(())
    }

    fn native_shape_inputs(&self) -> &'static [usize] {
        &[1]
    }

    fn extract_config(&self, node: &RawNode, _opset: usize) -> Result<Self::Config, ProcessError> {
        let axes = node
            .attrs
            .get("axes")
            .map(|v| v.clone().into_i64s())
            .transpose()?;

        let shape_input = &node.inputs[1];
        let shape = match shape_input.value() {
            Some(data) => CenterCropPadShape::Static(data.to_i64_vec().map_err(|_| {
                ProcessError::TypeMismatch {
                    expected: "Int32 or Int64 'shape'".to_string(),
                    actual: format!("{:?}", data.elem_type()),
                }
            })?),
            None => CenterCropPadShape::Runtime(RuntimeInputRef::new(shape_input.name.clone(), 1)),
        };

        Ok(CenterCropPadConfig { shape, axes })
    }

    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError> {
        let config = self.extract_config(&builder, opset)?;

        Ok(Node::CenterCropPad(CenterCropPadNode {
            name: builder.name,
            inputs: builder.inputs,
            outputs: builder.outputs,
            config,
        }))
    }
}

/// Resolve the `axes` attribute against the input rank (all axes when absent).
fn normalize_axes(axes: Option<&[i64]>, rank: usize) -> Result<Vec<usize>, ProcessError> {
    let Some(axes) = axes else {
        return Ok((0..rank).collect());
    };
    let mut seen = vec![false; rank];
    axes.iter()
        .map(|&axis| {
            let normalized = if axis < 0 { axis + rank as i64 } else { axis };
            if normalized < 0 || normalized >= rank as i64 {
                return Err(ProcessError::Custom(format!(
                    "CenterCropPad: axis {axis} is out of range for rank {rank}"
                )));
            }
            let normalized = normalized as usize;
            if std::mem::replace(&mut seen[normalized], true) {
                return Err(ProcessError::Custom(format!(
                    "CenterCropPad: axis {axis} is repeated"
                )));
            }
            Ok(normalized)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{DType, NodeType};
    use crate::node::test_utils::TestNodeBuilder;

    fn builder(axes: Option<Vec<i64>>) -> TestNodeBuilder {
        let builder = TestNodeBuilder::new(NodeType::CenterCropPad, "test_ccp").input_tensor_f32(
            "input",
            3,
            Some(vec![20, 8, 3]),
        );
        match axes {
            Some(axes) => builder.attr_ints("axes", axes),
            None => builder,
        }
    }

    fn infer(mut node: RawNode) -> Result<(CenterCropPadConfig, RawNode), ProcessError> {
        let processor = CenterCropPadProcessor;
        processor.infer_types(&mut node, 18, &OutputPreferences::new())?;
        let config = processor.extract_config(&node, 18)?;
        Ok((config, node))
    }

    fn output_static_shape(node: &RawNode) -> Vec<Option<usize>> {
        match &node.outputs[0].ty {
            ArgType::Tensor(t) => t.static_shape.clone().unwrap(),
            other => panic!("expected tensor output, got {other:?}"),
        }
    }

    #[test]
    fn test_static_shape_all_axes() {
        let node = builder(None)
            .input_tensor_i64_data("shape", vec![10, 7, 3], vec![3])
            .output_tensor_f32("output", 3, None)
            .build_with_graph_data(18);
        let (config, node) = infer(node).unwrap();
        assert!(matches!(&config.shape, CenterCropPadShape::Static(v) if v == &vec![10, 7, 3]));
        assert_eq!(config.axes, None);
        assert_eq!(output_static_shape(&node), vec![Some(10), Some(7), Some(3)]);
    }

    #[test]
    fn test_static_shape_negative_axes() {
        let node = builder(Some(vec![-3, -2]))
            .input_tensor_i64_data("shape", vec![10, 9], vec![2])
            .output_tensor_f32("output", 3, None)
            .build_with_graph_data(18);
        let (config, node) = infer(node).unwrap();
        assert_eq!(config.axes, Some(vec![-3, -2]));
        assert_eq!(output_static_shape(&node), vec![Some(10), Some(9), Some(3)]);
    }

    #[test]
    fn test_runtime_shape_marks_axes_dynamic() {
        let node = builder(Some(vec![1, 2]))
            .input_tensor_i64("shape", 1, Some(vec![2]))
            .output_tensor_f32("output", 3, None)
            .build();
        let (config, node) = infer(node).unwrap();
        assert!(matches!(&config.shape, CenterCropPadShape::Runtime(r) if r.name == "shape"));
        assert_eq!(output_static_shape(&node), vec![Some(20), None, None]);
    }

    #[test]
    fn test_shape_length_mismatch_rejected() {
        let node = builder(Some(vec![0, 1]))
            .input_tensor_i64_data("shape", vec![10, 7, 3], vec![3])
            .output_tensor_f32("output", 3, None)
            .build_with_graph_data(18);
        let err = infer(node).unwrap_err();
        assert!(matches!(err, ProcessError::Custom(ref m) if m.contains("3 elements")));
    }

    #[test]
    fn test_axis_out_of_range_rejected() {
        let node = builder(Some(vec![3]))
            .input_tensor_i64("shape", 1, Some(vec![1]))
            .output_tensor_f32("output", 3, None)
            .build();
        let err = infer(node).unwrap_err();
        assert!(matches!(err, ProcessError::Custom(ref m) if m.contains("out of range")));
    }

    #[test]
    fn test_negative_shape_value_rejected() {
        let node = builder(Some(vec![0]))
            .input_tensor_i64_data("shape", vec![-1], vec![1])
            .output_tensor_f32("output", 3, None)
            .build_with_graph_data(18);
        let err = infer(node).unwrap_err();
        assert!(matches!(err, ProcessError::Custom(ref m) if m.contains("non-negative")));
    }

    #[test]
    fn test_output_dtype_follows_input() {
        let node = TestNodeBuilder::new(NodeType::CenterCropPad, "test_ccp")
            .input_tensor_i64("input", 2, None)
            .input_tensor_i64_data("shape", vec![4, 4], vec![2])
            .output_tensor_f32("output", 2, None)
            .build_with_graph_data(18);
        let (_, node) = infer(node).unwrap();
        match &node.outputs[0].ty {
            ArgType::Tensor(t) => assert_eq!(t.dtype, DType::I64),
            other => panic!("expected tensor output, got {other:?}"),
        }
    }
}
