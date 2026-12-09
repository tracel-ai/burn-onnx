//! # Attention
//!
//! Multi-head attention with support for MHA, GQA, and MQA variants.
//!
//! **ONNX Spec**: <https://onnx.ai/onnx/operators/onnx__Attention.html>
//!
//! ## Opset Versions
//!
//! - **Opset 23**: Initial version with multi-head attention support (MHA, GQA, MQA variants)
//! - **Opset 24**: Adds the `nonpad_kv_seqlen` input
//! - **Opset 25**: Adds the `left_window_size` and `right_window_size` sliding window attributes

use derive_new::new;
use onnx_ir_derive::NodeBuilder;

use crate::ir::{ArgType, Argument, AttributeValue, DType, Node, RawNode, TensorType};
use crate::processor::{NodeProcessor, OutputPreferences, ProcessError};
use crate::proto_conversion::element_type_from_proto;

#[derive(Debug, Clone, new)]
#[allow(clippy::too_many_arguments)]
pub struct AttentionConfig {
    pub is_causal: bool,
    pub kv_num_heads: Option<usize>,
    pub q_num_heads: Option<usize>,
    pub qk_matmul_output_mode: AttentionQkMatmulOutputMode,
    pub scale: Option<f64>,
    pub softcap: f64,
    /// Float type the softmax is computed in; `None` uses the type of Q and K.
    pub softmax_precision: Option<DType>,
    /// Keys more than this many positions before a query are hidden; -1 is unbounded.
    pub left_window_size: i64,
    /// Keys more than this many positions after a query are hidden; -1 is unbounded.
    pub right_window_size: i64,
}

/// Node representation for Attention operation
#[derive(Debug, Clone, NodeBuilder)]
pub struct AttentionNode {
    pub name: String,
    pub inputs: Vec<Argument>,
    pub outputs: Vec<Argument>,
    pub config: AttentionConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AttentionQkMatmulOutputMode {
    /// Mode 0: the raw `Q * K^T` product, scaled.
    #[default]
    Matmul,
    /// Mode 1: after the softcap, before the attention mask is added.
    MatmulAfterSoftcap,
    /// Mode 2: after the softcap and the attention mask.
    MatmulPlusAttentionMask,
    /// Mode 3: after the softmax.
    MatmulAfterSoftmax,
}

fn extract_tensor<'a>(
    arg: Option<&'a Argument>,
    name: &str,
) -> Result<Option<&'a TensorType>, ProcessError> {
    match arg {
        None => Ok(None),
        Some(a) => match &a.ty {
            ArgType::Tensor(v) => Ok(Some(v)),
            _ => Err(ProcessError::Custom(format!(
                "Attention: {name} input must be a tensor"
            ))),
        },
    }
}

/// Read a head-count attribute, which must be positive.
fn head_count(name: &str, value: &AttributeValue) -> Result<usize, ProcessError> {
    let count = value.clone().into_i64()?;
    if count <= 0 {
        return Err(ProcessError::InvalidAttribute {
            name: name.to_string(),
            reason: format!("must be positive, got {count}"),
        });
    }
    Ok(count as usize)
}

/// Read a sliding window bound, which is -1 (unbounded) or nonnegative.
fn window_size(name: &str, value: &AttributeValue) -> Result<i64, ProcessError> {
    let size = value.clone().into_i64()?;
    if size < -1 {
        return Err(ProcessError::InvalidAttribute {
            name: name.to_string(),
            reason: format!("must be -1 or nonnegative, got {size}"),
        });
    }
    Ok(size)
}

/// Read `softmax_precision`, an ONNX `TensorProto` float type.
fn softmax_precision(value: &AttributeValue) -> Result<DType, ProcessError> {
    let code = value.clone().into_i64()?;
    let invalid = || ProcessError::InvalidAttribute {
        name: "softmax_precision".to_string(),
        reason: format!("must be float, float16, bfloat16 or double, got type {code}"),
    };
    let dtype = element_type_from_proto(code as i32).map_err(|_| invalid())?;
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 | DType::F64 => Ok(dtype),
        _ => Err(invalid()),
    }
}

pub(crate) struct AttentionProcessor;

impl NodeProcessor for AttentionProcessor {
    type Config = AttentionConfig;

    fn infer_types(
        &self,
        node: &mut RawNode,
        opset: usize,
        _output_preferences: &OutputPreferences,
    ) -> Result<(), ProcessError> {
        const MIN: usize = 23;

        // Attention implementation supports opset 23+
        if opset < MIN {
            return Err(ProcessError::UnsupportedOpset {
                required: MIN,
                actual: opset,
            });
        }

        if node.inputs.len() < 3 {
            return Err(ProcessError::InvalidInputCount {
                expected: 3,
                actual: node.inputs.len(),
            });
        }
        if node.outputs.is_empty() {
            return Err(ProcessError::InvalidOutputCount {
                expected: 1,
                actual: node.outputs.len(),
            });
        }

        let q = extract_tensor(node.inputs.first(), "Q")?.ok_or_else(|| {
            ProcessError::Custom("Attention: Q input must be present".to_string())
        })?;
        let k = extract_tensor(node.inputs.get(1), "K")?.ok_or_else(|| {
            ProcessError::Custom("Attention: K input must be present".to_string())
        })?;
        let v = extract_tensor(node.inputs.get(2), "V")?.ok_or_else(|| {
            ProcessError::Custom("Attention: V input must be present".to_string())
        })?;

        // Validate that Q, K, V have the same rank (output Y will be inferred)
        if q.rank != k.rank || q.rank != v.rank {
            return Err(ProcessError::Custom(
                "Attention: Q, K, V parameters must have the same rank".to_string(),
            ));
        }
        if q.rank != 3 && q.rank != 4 {
            return Err(ProcessError::Custom(
                "Attention: Q, K, V, Y parameters must have rank 3 or 4".to_string(),
            ));
        }

        let has_past_key = node.get_input(4).is_some();
        let has_past_value = node.get_input(5).is_some();
        let has_present_key = node.outputs.get(1).is_some_and(|a| !a.is_optional());
        let has_present_value = node.outputs.get(2).is_some_and(|a| !a.is_optional());

        if has_past_key != has_past_value
            || has_past_key != has_present_key
            || has_present_key != has_present_value
        {
            return Err(ProcessError::Custom(
                "Attention: past_key, past_value, present_key, present_value can only be used together".to_string(),
            ));
        }

        if let Some(lengths) = node.get_input(6) {
            if has_past_key {
                return Err(ProcessError::Custom("Attention: nonpad_kv_seqlen cannot be combined with past/present cache tensors".into()));
            }
            let count = match &lengths.ty {
                ArgType::Shape(count) => Some(*count),
                ArgType::Tensor(t) if t.rank == 1 && t.dtype == DType::I64 => {
                    t.static_shape.as_ref().and_then(|s| s[0])
                }
                _ => {
                    return Err(ProcessError::Custom(
                        "Attention: nonpad_kv_seqlen must be a rank-1 INT64 tensor".into(),
                    ));
                }
            };
            let batch = q.static_shape.as_ref().and_then(|s| s[0]);
            if let (Some(batch), Some(count)) = (batch, count)
                && batch != count
            {
                return Err(ProcessError::Custom(
                    "Attention: nonpad_kv_seqlen length must equal batch size".into(),
                ));
            }
        }

        // TODO: Validate softcap attribute range - spec doesn't specify valid range but negative values likely invalid
        // TODO: Add test for negative scale values - spec doesn't specify if scale can be negative
        // TODO: Add test for very large qk_matmul_output dimensions - potential memory issues not validated

        // Get reference to config for validation
        let config = self.extract_config(node, opset)?;

        if q.rank == 3 && (config.kv_num_heads.is_none() || config.q_num_heads.is_none()) {
            return Err(ProcessError::Custom(
                "Attention: if Q, K, V are rank 3 the kv_num_heads and q_num_heads attributes must be specified".to_string(),
            ));
        }

        // Head counts come from the attributes for rank 3 inputs and from axis 1 for
        // rank 4. Each K/V head serves q_num_heads / kv_num_heads query heads.
        let heads = |attr: Option<usize>, shape: &Option<Vec<Option<usize>>>| match q.rank {
            3 => attr,
            _ => shape.as_ref().and_then(|dims| dims[1]),
        };
        let q_heads = heads(config.q_num_heads, &q.static_shape);
        let kv_heads = heads(config.kv_num_heads, &k.static_shape);
        if q_heads == Some(0) || kv_heads == Some(0) {
            return Err(ProcessError::Custom(
                "Attention: q_num_heads and kv_num_heads must be positive".to_string(),
            ));
        }
        if let (Some(q_heads), Some(kv_heads)) = (q_heads, kv_heads)
            && q_heads % kv_heads != 0
        {
            return Err(ProcessError::Custom(format!(
                "Attention: q_num_heads ({q_heads}) must be a multiple of kv_num_heads ({kv_heads})"
            )));
        }

        // TODO: Validate dimension compatibility between Q/K/V tensors beyond just rank matching
        // TODO: Add test coverage for attention_mask with wrong rank - only rank validation on Q/K/V, not mask

        // Infer output types
        let q_rank = q.rank;
        node.outputs[0].ty = ArgType::Tensor(TensorType {
            dtype: node.inputs[0].ty.elem_type(),
            rank: q_rank,
            static_shape: None,
        });

        let past_key_dtype = node.get_input(4).map(|i| i.ty.elem_type());
        let past_value_dtype = node.get_input(5).map(|i| i.ty.elem_type());

        if let Some(present_key) = node.outputs.get_mut(1)
            && let Some(dtype) = past_key_dtype
        {
            present_key.ty = ArgType::Tensor(TensorType {
                dtype,
                rank: 4,
                static_shape: None,
            });
        }

        if let Some(present_value) = node.outputs.get_mut(2)
            && let Some(dtype) = past_value_dtype
        {
            present_value.ty = ArgType::Tensor(TensorType {
                dtype,
                rank: 4,
                static_shape: None,
            });
        }

        if let Some(qk_matmul_output) = node.outputs.get_mut(3).filter(|a| !a.is_optional()) {
            qk_matmul_output.ty = ArgType::Tensor(TensorType {
                dtype: node.inputs[0].ty.elem_type(),
                rank: 4,
                static_shape: None,
            });
        }

        Ok(())
    }

    fn extract_config(&self, node: &RawNode, _opset: usize) -> Result<Self::Config, ProcessError> {
        let _q = extract_tensor(node.inputs.first(), "Q")?.ok_or_else(|| {
            ProcessError::Custom("Attention: Q input must be present".to_string())
        })?;

        let mut is_causal = false;
        let mut kv_num_heads = None;
        let mut q_num_heads = None;
        let mut qk_matmul_output_mode = AttentionQkMatmulOutputMode::Matmul;
        let mut scale = None;
        let mut softcap = 0.0;
        let mut softmax_precision_dtype = None;
        let mut left_window_size = -1;
        let mut right_window_size = -1;

        // Extract and validate attributes
        for (key, value) in node.attrs.iter() {
            match key.as_str() {
                "is_causal" => is_causal = value.clone().into_i64()? != 0,
                "kv_num_heads" => kv_num_heads = Some(head_count(key, value)?),
                "q_num_heads" => q_num_heads = Some(head_count(key, value)?),
                "qk_matmul_output_mode" => {
                    let mode_value = value.clone().into_i64()?;
                    // Validate qk_matmul_output_mode range
                    if !(0..=3).contains(&mode_value) {
                        return Err(ProcessError::InvalidAttribute {
                            name: "qk_matmul_output_mode".to_string(),
                            reason: format!(
                                "Unexpected value for attribute qk_matmul_output_mode for Attention: {mode_value}"
                            ),
                        });
                    }
                    qk_matmul_output_mode = match mode_value {
                        0 => AttentionQkMatmulOutputMode::Matmul,
                        // The current definition (onnx >= 1.22) applies softcap
                        // before the mask, so mode 1 comes before mode 2.
                        1 => AttentionQkMatmulOutputMode::MatmulAfterSoftcap,
                        2 => AttentionQkMatmulOutputMode::MatmulPlusAttentionMask,
                        3 => AttentionQkMatmulOutputMode::MatmulAfterSoftmax,
                        _ => unreachable!(), // Already validated above
                    }
                }
                "scale" => scale = Some(value.clone().into_f32()? as f64),
                "softcap" => softcap = value.clone().into_f32()? as f64,
                "softmax_precision" => softmax_precision_dtype = Some(softmax_precision(value)?),
                "left_window_size" => left_window_size = window_size(key, value)?,
                "right_window_size" => right_window_size = window_size(key, value)?,
                _ => {}
            }
        }

        let config = AttentionConfig::new(
            is_causal,
            kv_num_heads,
            q_num_heads,
            qk_matmul_output_mode,
            scale,
            softcap,
            softmax_precision_dtype,
            left_window_size,
            right_window_size,
        );
        Ok(config)
    }

    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError> {
        let config = self.extract_config(&builder, opset)?;

        Ok(Node::Attention(AttentionNode {
            name: builder.name,
            inputs: builder.inputs,
            outputs: builder.outputs,
            config,
        }))
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
mod tests {
    use super::*;
    use crate::{ir::BoolStore, ir::DType, ir::NodeType, node::test_utils::TestNodeBuilder};
    use rstest::rstest;

    #[test]
    fn external_cache_length_validation() {
        let mut node = TestNodeBuilder::new(NodeType::Attention, "external")
            .input_tensor_f32("q", 4, Some(vec![2, 2, 2, 2]))
            .input_tensor_f32("k", 4, Some(vec![2, 1, 4, 2]))
            .input_tensor_f32("v", 4, Some(vec![2, 1, 4, 2]))
            .input_tensor_f32("", 4, None)
            .input_tensor_f32("", 4, None)
            .input_tensor_f32("", 4, None)
            .input_tensor_i64("lengths", 1, Some(vec![2]))
            .output_tensor_f32("y", 4, None)
            .build();
        let prefs = OutputPreferences::new();
        AttentionProcessor
            .infer_types(&mut node, 24, &prefs)
            .unwrap();
        for (rank, dtype, shape, message) in [
            (2, DType::I64, vec![Some(2), Some(1)], "rank-1 INT64"),
            (1, DType::I32, vec![Some(2)], "rank-1 INT64"),
            (1, DType::I64, vec![Some(3)], "batch size"),
        ] {
            let mut invalid = node.clone();
            invalid.inputs[6].ty = ArgType::Tensor(TensorType {
                rank,
                dtype,
                static_shape: Some(shape),
            });
            let err = AttentionProcessor
                .infer_types(&mut invalid, 24, &prefs)
                .unwrap_err();
            assert!(err.to_string().contains(message), "{err}");
        }
        node.inputs[4] = node.inputs[1].clone();
        node.inputs[5] = node.inputs[2].clone();
        node.outputs
            .extend([node.outputs[0].clone(), node.outputs[0].clone()]);
        let err = AttentionProcessor
            .infer_types(&mut node, 24, &prefs)
            .unwrap_err();
        assert!(err.to_string().contains("cannot be combined"), "{err}");
    }

    #[test]
    fn optional_slots_and_cache_pair_validation() {
        let mut node = TestNodeBuilder::new(NodeType::Attention, "optional")
            .input_tensor_f32("q", 4, None)
            .input_tensor_f32("k", 4, None)
            .input_tensor_f32("v", 4, None)
            .input_tensor_f32("", 4, None)
            .input_tensor_f32("", 4, None)
            .input_tensor_f32("", 4, None)
            .output_tensor_f32("y", 4, None)
            .build();
        let absent = node.inputs[3].clone();
        node.outputs
            .extend([absent.clone(), absent.clone(), absent]);
        let prefs = OutputPreferences::new();
        AttentionProcessor
            .infer_types(&mut node, 23, &prefs)
            .unwrap();
        node.outputs[3] = node.outputs[0].clone();
        node.outputs[3].name = "qk".into();
        AttentionProcessor
            .infer_types(&mut node, 23, &prefs)
            .unwrap();
        assert!(node.outputs[1].is_optional());
        assert!(node.outputs[2].is_optional());
        // Every incomplete cache combination must fail in IR, before codegen.
        for bits in 1..15 {
            let mut invalid = node.clone();
            for (bit, input) in [(0, 4), (1, 5)] {
                if bits & (1 << bit) != 0 {
                    invalid.inputs[input] = node.inputs[0].clone();
                }
            }
            for (bit, output) in [(2, 1), (3, 2)] {
                if bits & (1 << bit) != 0 {
                    invalid.outputs[output] = node.outputs[0].clone();
                }
            }
            let err = AttentionProcessor
                .infer_types(&mut invalid, 23, &prefs)
                .unwrap_err();
            assert!(
                err.to_string().contains("can only be used together"),
                "{err}"
            );
        }
    }

    fn create_test_node(
        q: Option<usize>,
        k: Option<usize>,
        v: Option<usize>,
        attn_mask: Option<(DType, usize)>,
        past_key: Option<usize>,
        past_value: Option<usize>,
        y: Option<usize>,
        present_key: Option<usize>,
        present_value: Option<usize>,
        qk_matmul_output: Option<usize>,
        is_causal: Option<i64>,
        kv_num_heads: Option<i64>,
        q_num_heads: Option<i64>,
        qk_matmul_output_mode: Option<i64>,
        scale: Option<f32>,
        softcap: Option<f32>,
        softmax_precision: Option<i64>,
    ) -> RawNode {
        let mut builder = TestNodeBuilder::new(NodeType::Attention, "test_attention");

        if let Some(rank) = q {
            builder = builder.input_tensor_f32("q", rank, None);
        }
        if let Some(rank) = k {
            builder = builder.input_tensor_f32("k", rank, None);
        }
        if let Some(rank) = v {
            builder = builder.input_tensor_f32("v", rank, None);
        }
        if let Some((ty, rank)) = attn_mask {
            builder = builder.add_input(
                "attn_mask",
                ArgType::Tensor(TensorType {
                    dtype: ty,
                    rank,
                    static_shape: None,
                }),
            );
        }
        if let Some(rank) = past_key {
            builder = builder.input_tensor_f32("past_key", rank, None);
        }
        if let Some(rank) = past_value {
            builder = builder.input_tensor_f32("past_value", rank, None);
        }
        if let Some(rank) = y {
            builder = builder.output_tensor_f32("y", rank, None);
        }
        if let Some(rank) = present_key {
            builder = builder.output_tensor_f32("present_key", rank, None);
        }
        if let Some(rank) = present_value {
            builder = builder.output_tensor_f32("present_value", rank, None);
        }
        if let Some(rank) = qk_matmul_output {
            builder = builder.output_tensor_f32("qk_matmul_output", rank, None);
        }

        if let Some(is_causal) = is_causal {
            builder = builder.attr_int("is_causal", is_causal);
        }
        if let Some(kv_num_heads) = kv_num_heads {
            builder = builder.attr_int("kv_num_heads", kv_num_heads);
        }
        if let Some(q_num_heads) = q_num_heads {
            builder = builder.attr_int("q_num_heads", q_num_heads);
        }
        if let Some(qk_matmul_output_mode) = qk_matmul_output_mode {
            builder = builder.attr_int("qk_matmul_output_mode", qk_matmul_output_mode);
        }
        if let Some(scale) = scale {
            builder = builder.attr_float("scale", scale);
        }
        if let Some(softcap) = softcap {
            builder = builder.attr_float("softcap", softcap);
        }
        if let Some(softmax_precision) = softmax_precision {
            builder = builder.attr_int("softmax_precision", softmax_precision);
        }

        builder.build()
    }

    fn create_simple_test_node(
        is_causal: Option<i64>,
        kv_num_heads: Option<i64>,
        q_num_heads: Option<i64>,
        qk_matmul_output_mode: Option<i64>,
        scale: Option<f32>,
        softcap: Option<f32>,
        softmax_precision: Option<i64>,
    ) -> RawNode {
        create_test_node(
            Some(4),
            Some(4),
            Some(4),
            None,
            None,
            None,
            Some(4),
            None,
            None,
            None,
            is_causal,
            kv_num_heads,
            q_num_heads,
            qk_matmul_output_mode,
            scale,
            softcap,
            softmax_precision,
        )
    }

    #[rstest]
    // Missing required inputs or outputs
    #[case(None, Some(4), Some(4), None, None, None, Some(4), None, None)]
    #[case(Some(4), None, Some(4), None, None, None, Some(4), None, None)]
    #[case(Some(4), Some(4), None, None, None, None, Some(4), None, None)]
    #[case(Some(4), Some(4), Some(4), None, None, None, None, None, None)]
    #[case(Some(4), Some(4), None, None, None, None, None, None, None)]
    #[case(Some(4), Some(4), Some(4), Some((DType::Bool(BoolStore::Native),2)), Some(2), None, Some(4), None, None)]
    #[case(Some(4), Some(4), Some(4), None, None, None, Some(4), Some(2), None)]
    #[case(Some(4), Some(4), Some(4), Some((DType::Bool(BoolStore::Native),2)), Some(2), Some(2), Some(4), None, None)]
    // Mismatched ranks
    #[case(Some(4), Some(3), Some(3), None, None, None, Some(3), None, None)]
    #[case(Some(3), Some(4), Some(3), None, None, None, Some(4), None, None)]
    #[case(Some(3), Some(3), Some(4), None, None, None, Some(1), None, None)]
    // 3D qkv inputs without the *_num_heads attributes
    #[case(Some(3), Some(3), Some(3), None, None, None, Some(3), None, None)]
    fn test_fail_on_invalid_inputs(
        #[case] q: Option<usize>,
        #[case] k: Option<usize>,
        #[case] v: Option<usize>,
        #[case] attn_mask: Option<(DType, usize)>,
        #[case] past_key: Option<usize>,
        #[case] past_value: Option<usize>,
        #[case] y: Option<usize>,
        #[case] present_key: Option<usize>,
        #[case] present_value: Option<usize>,
    ) {
        let node = create_test_node(
            q,
            k,
            v,
            attn_mask,
            past_key,
            past_value,
            y,
            present_key,
            present_value,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        let mut node = node;
        let processor = AttentionProcessor;
        let prefs = OutputPreferences::new();
        let _config = processor.extract_config(&node, 23).unwrap();
        let result = processor.infer_types(&mut node, 23, &prefs);
        assert!(result.is_err());
    }

    #[test]
    fn test_softcap() {
        let node = create_simple_test_node(None, None, None, None, None, Some(2.0), None);
        let mut node = node;
        let processor = AttentionProcessor;
        let prefs = OutputPreferences::new();
        let config = processor.extract_config(&node, 23).unwrap();
        processor.infer_types(&mut node, 23, &prefs).unwrap();
        assert_eq!(config.softcap, 2.0);
    }

    #[test]
    fn test_custom_scale() {
        let node = create_simple_test_node(None, None, None, None, Some(2.0), None, None);
        let mut node = node;
        let processor = AttentionProcessor;
        let prefs = OutputPreferences::new();
        let config = processor.extract_config(&node, 23).unwrap();
        processor.infer_types(&mut node, 23, &prefs).unwrap();
        assert_eq!(config.scale, Some(2.0));
    }

    #[test]
    fn test_is_causal() {
        let node = create_simple_test_node(Some(1), None, None, None, None, None, None);
        let mut node = node;
        let processor = AttentionProcessor;
        let prefs = OutputPreferences::new();
        let config = processor.extract_config(&node, 23).unwrap();
        processor.infer_types(&mut node, 23, &prefs).unwrap();
        assert!(config.is_causal);
    }

    #[rstest]
    #[case(0, AttentionQkMatmulOutputMode::Matmul)]
    #[case(1, AttentionQkMatmulOutputMode::MatmulAfterSoftcap)]
    #[case(2, AttentionQkMatmulOutputMode::MatmulPlusAttentionMask)]
    #[case(3, AttentionQkMatmulOutputMode::MatmulAfterSoftmax)]
    fn test_qk_matmul_output(#[case] raw: i64, #[case] mode: AttentionQkMatmulOutputMode) {
        let node = create_simple_test_node(None, None, None, Some(raw), None, None, None);
        let mut node = node;
        let processor = AttentionProcessor;
        let prefs = OutputPreferences::new();
        let config = processor.extract_config(&node, 23).unwrap();
        processor.infer_types(&mut node, 23, &prefs).unwrap();
        assert_eq!(config.qk_matmul_output_mode, mode);
    }

    fn heads_node(rank: usize, heads: [i64; 2], shapes: Option<[usize; 2]>) -> RawNode {
        let (q_shape, kv_shape) = match shapes {
            Some([q, kv]) => (Some(vec![1, q, 4, 8]), Some(vec![1, kv, 4, 8])),
            None => (None, None),
        };
        let mut builder = TestNodeBuilder::new(NodeType::Attention, "test_attention")
            .input_tensor_f32("q", rank, q_shape)
            .input_tensor_f32("k", rank, kv_shape.clone())
            .input_tensor_f32("v", rank, kv_shape)
            .output_tensor_f32("y", rank, None);
        if rank == 3 {
            builder = builder
                .attr_int("q_num_heads", heads[0])
                .attr_int("kv_num_heads", heads[1]);
        }
        builder.build()
    }

    fn infer(mut node: RawNode) -> Result<(), ProcessError> {
        AttentionProcessor.infer_types(&mut node, 23, &OutputPreferences::new())
    }

    #[test]
    fn test_accepts_grouped_heads() {
        assert!(infer(heads_node(3, [8, 2], None)).is_ok());
        assert!(infer(heads_node(4, [0, 0], Some([8, 2]))).is_ok());
    }

    #[test]
    fn test_rejects_heads_not_divisible() {
        assert!(matches!(
            infer(heads_node(3, [6, 4], None)),
            Err(ProcessError::Custom(msg)) if msg.contains("multiple of kv_num_heads")
        ));
        assert!(matches!(
            infer(heads_node(4, [0, 0], Some([6, 4]))),
            Err(ProcessError::Custom(msg)) if msg.contains("multiple of kv_num_heads")
        ));
    }

    #[test]
    fn test_rejects_non_positive_head_count() {
        assert!(matches!(
            infer(heads_node(3, [8, -2], None)),
            Err(ProcessError::InvalidAttribute { ref name, .. }) if name == "kv_num_heads"
        ));
    }

    fn extract(node: &RawNode) -> Result<AttentionConfig, ProcessError> {
        AttentionProcessor.extract_config(node, 25)
    }

    #[test]
    fn test_softmax_precision() {
        let node = create_simple_test_node(None, None, None, None, None, None, Some(11));
        assert_eq!(extract(&node).unwrap().softmax_precision, Some(DType::F64));
        // INT64 is not a float type.
        let node = create_simple_test_node(None, None, None, None, None, None, Some(7));
        assert!(matches!(
            extract(&node),
            Err(ProcessError::InvalidAttribute { ref name, .. }) if name == "softmax_precision"
        ));
    }

    #[test]
    fn test_window_sizes() {
        let window = |left: i64, right: i64| {
            let node = TestNodeBuilder::new(NodeType::Attention, "test_attention")
                .input_tensor_f32("q", 4, None)
                .input_tensor_f32("k", 4, None)
                .input_tensor_f32("v", 4, None)
                .output_tensor_f32("y", 4, None)
                .attr_int("left_window_size", left)
                .attr_int("right_window_size", right)
                .build();
            extract(&node)
        };
        let config = window(2, -1).unwrap();
        assert_eq!((config.left_window_size, config.right_window_size), (2, -1));
        let node = create_simple_test_node(None, None, None, None, None, None, None);
        let config = extract(&node).unwrap();
        assert_eq!(
            (config.left_window_size, config.right_window_size),
            (-1, -1)
        );
        assert!(matches!(
            window(1, -2),
            Err(ProcessError::InvalidAttribute { ref name, .. }) if name == "right_window_size"
        ));
    }
}
