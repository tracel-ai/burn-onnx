use super::broadcast_helpers;
use super::prelude::*;
use burn::tensor::Shape;
use burn_pack::Tensor as PackTensor;
use onnx_ir::ir::ArgType;
use onnx_ir::prelu::PReluNode;

/// True when the slope (input[1]) was lifted to a static initializer.
/// When false, slope arrives as a runtime forward parameter.
fn slope_is_static(node: &PReluNode) -> bool {
    node.inputs.get(1).is_some_and(|s| s.is_static())
}

/// True for a 1-D slope that lines up with the channel axis instead of the last axis (opset < 7).
fn is_legacy_channel_slope(node: &PReluNode) -> bool {
    node.config.channel_slope && node.inputs[1].ty.rank() == 1
}

/// True when the slope can be held by a `burn::nn::PRelu` module, which only supports float tensors
/// and one shared value or one value per entry of axis 1. Any other slope is applied element-wise.
///
/// ONNX broadcasts the slope, so its element count alone does not say which axis it belongs to:
/// for a rank-4 input `[C, 1, 1]` is per channel, while `[C]` follows the last axis.
fn uses_module(node: &PReluNode) -> bool {
    if !slope_is_static(node) || !node.inputs[1].ty.elem_type().is_float() {
        return false;
    }
    if is_legacy_channel_slope(node) {
        return true;
    }
    let Some(shape) = node.inputs[1].ty.static_shape_known() else {
        // Scalar slope
        return true;
    };
    let x_rank = node.inputs[0].ty.rank();
    let leading = x_rank.saturating_sub(shape.len());
    shape
        .iter()
        .enumerate()
        .all(|(i, &dim)| dim == 1 || i + leading == 1)
}

/// Shape of the parameter that holds a static slope outside the module. A scalar is stored as `[1]`.
fn slope_param_shape(node: &PReluNode) -> Vec<usize> {
    node.inputs[1]
        .ty
        .static_shape_known()
        .filter(|shape| !shape.is_empty())
        .unwrap_or_else(|| vec![1])
}

/// Calculate num_parameters from slope tensor's static shape.
fn num_parameters(node: &PReluNode) -> usize {
    node.inputs
        .get(1)
        .and_then(|slope| {
            if let ArgType::Tensor(tensor) = &slope.ty {
                tensor.static_shape_known()
            } else {
                None
            }
        })
        .map(|shape| shape.iter().product())
        .unwrap_or(1)
}

impl NodeCodegen for PReluNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn field(&self) -> Option<Field> {
        if !slope_is_static(self) {
            return None;
        }
        let name = Ident::new(&self.name, Span::call_site());

        if !uses_module(self) {
            // Keep the slope as a parameter in its own shape. The zeros are a placeholder until
            // the burnpack weights load.
            let dtype = self.inputs[1].ty.elem_type();
            let shape = slope_param_shape(self);
            let rank = shape.len().to_tokens();
            let shape = shape.to_tokens();
            let dtype_tokens = dtype.to_tokens();
            // Only float tensors can require gradients.
            let trainable = dtype.is_float();
            let (kind, require_grad, set_require_grad) = if trainable {
                (
                    quote! { #rank },
                    quote! { require_grad },
                    quote! { .set_require_grad(require_grad) },
                )
            } else {
                (quote! { #rank, Int }, quote! { _require_grad }, quote! {})
            };
            let ty = quote! { burn::module::Param<Tensor<#kind>> };
            let init = quote! {
                let #name: #ty = burn::module::Param::uninitialized(
                    burn::module::ParamId::new(),
                    move |device, #require_grad| {
                        Tensor::<#kind>::zeros(#shape, (device, #dtype_tokens)) #set_require_grad
                    },
                    device.clone(),
                    #trainable,
                    #shape.into(),
                );
            };
            return Some(Field::new(self.name.clone(), ty, init));
        }

        let n = num_parameters(self).to_tokens();
        Some(Field::new(
            self.name.clone(),
            quote! { PRelu },
            quote! { let #name = PReluConfig::new().with_num_parameters(#n).init(device); },
        ))
    }

    fn collect_tensors(&self, field_name: &str) -> Vec<PackTensor> {
        use crate::burn::node_traits::create_deferred_tensor;

        if slope_is_static(self) && !uses_module(self) {
            // The field is the parameter itself, so there is no `.alpha` below it.
            return create_deferred_tensor(&self.inputs[1], field_name)
                .map(|mut tensor| {
                    tensor.shape = Shape::from(slope_param_shape(self));
                    tensor
                })
                .into_iter()
                .collect();
        }

        let mut tensors = vec![];

        if let Some(alpha_input) = self.inputs.get(1) {
            let alpha_path = format!("{}.alpha", field_name);
            if let Some(mut tensor) = create_deferred_tensor(alpha_input, &alpha_path) {
                tensor.shape = Shape::from([num_parameters(self)]);
                tensors.push(tensor);
            }
        }

        tensors
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let x_arg = self.inputs.first().unwrap();
        let output = arg_to_ident(self.outputs.first().unwrap());
        let x = scope.arg(x_arg);

        let field = Ident::new(&self.name, Span::call_site());

        if uses_module(self) {
            return quote! {
                let #output = self.#field.forward(#x);
            };
        }

        let slope_arg = &self.inputs[1];
        let slope = if slope_is_static(self) {
            quote! { self.#field.val() }
        } else {
            scope.arg(slope_arg)
        };
        let x_rank = x_arg.ty.rank();
        let slope_rank = if slope_is_static(self) {
            slope_param_shape(self).len()
        } else {
            slope_arg.ty.rank()
        };
        let slope_aligned = if is_legacy_channel_slope(self) && x_rank > 1 {
            // `[C]` becomes `[1, C, 1, ...]`.
            let dims = (0..x_rank as isize).filter(|&dim| dim != 1);
            quote! { (#slope).unsqueeze_dims(&[#(#dims),*]) }
        } else {
            // Right-align slope to x's rank so element-wise broadcasting follows the
            // ONNX numpy-style rules (slope shapes like `[C]` or `[C, 1, 1]` need
            // leading 1s prepended to match `x`'s rank before the multiply).
            broadcast_helpers::leading_broadcast(slope, slope_rank, x_rank)
        };

        quote! {
            let #output = {
                let x = #x;
                x.clone()
                    .clamp_min(0_f64)
                    .add(#slope_aligned.mul(x.clamp_max(0_f64)))
            };
        }
    }

    fn register_imports(&self, imports: &mut BurnImports) {
        if uses_module(self) {
            imports.register("burn::nn::PRelu");
            imports.register("burn::nn::PReluConfig");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::prelu::{PReluConfig, PReluNodeBuilder};

    #[test]
    fn test_prelu_forward_static_slope() {
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::F32)
            .input_static_tensor_shape("slope", vec![64, 1, 1], DType::F32)
            .output_tensor("output", 4, DType::F32)
            .config(PReluConfig::default())
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
            let output = self.prelu1.forward(input);
            output
        }
        ");
    }

    #[test]
    fn test_prelu_field_with_channel_slope() {
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::F32)
            .input_static_tensor_shape("slope", vec![64, 1, 1], DType::F32)
            .output_tensor("output", 4, DType::F32)
            .config(PReluConfig::default())
            .build();
        let code = codegen_field_init(&node);
        assert_snapshot!(code, @"let prelu1 = PReluConfig::new().with_num_parameters(64).init(device);");
    }

    #[test]
    fn test_prelu_field_with_scalar_slope() {
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::F32)
            .input_static_tensor_shape("slope", vec![1], DType::F32)
            .output_tensor("output", 4, DType::F32)
            .config(PReluConfig::default())
            .build();
        let code = codegen_field_init(&node);
        assert_snapshot!(code, @"let prelu1 = PReluConfig::new().with_num_parameters(1).init(device);");
    }

    #[test]
    fn test_prelu_forward_dynamic_slope_per_channel() {
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::F32)
            .input_tensor_shape("slope", vec![64, 1, 1], DType::F32)
            .output_tensor("output", 4, DType::F32)
            .config(PReluConfig::default())
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>, slope: Tensor<3>) -> Tensor<4> {
            let output = {
                let x = input;
                x.clone()
                    .clamp_min(0_f64)
                    .add((slope).unsqueeze_dims(&[0isize]).mul(x.clamp_max(0_f64)))
            };
            output
        }
        ");
    }

    #[test]
    fn test_prelu_forward_dynamic_slope_same_rank() {
        // Slope already matches x's rank: no leading_broadcast unsqueeze.
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 3, DType::F32)
            .input_tensor("slope", 3, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .config(PReluConfig::default())
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>, slope: Tensor<3>) -> Tensor<3> {
            let output = {
                let x = input;
                x.clone().clamp_min(0_f64).add(slope.mul(x.clamp_max(0_f64)))
            };
            output
        }
        ");
    }

    #[test]
    fn test_prelu_field_dynamic_slope_emits_no_field() {
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::F32)
            .input_tensor_shape("slope", vec![64, 1, 1], DType::F32)
            .output_tensor("output", 4, DType::F32)
            .config(PReluConfig::default())
            .build();
        let code = codegen_field_init(&node);
        assert_eq!(code, "");
    }

    fn static_slope_node(slope: Vec<usize>, channel_slope: bool) -> onnx_ir::prelu::PReluNode {
        PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::F32)
            .input_static_tensor_shape("slope", slope, DType::F32)
            .output_tensor("output", 4, DType::F32)
            .config(PReluConfig { channel_slope })
            .build()
    }

    #[test]
    fn test_prelu_static_slope_along_last_axis() {
        let node = static_slope_node(vec![64], false);
        assert_snapshot!(codegen_field_init(&node), @"
        let prelu1: burn::module::Param<Tensor<1>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, require_grad| {
                Tensor::<1>::zeros([64], (device, burn::tensor::DType::F32))
                    .set_require_grad(require_grad)
            },
            device.clone(),
            true,
            [64].into(),
        );
        ");
        assert_snapshot!(codegen_forward_default(&node), @"
        pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
            let output = {
                let x = input;
                x.clone()
                    .clamp_min(0_f64)
                    .add(
                        (self.prelu1.val())
                            .unsqueeze_dims(&[0isize, 1isize, 2isize])
                            .mul(x.clamp_max(0_f64)),
                    )
            };
            output
        }
        ");
    }

    #[test]
    fn test_prelu_static_int_slope() {
        // `burn::nn::PRelu` is float only, so even a per-channel slope stays a parameter.
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::I32)
            .input_static_tensor_shape("slope", vec![64, 1, 1], DType::I32)
            .output_tensor("output", 4, DType::I32)
            .config(PReluConfig::default())
            .build();
        assert_snapshot!(codegen_field_init(&node), @"
        let prelu1: burn::module::Param<Tensor<3, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| {
                Tensor::<3, Int>::zeros([64, 1, 1], (device, burn::tensor::DType::I32))
            },
            device.clone(),
            false,
            [64, 1, 1].into(),
        );
        ");
        assert_snapshot!(codegen_forward_default(&node), @"
        pub fn forward(&self, input: Tensor<4, Int>) -> Tensor<4, Int> {
            let output = {
                let x = input;
                x.clone()
                    .clamp_min(0_f64)
                    .add((self.prelu1.val()).unsqueeze_dims(&[0isize]).mul(x.clamp_max(0_f64)))
            };
            output
        }
        ");
    }

    #[test]
    fn test_prelu_static_int_scalar_slope() {
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::I32)
            .input_static_tensor_shape("slope", vec![], DType::I32)
            .output_tensor("output", 4, DType::I32)
            .config(PReluConfig::default())
            .build();
        assert_snapshot!(codegen_field_init(&node), @"
        let prelu1: burn::module::Param<Tensor<1, Int>> = burn::module::Param::uninitialized(
            burn::module::ParamId::new(),
            move |device, _require_grad| {
                Tensor::<1, Int>::zeros([1], (device, burn::tensor::DType::I32))
            },
            device.clone(),
            false,
            [1].into(),
        );
        ");
        assert_snapshot!(codegen_forward_default(&node), @"
        pub fn forward(&self, input: Tensor<4, Int>) -> Tensor<4, Int> {
            let output = {
                let x = input;
                x.clone()
                    .clamp_min(0_f64)
                    .add(
                        (self.prelu1.val())
                            .unsqueeze_dims(&[0isize, 1isize, 2isize])
                            .mul(x.clamp_max(0_f64)),
                    )
            };
            output
        }
        ");
    }

    #[test]
    fn test_prelu_static_slope_same_rank() {
        let node = static_slope_node(vec![1, 1, 1, 64], false);
        assert_snapshot!(codegen_forward_default(&node), @"
        pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
            let output = {
                let x = input;
                x.clone().clamp_min(0_f64).add(self.prelu1.val().mul(x.clamp_max(0_f64)))
            };
            output
        }
        ");
    }

    #[test]
    fn test_prelu_static_same_rank_channel_slope_uses_module() {
        let node = static_slope_node(vec![1, 64, 1, 1], false);
        assert_snapshot!(codegen_forward_default(&node), @"
        pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
            let output = self.prelu1.forward(input);
            output
        }
        ");
    }

    #[test]
    fn test_prelu_legacy_static_slope_uses_module() {
        let node = static_slope_node(vec![64], true);
        assert_snapshot!(codegen_field_init(&node), @"let prelu1 = PReluConfig::new().with_num_parameters(64).init(device);");
        assert_snapshot!(codegen_forward_default(&node), @"
        pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
            let output = self.prelu1.forward(input);
            output
        }
        ");
    }

    #[test]
    fn test_prelu_legacy_dynamic_slope_follows_channel_axis() {
        let node = PReluNodeBuilder::new("prelu1")
            .input_tensor("input", 4, DType::F32)
            .input_tensor_shape("slope", vec![64], DType::F32)
            .output_tensor("output", 4, DType::F32)
            .config(PReluConfig {
                channel_slope: true,
            })
            .build();
        assert_snapshot!(codegen_forward_default(&node), @"
        pub fn forward(&self, input: Tensor<4>, slope: Tensor<1>) -> Tensor<4> {
            let output = {
                let x = input;
                x.clone()
                    .clamp_min(0_f64)
                    .add(
                        (slope).unsqueeze_dims(&[0isize, 2isize, 3isize]).mul(x.clamp_max(0_f64)),
                    )
            };
            output
        }
        ");
    }
}
