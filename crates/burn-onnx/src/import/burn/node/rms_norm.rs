use super::prelude::*;

impl NodeCodegen for onnx_ir::node::rms_norm::RmsNormalizationNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let input_arg = &self.inputs[0];
        let scale_arg = &self.inputs[1];
        let rank = input_arg.ty.rank();
        let axis = self.config.axis.rem_euclid(rank as i64) as usize;
        let axes = (axis..rank).collect::<Vec<_>>().to_tokens();
        let epsilon = self.config.epsilon;

        // Scale broadcasts against the trailing axes, so a lower rank gains leading axes.
        let scale = scope.arg(scale_arg);
        let scale = if scale_arg.ty.rank() < rank {
            let r = rank.to_tokens();
            quote! { #scale.unsqueeze::<#r>() }
        } else {
            scale
        };

        // The RMS and the division run in stash_type; the result is cast back to X's type
        // before the scale multiplication.
        let input_dtype = input_arg.ty.elem_type();
        let stash_type = self.config.stash_type;
        let (to_stash, normalized) = if input_dtype == stash_type {
            (quote! {}, quote! { x / rms })
        } else {
            let stash_tokens = stash_type.to_tokens();
            let input_tokens = input_dtype.to_tokens();
            (
                quote! { .cast(#stash_tokens) },
                quote! { (x / rms).cast(#input_tokens) },
            )
        };

        let input = scope.arg(input_arg);
        let output = arg_to_ident(&self.outputs[0]);

        // Scale is read before the block so its temporaries cannot shadow it.
        quote! {
            let #output = #scale * {
                let x = #input #to_stash;
                let rms = x.clone().square().mean_dims(&#axes).add_scalar(#epsilon).sqrt();
                #normalized
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::node::rms_norm::{
        RmsNormConfig, RmsNormalizationNode, RmsNormalizationNodeBuilder,
    };

    fn create_node(dtype: DType, scale_rank: usize, config: RmsNormConfig) -> RmsNormalizationNode {
        RmsNormalizationNodeBuilder::new("rms_norm1")
            .input_tensor("input", 3, dtype)
            .input_tensor("scale", scale_rank, dtype)
            .output_tensor("output", 3, dtype)
            .config(config)
            .build()
    }

    #[test]
    fn test_rms_norm_last_axis() {
        let node = create_node(DType::F32, 1, RmsNormConfig::default());
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>, scale: Tensor<1>) -> Tensor<3> {
            let output = scale.unsqueeze::<3>()
                * {
                    let x = input;
                    let rms = x.clone().square().mean_dims(&[2]).add_scalar(0.00001f64).sqrt();
                    x / rms
                };
            output
        }
        ");
    }

    #[test]
    fn test_rms_norm_multi_axis_full_rank_scale() {
        let node = create_node(DType::F32, 3, RmsNormConfig::new(0, 0.1, DType::F32));
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>, scale: Tensor<3>) -> Tensor<3> {
            let output = scale
                * {
                    let x = input;
                    let rms = x.clone().square().mean_dims(&[0, 1, 2]).add_scalar(0.1f64).sqrt();
                    x / rms
                };
            output
        }
        ");
    }

    #[test]
    fn test_rms_norm_f16_stashed_in_f32() {
        let node = create_node(DType::F16, 2, RmsNormConfig::new(-2, 1e-5, DType::F32));
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>, scale: Tensor<2>) -> Tensor<3> {
            let output = scale.unsqueeze::<3>()
                * {
                    let x = input.cast(burn::tensor::DType::F32);
                    let rms = x
                        .clone()
                        .square()
                        .mean_dims(&[1, 2])
                        .add_scalar(0.00001f64)
                        .sqrt();
                    (x / rms).cast(burn::tensor::DType::F16)
                };
            output
        }
        ");
    }

    #[test]
    fn test_rms_norm_with_clone() {
        let node = create_node(DType::F32, 1, RmsNormConfig::default());
        let code = codegen_forward_with_clone(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>, scale: Tensor<1>) -> Tensor<3> {
            let output = scale.clone().unsqueeze::<3>()
                * {
                    let x = input.clone();
                    let rms = x.clone().square().mean_dims(&[2]).add_scalar(0.00001f64).sqrt();
                    x / rms
                };
            output
        }
        ");
    }
}
