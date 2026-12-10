use super::prelude::*;

impl NodeCodegen for onnx_ir::swiglu::SwiGluNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let gate = scope.arg(&self.inputs[0]);
        let value = scope.arg(&self.inputs[1]);
        let output = arg_to_ident(&self.outputs[0]);

        if self.config.alpha == 1.0 {
            quote! {
                let #output = burn::tensor::activation::silu(#gate) * #value;
            }
        } else {
            let alpha = self.config.alpha.to_tokens();
            quote! {
                let #output = #gate.clone() * burn::tensor::activation::sigmoid(#gate * #alpha) * #value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::swiglu::{SwiGluConfig, SwiGluNode, SwiGluNodeBuilder};

    fn create_swiglu_node(alpha: f64) -> SwiGluNode {
        SwiGluNodeBuilder::new("swiglu1")
            .input_tensor("gate", 2, DType::F32)
            .input_tensor("value", 2, DType::F32)
            .output_tensor("output", 2, DType::F32)
            .config(SwiGluConfig::new(alpha))
            .build()
    }

    #[test]
    fn test_swiglu_forward_default_alpha() {
        let code = codegen_forward_default(&create_swiglu_node(1.0));
        assert_snapshot!(code, @r"
        pub fn forward(&self, gate: Tensor<2>, value: Tensor<2>) -> Tensor<2> {
            let output = burn::tensor::activation::silu(gate) * value;
            output
        }
        ");
    }

    #[test]
    fn test_swiglu_forward_custom_alpha() {
        let code = codegen_forward_default(&create_swiglu_node(0.5));
        assert_snapshot!(code, @r"
        pub fn forward(&self, gate: Tensor<2>, value: Tensor<2>) -> Tensor<2> {
            let output = gate.clone() * burn::tensor::activation::sigmoid(gate * 0.5) * value;
            output
        }
        ");
    }

    #[test]
    fn test_swiglu_forward_with_clone() {
        let code = codegen_forward_with_clone(&create_swiglu_node(0.5));
        assert_snapshot!(code, @r"
        pub fn forward(&self, gate: Tensor<2>, value: Tensor<2>) -> Tensor<2> {
            let output = gate.clone().clone()
                * burn::tensor::activation::sigmoid(gate.clone() * 0.5) * value.clone();
            output
        }
        ");
    }
}
