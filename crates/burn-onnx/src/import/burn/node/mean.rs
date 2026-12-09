use super::prelude::*;

impl NodeCodegen for onnx_ir::node::mean::MeanNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let output_arg = self.outputs.first().unwrap();
        let sum = super::sum::sum_terms(&self.inputs, output_arg, scope);
        let output = arg_to_ident(output_arg);
        let inputs_len = self.inputs.len() as u32;

        quote! {
            let #output = (#sum) / #inputs_len;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::node::mean::MeanNodeBuilder;

    #[test]
    fn test_mean() {
        let node = MeanNodeBuilder::new("mean1")
            .input_tensor("a", 2, DType::F32)
            .input_tensor("b", 2, DType::F32)
            .input_tensor("c", 2, DType::F32)
            .output_tensor("output", 2, DType::F32)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, a: Tensor<2>, b: Tensor<2>, c: Tensor<2>) -> Tensor<2> {
            let output = (a + b + c) / 3u32;
            output
        }
        ");
    }

    #[test]
    fn test_mean_two_inputs() {
        let node = MeanNodeBuilder::new("mean2")
            .input_tensor("a", 2, DType::F32)
            .input_tensor("b", 2, DType::F32)
            .output_tensor("output", 2, DType::F32)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
            let output = (a + b) / 2u32;
            output
        }
        ");
    }

    #[test]
    fn test_mean_mixed_ranks() {
        let node = MeanNodeBuilder::new("mean3")
            .input_scalar("s", DType::F32)
            .input_scalar_tensor("c", DType::F32)
            .input_tensor("a", 3, DType::F32)
            .input_tensor("b", 1, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, s: f32, c: Tensor<1>, a: Tensor<3>, b: Tensor<1>) -> Tensor<3> {
            let output = ((c).unsqueeze_dims(&[0isize, 1isize]) + a
                + (b).unsqueeze_dims(&[0isize, 1isize]) + s) / 4u32;
            output
        }
        ");
    }
}
