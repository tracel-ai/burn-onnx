use super::prelude::*;
use crate::burn::argument_helpers::scalar_type_tokens;
use onnx_ir::ir::DType;

impl NodeCodegen for onnx_ir::relu::ReluNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let input_arg = self.inputs.first().unwrap();
        let input = scope.arg(input_arg);
        let output = arg_to_ident(self.outputs.first().unwrap());

        if let ArgType::ScalarNative(dtype) = &input_arg.ty {
            let zero = match dtype {
                DType::F16 | DType::BF16 => {
                    let ty = scalar_type_tokens(dtype);
                    quote! { #ty::ZERO }
                }
                _ if dtype.is_float() => quote! { 0.0 },
                _ => quote! { 0 },
            };
            // Not `max`, which returns zero for NaN. ONNX propagates it.
            return quote! {
                let #output = if #input < #zero { #zero } else { #input };
            };
        }

        quote! {
            let #output = burn::tensor::activation::relu(#input);
        }
    }

    // No need to register imports since we use the fully qualified path
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::relu::ReluNodeBuilder;

    #[test]
    fn test_relu_forward() {
        let node = ReluNodeBuilder::new("relu1")
            .input_tensor("input", 4, DType::F32)
            .output_tensor("output", 4, DType::F32)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
            let output = burn::tensor::activation::relu(input);
            output
        }
        ");
    }

    fn scalar_relu(dtype: DType) -> String {
        let node = ReluNodeBuilder::new("relu1")
            .input_scalar("input", dtype)
            .output_scalar("output", dtype)
            .build();
        codegen_forward_default(&node)
    }

    #[test]
    fn test_relu_native_scalar() {
        assert_snapshot!(scalar_relu(DType::F32), @r"
        pub fn forward(&self, input: f32) -> f32 {
            let output = if input < 0.0 { 0.0 } else { input };
            output
        }
        ");
        assert_snapshot!(scalar_relu(DType::F16), @r"
        pub fn forward(&self, input: half::f16) -> half::f16 {
            let output = if input < half::f16::ZERO { half::f16::ZERO } else { input };
            output
        }
        ");
        assert_snapshot!(scalar_relu(DType::I32), @r"
        pub fn forward(&self, input: i32) -> i32 {
            let output = if input < 0 { 0 } else { input };
            output
        }
        ");
    }
}
