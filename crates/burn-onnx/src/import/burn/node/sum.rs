use super::prelude::*;

/// The `a + b + ...` expression adding every input, shared by Sum and Mean.
///
/// ONNX broadcasts the inputs against each other, but Burn's `+` only adds tensors
/// of one rank, and a tensor plus a native scalar only with the tensor on the left.
/// So each on-device input is lifted to the output rank, and native scalars ahead of
/// the first one are added to its right. `s + a` equals `a + s`, so the result is still
/// that of adding in input order, which matters for floats.
pub(crate) fn sum_terms(
    inputs: &[Argument],
    output: &Argument,
    scope: &mut ScopeAtPosition<'_>,
) -> TokenStream {
    let output_rank = output.ty.rank();
    let terms: Vec<TokenStream> = inputs
        .iter()
        .map(|arg| {
            let term = scope.arg(arg);
            if arg.ty.is_on_device() {
                broadcast_helpers::leading_broadcast(term, arg.ty.rank(), output_rank)
            } else {
                term
            }
        })
        .collect();
    let leading_scalars = inputs
        .iter()
        .position(|arg| arg.ty.is_on_device())
        .unwrap_or(0);
    match terms.split_at(leading_scalars) {
        ([], terms) => quote! { #(#terms)+* },
        ([scalar], [first, rest @ ..]) => quote! { #first + #scalar #(+ #rest)* },
        (scalars, [first, rest @ ..]) => quote! { #first + (#(#scalars)+*) #(+ #rest)* },
        (scalars, []) => quote! { #(#scalars)+* },
    }
}

impl NodeCodegen for onnx_ir::node::sum::SumNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let output_arg = self.outputs.first().unwrap();
        let sum = sum_terms(&self.inputs, output_arg, scope);
        let output = arg_to_ident(output_arg);

        quote! {
            let #output = #sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::node::sum::SumNodeBuilder;

    #[test]
    fn test_sum() {
        let node = SumNodeBuilder::new("sum1")
            .input_tensor("a", 2, DType::F32)
            .input_tensor("b", 2, DType::F32)
            .input_tensor("c", 2, DType::F32)
            .output_tensor("output", 2, DType::F32)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, a: Tensor<2>, b: Tensor<2>, c: Tensor<2>) -> Tensor<2> {
            let output = a + b + c;
            output
        }
        ");
    }

    #[test]
    fn test_sum_two_inputs() {
        let node = SumNodeBuilder::new("sum2")
            .input_tensor("a", 2, DType::F32)
            .input_tensor("b", 2, DType::F32)
            .output_tensor("output", 2, DType::F32)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
            let output = a + b;
            output
        }
        ");
    }

    #[test]
    fn test_sum_mixed_ranks() {
        let node = SumNodeBuilder::new("sum3")
            .input_scalar("s", DType::F32)
            .input_scalar_tensor("c", DType::F32)
            .input_tensor("a", 3, DType::F32)
            .input_tensor("b", 1, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, s: f32, c: Tensor<1>, a: Tensor<3>, b: Tensor<1>) -> Tensor<3> {
            let output = (c).unsqueeze_dims(&[0isize, 1isize]) + s + a
                + (b).unsqueeze_dims(&[0isize, 1isize]);
            output
        }
        ");
    }

    #[test]
    fn test_sum_keeps_input_order_around_scalars() {
        let node = SumNodeBuilder::new("sum4")
            .input_scalar("s", DType::F32)
            .input_scalar("t", DType::F32)
            .input_tensor("a", 1, DType::F32)
            .input_scalar("u", DType::F32)
            .input_tensor("b", 1, DType::F32)
            .output_tensor("output", 1, DType::F32)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, s: f32, t: f32, a: Tensor<1>, u: f32, b: Tensor<1>) -> Tensor<1> {
            let output = a + (s + t) + u + b;
            output
        }
        ");
    }
}
