use super::prelude::*;

impl NodeCodegen for onnx_ir::node::min::MinNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let output = arg_to_ident(self.outputs.first().unwrap());
        let (lhs_arg, rhs_arg) = match self.inputs.as_slice() {
            [input] => {
                let input = scope.arg(input);
                return quote! { let #output = #input; };
            }
            [lhs, rhs] => (lhs, rhs),
            inputs => {
                let node = format!("Min node '{}'", self.name);
                let function =
                    broadcast_helpers::fold_on_device(inputs, scope, quote! { min_pair }, &node);
                return quote! { let #output = #function; };
            }
        };

        let lhs = scope.arg(lhs_arg);
        let rhs = scope.arg(rhs_arg);

        let function = match (&lhs_arg.ty, &rhs_arg.ty) {
            (lhs_ty, rhs_ty) if lhs_ty.is_on_device() && rhs_ty.is_on_device() => {
                let lhs_rank = lhs_ty.rank();
                let rhs_rank = rhs_ty.rank();
                let lhs_bc =
                    broadcast_helpers::leading_broadcast(quote! { #lhs }, lhs_rank, rhs_rank);
                let rhs_bc =
                    broadcast_helpers::leading_broadcast(quote! { #rhs }, rhs_rank, lhs_rank);
                quote! { #lhs_bc.min_pair(#rhs_bc) }
            }
            _ => panic!("min: unsupported input types"),
        };

        quote! {
            let #output = #function;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::node::min::{MinNode, MinNodeBuilder};

    fn create_min_node(name: &str, lhs_rank: usize, rhs_rank: usize) -> MinNode {
        MinNodeBuilder::new(name)
            .input_tensor("a", lhs_rank, DType::F32)
            .input_tensor("b", rhs_rank, DType::F32)
            .output_tensor("output", lhs_rank.max(rhs_rank), DType::F32)
            .build()
    }

    #[test]
    fn test_min() {
        let node = create_min_node("min1", 2, 2);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
            let output = a.min_pair(b);
            output
        }
        ");
    }

    #[test]
    fn test_min_broadcast_lhs_larger() {
        let node = create_min_node("min1", 3, 2);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, a: Tensor<3>, b: Tensor<2>) -> Tensor<3> {
            let output = a.min_pair((b).unsqueeze_dims(&[0isize]));
            output
        }
        ");
    }

    #[test]
    fn test_min_broadcast_rhs_larger() {
        let node = create_min_node("min1", 2, 3);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, a: Tensor<2>, b: Tensor<3>) -> Tensor<3> {
            let output = (a).unsqueeze_dims(&[0isize]).min_pair(b);
            output
        }
        ");
    }

    #[test]
    fn test_single_input() {
        let node = MinNodeBuilder::new("min1")
            .input_tensor("a", 2, DType::F32)
            .output_tensor("output", 2, DType::F32)
            .build();
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, a: Tensor<2>) -> Tensor<2> {
            let output = a;
            output
        }
        ");
    }

    #[test]
    fn test_three_inputs_broadcast() {
        let node = MinNodeBuilder::new("min1")
            .input_tensor("a", 1, DType::F32)
            .input_tensor("b", 3, DType::F32)
            .input_tensor("c", 2, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .build();
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, a: Tensor<1>, b: Tensor<3>, c: Tensor<2>) -> Tensor<3> {
            let output = (a)
                .unsqueeze_dims(&[0isize, 1isize])
                .min_pair(b)
                .min_pair((c).unsqueeze_dims(&[0isize]));
            output
        }
        ");
    }

    #[test]
    fn test_three_inputs_host_operand_emits_compile_error() {
        let node = MinNodeBuilder::new("min1")
            .input_tensor("a", 1, DType::I64)
            .input_scalar("b", DType::I64)
            .input_tensor("c", 1, DType::I64)
            .output_tensor("output", 1, DType::I64)
            .build();
        assert_snapshot!(codegen_forward_default(&node), @r#"
        pub fn forward(&self, a: Tensor<1, Int>, b: i64, c: Tensor<1, Int>) -> Tensor<1, Int> {
            let output = {
                compile_error!(
                    "Min node 'min1': only tensor inputs are supported with 3 inputs, got ScalarNative(I64) for 'b'"
                );
                unreachable!()
            };
            output
        }
        "#);
    }
}
