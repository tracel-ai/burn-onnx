use super::prelude::*;

impl NodeCodegen for onnx_ir::reverse_sequence::ReverseSequenceNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let input = scope.arg(&self.inputs[0]);
        let sequence_lens = scope.arg(&self.inputs[1]);
        let output = arg_to_ident(&self.outputs[0]);
        let rank = self.inputs[0].ty.rank();

        // onnx-ir guarantees {batch_axis, time_axis} == {0, 1}, so the index
        // grid is built over the first two dims and broadcast over the rest.
        let time_axis = self.config.time_axis.to_tokens();
        let (steps_shape, lens_shape) = if self.config.time_axis == 0 {
            (quote! { [-1, 1] }, quote! { [1, -1] })
        } else {
            (quote! { [1, -1] }, quote! { [-1, 1] })
        };
        // Broadcast the 2D index grid over any trailing dims.
        let broadcast = if rank > 2 {
            let trailing_ones = (2..rank).map(|_| quote! { 1 });
            quote! { .reshape([dims[0], dims[1] #(, #trailing_ones)*]).expand(dims) }
        } else {
            quote! {}
        };

        // Both inputs are read first, so that no temporary can shadow them.
        // Index t along the time axis reads `len - 1 - t` when t < len and t otherwise.
        quote! {
            let #output = {
                let (input, lens) = (#input, #sequence_lens);
                let dims = input.dims();
                let device = input.device();
                let grid = [dims[0], dims[1]];
                let steps = Tensor::<1, Int>::arange(
                    0..dims[#time_axis] as i64,
                    (&device, burn::tensor::DType::I64),
                )
                .reshape(#steps_shape)
                .expand(grid);
                let lens = lens
                    .cast(burn::tensor::DType::I64)
                    .reshape(#lens_shape)
                    .expand(grid);
                let reversed = lens.clone().sub(steps.clone()).sub_scalar(1);
                let indices = steps
                    .clone()
                    .mask_where(steps.lower(lens), reversed)
                    #broadcast;
                input.gather(#time_axis, indices)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::reverse_sequence::{ReverseSequenceConfig, ReverseSequenceNodeBuilder};

    fn node(rank: usize, batch_axis: i64, time_axis: i64) -> String {
        let node = ReverseSequenceNodeBuilder::new("rs1")
            .input_tensor("input", rank, DType::F32)
            .input_tensor("sequence_lens", 1, DType::I64)
            .output_tensor("output", rank, DType::F32)
            .config(ReverseSequenceConfig::new(batch_axis, time_axis))
            .build();
        codegen_forward_default(&node)
    }

    #[test]
    fn test_reverse_sequence_time_major() {
        assert_snapshot!(node(2, 1, 0), @r"
        pub fn forward(&self, input: Tensor<2>, sequence_lens: Tensor<1, Int>) -> Tensor<2> {
            let output = {
                let (input, lens) = (input, sequence_lens);
                let dims = input.dims();
                let device = input.device();
                let grid = [dims[0], dims[1]];
                let steps = Tensor::<
                    1,
                    Int,
                >::arange(0..dims[0] as i64, (&device, burn::tensor::DType::I64))
                    .reshape([-1, 1])
                    .expand(grid);
                let lens = lens.cast(burn::tensor::DType::I64).reshape([1, -1]).expand(grid);
                let reversed = lens.clone().sub(steps.clone()).sub_scalar(1);
                let indices = steps.clone().mask_where(steps.lower(lens), reversed);
                input.gather(0, indices)
            };
            output
        }
        ");
    }

    #[test]
    fn test_reverse_sequence_batch_major_rank3() {
        assert_snapshot!(node(3, 0, 1), @r"
        pub fn forward(&self, input: Tensor<3>, sequence_lens: Tensor<1, Int>) -> Tensor<3> {
            let output = {
                let (input, lens) = (input, sequence_lens);
                let dims = input.dims();
                let device = input.device();
                let grid = [dims[0], dims[1]];
                let steps = Tensor::<
                    1,
                    Int,
                >::arange(0..dims[1] as i64, (&device, burn::tensor::DType::I64))
                    .reshape([1, -1])
                    .expand(grid);
                let lens = lens.cast(burn::tensor::DType::I64).reshape([-1, 1]).expand(grid);
                let reversed = lens.clone().sub(steps.clone()).sub_scalar(1);
                let indices = steps
                    .clone()
                    .mask_where(steps.lower(lens), reversed)
                    .reshape([dims[0], dims[1], 1])
                    .expand(dims);
                input.gather(1, indices)
            };
            output
        }
        ");
    }
}
