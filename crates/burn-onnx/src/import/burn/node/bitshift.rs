use super::prelude::*;

impl NodeCodegen for onnx_ir::bitshift::BitShiftNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let lhs_arg = self.inputs.first().unwrap();
        let rhs_arg = self.inputs.get(1).unwrap();
        let output = arg_to_ident(self.outputs.first().unwrap());

        let lhs = scope.arg(lhs_arg);

        let rhs = scope.arg(rhs_arg);

        // ONNX defines a shift by a negative amount or by at least the bit width as the
        // sign fill alone: 0, or -1 for an arithmetic right shift of a negative value.
        // Shift backends mask or wrap such amounts, so they are handled explicitly.
        let dtype = lhs_arg.ty.elem_type();
        let signed = dtype.is_int();
        let bits = proc_macro2::Literal::usize_unsuffixed(dtype.size() * 8);
        let max_shift = proc_macro2::Literal::usize_unsuffixed(dtype.size() * 8 - 1);
        let right = self.config.direction == onnx_ir::bitshift::Direction::Right;

        let (shift_tensor, shift_scalar, checked_shift) = if right {
            (
                quote! { bitwise_right_shift },
                quote! { bitwise_right_shift_scalar },
                quote! { checked_shr },
            )
        } else {
            (
                quote! { bitwise_left_shift },
                quote! { bitwise_left_shift_scalar },
                quote! { checked_shl },
            )
        };

        let operation = match (&lhs_arg.ty, &rhs_arg.ty) {
            (ArgType::ScalarNative(_), ArgType::ScalarNative(_)) => {
                let fill = if right && signed {
                    quote! { if #lhs < 0 { -1 } else { 0 } }
                } else {
                    quote! { 0 }
                };
                let amount = if !signed && dtype.size() <= 4 {
                    quote! { u32::from(#rhs) }
                } else {
                    quote! { u32::try_from(#rhs).unwrap_or(u32::MAX) }
                };
                quote! {
                    #lhs.#checked_shift(#amount).unwrap_or(#fill)
                }
            }
            (lhs_ty, ArgType::ScalarNative(_)) if lhs_ty.is_on_device() => {
                let out_of_range = if signed {
                    quote! { !(0..#bits).contains(&#rhs) }
                } else {
                    quote! { #rhs >= #bits }
                };
                if right && signed {
                    // Shifting by bits - 1 leaves only the sign fill.
                    quote! {
                        #lhs.#shift_scalar(if #out_of_range { #max_shift } else { #rhs })
                    }
                } else {
                    quote! {
                        if #out_of_range { #lhs.zeros_like() } else { #lhs.#shift_scalar(#rhs) }
                    }
                }
            }
            (lhs_ty, rhs_ty) if rhs_ty.is_on_device() => {
                let input = if lhs_ty.is_on_device() {
                    quote! { value }
                } else {
                    quote! { shift.clone().full_like(value) }
                };
                // One tuple reads both operands in `scope.arg` order (so `x << x` clones
                // before it moves) and before a temporary can shadow either of them.
                let operands = quote! { let (value, shift) = (#lhs, #rhs); };
                let out_of_range = if signed {
                    quote! {
                        shift.clone().lower_elem(0).bool_or(shift.clone().greater_equal_elem(#bits))
                    }
                } else {
                    quote! { shift.clone().greater_equal_elem(#bits) }
                };
                if right && signed {
                    // Shifting by bits - 1 leaves only the sign fill.
                    quote! {
                        {
                            #operands
                            let out_of_range = #out_of_range;
                            #input.#shift_tensor(shift.mask_fill(out_of_range, #max_shift))
                        }
                    }
                } else {
                    quote! {
                        {
                            #operands
                            let out_of_range = #out_of_range;
                            #input
                                .#shift_tensor(shift.mask_fill(out_of_range.clone(), 0))
                                .mask_fill(out_of_range, 0)
                        }
                    }
                }
            }
            _ => panic!("BitShift only supports tensor and scalar inputs"),
        };

        quote! {
            let #output = #operation;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::bitshift::{BitShiftConfig, BitShiftNodeBuilder, Direction};

    #[test]
    fn test_bitshift_left_tensor() {
        let config = BitShiftConfig::new(Direction::Left);
        let node = BitShiftNodeBuilder::new("bitshift1")
            .input_tensor("lhs", 2, DType::I32)
            .input_tensor("rhs", 2, DType::I32)
            .output_tensor("output", 2, DType::I32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: Tensor<2, Int>, rhs: Tensor<2, Int>) -> Tensor<2, Int> {
            let output = {
                let (value, shift) = (lhs, rhs);
                let out_of_range = shift
                    .clone()
                    .lower_elem(0)
                    .bool_or(shift.clone().greater_equal_elem(32));
                value
                    .bitwise_left_shift(shift.mask_fill(out_of_range.clone(), 0))
                    .mask_fill(out_of_range, 0)
            };
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_right_tensor() {
        let config = BitShiftConfig::new(Direction::Right);
        let node = BitShiftNodeBuilder::new("bitshift2")
            .input_tensor("lhs", 2, DType::I32)
            .input_tensor("rhs", 2, DType::I32)
            .output_tensor("output", 2, DType::I32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: Tensor<2, Int>, rhs: Tensor<2, Int>) -> Tensor<2, Int> {
            let output = {
                let (value, shift) = (lhs, rhs);
                let out_of_range = shift
                    .clone()
                    .lower_elem(0)
                    .bool_or(shift.clone().greater_equal_elem(32));
                value.bitwise_right_shift(shift.mask_fill(out_of_range, 31))
            };
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_left_scalar() {
        let config = BitShiftConfig::new(Direction::Left);
        let node = BitShiftNodeBuilder::new("bitshift3")
            .input_tensor("lhs", 2, DType::I32)
            .input_scalar("rhs", DType::I32)
            .output_tensor("output", 2, DType::I32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: Tensor<2, Int>, rhs: i32) -> Tensor<2, Int> {
            let output = if !(0..32).contains(&rhs) {
                lhs.zeros_like()
            } else {
                lhs.bitwise_left_shift_scalar(rhs)
            };
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_right_scalar() {
        let config = BitShiftConfig::new(Direction::Right);
        let node = BitShiftNodeBuilder::new("bitshift4")
            .input_tensor("lhs", 2, DType::I32)
            .input_scalar("rhs", DType::I32)
            .output_tensor("output", 2, DType::I32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: Tensor<2, Int>, rhs: i32) -> Tensor<2, Int> {
            let output = lhs
                .bitwise_right_shift_scalar(if !(0..32).contains(&rhs) { 31 } else { rhs });
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_left_scalar_tensor() {
        let config = BitShiftConfig::new(Direction::Left);
        let node = BitShiftNodeBuilder::new("bitshift5")
            .input_scalar("lhs", DType::I32)
            .input_tensor("rhs", 2, DType::I32)
            .output_tensor("output", 2, DType::I32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: i32, rhs: Tensor<2, Int>) -> Tensor<2, Int> {
            let output = {
                let (value, shift) = (lhs, rhs);
                let out_of_range = shift
                    .clone()
                    .lower_elem(0)
                    .bool_or(shift.clone().greater_equal_elem(32));
                shift
                    .clone()
                    .full_like(value)
                    .bitwise_left_shift(shift.mask_fill(out_of_range.clone(), 0))
                    .mask_fill(out_of_range, 0)
            };
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_right_scalar_tensor() {
        let config = BitShiftConfig::new(Direction::Right);
        let node = BitShiftNodeBuilder::new("bitshift6")
            .input_scalar("lhs", DType::I32)
            .input_tensor("rhs", 2, DType::I32)
            .output_tensor("output", 2, DType::I32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: i32, rhs: Tensor<2, Int>) -> Tensor<2, Int> {
            let output = {
                let (value, shift) = (lhs, rhs);
                let out_of_range = shift
                    .clone()
                    .lower_elem(0)
                    .bool_or(shift.clone().greater_equal_elem(32));
                shift
                    .clone()
                    .full_like(value)
                    .bitwise_right_shift(shift.mask_fill(out_of_range, 31))
            };
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_left_scalar_scalar() {
        let config = BitShiftConfig::new(Direction::Left);
        let node = BitShiftNodeBuilder::new("bitshift7")
            .input_scalar("lhs", DType::I32)
            .input_scalar("rhs", DType::I32)
            .output_scalar("output", DType::I32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: i32, rhs: i32) -> i32 {
            let output = lhs.checked_shl(u32::try_from(rhs).unwrap_or(u32::MAX)).unwrap_or(0);
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_right_scalar_scalar() {
        let config = BitShiftConfig::new(Direction::Right);
        let node = BitShiftNodeBuilder::new("bitshift8")
            .input_scalar("lhs", DType::I32)
            .input_scalar("rhs", DType::I32)
            .output_scalar("output", DType::I32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: i32, rhs: i32) -> i32 {
            let output = lhs
                .checked_shr(u32::try_from(rhs).unwrap_or(u32::MAX))
                .unwrap_or(if lhs < 0 { -1 } else { 0 });
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_right_tensor_unsigned() {
        let config = BitShiftConfig::new(Direction::Right);
        let node = BitShiftNodeBuilder::new("bitshift9")
            .input_tensor("lhs", 1, DType::U8)
            .input_tensor("rhs", 1, DType::U8)
            .output_tensor("output", 1, DType::U8)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: Tensor<1, Int>, rhs: Tensor<1, Int>) -> Tensor<1, Int> {
            let output = {
                let (value, shift) = (lhs, rhs);
                let out_of_range = shift.clone().greater_equal_elem(8);
                value
                    .bitwise_right_shift(shift.mask_fill(out_of_range.clone(), 0))
                    .mask_fill(out_of_range, 0)
            };
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_operands_named_like_temporaries() {
        let config = BitShiftConfig::new(Direction::Right);
        let node = BitShiftNodeBuilder::new("bitshift12")
            .input_tensor("shift", 1, DType::U8)
            .input_tensor("value", 1, DType::U8)
            .output_tensor("output", 1, DType::U8)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, shift: Tensor<1, Int>, value: Tensor<1, Int>) -> Tensor<1, Int> {
            let output = {
                let (value, shift) = (shift, value);
                let out_of_range = shift.clone().greater_equal_elem(8);
                value
                    .bitwise_right_shift(shift.mask_fill(out_of_range.clone(), 0))
                    .mask_fill(out_of_range, 0)
            };
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_right_scalar_unsigned() {
        let config = BitShiftConfig::new(Direction::Right);
        let node = BitShiftNodeBuilder::new("bitshift10")
            .input_tensor("lhs", 1, DType::U64)
            .input_scalar("rhs", DType::U64)
            .output_tensor("output", 1, DType::U64)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: Tensor<1, Int>, rhs: u64) -> Tensor<1, Int> {
            let output = if rhs >= 64 {
                lhs.zeros_like()
            } else {
                lhs.bitwise_right_shift_scalar(rhs)
            };
            output
        }
        ");
    }

    #[test]
    fn test_bitshift_right_scalar_scalar_unsigned() {
        let config = BitShiftConfig::new(Direction::Right);
        let node = BitShiftNodeBuilder::new("bitshift11")
            .input_scalar("lhs", DType::U16)
            .input_scalar("rhs", DType::U16)
            .output_scalar("output", DType::U16)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, lhs: u16, rhs: u16) -> u16 {
            let output = lhs.checked_shr(u32::from(rhs)).unwrap_or(0);
            output
        }
        ");
    }
}
