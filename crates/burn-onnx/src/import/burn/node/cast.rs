use super::prelude::*;
use crate::burn::TensorKind;
use crate::burn::argument_helpers::cast_native_scalar;

impl NodeCodegen for onnx_ir::cast::CastNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let input_arg = self.inputs.first().unwrap();
        let output_arg = self.outputs.first().unwrap();

        match (&input_arg.ty, &output_arg.ty) {
            // -----------------------
            // Scalar -> Scalar
            // -----------------------
            (ArgType::ScalarNative(input_dtype), ArgType::ScalarNative(_output_dtype)) => {
                let input = arg_to_ident(input_arg);
                let output = arg_to_ident(output_arg);

                let value = cast_native_scalar(quote! { #input }, input_dtype, &self.config.to);
                quote! {
                    let #output = #value;
                }
            }

            // -----------------------
            // Tensor -> Tensor (also covers ScalarTensor -> ScalarTensor)
            // -----------------------
            (input_ty, output_ty) if input_ty.is_on_device() && output_ty.is_on_device() => {
                let input = scope.arg(input_arg);
                let output = arg_to_ident(output_arg);

                let input_dtype = input_ty.elem_type();
                let target_dtype = self.config.to;
                let input_kind: TensorKind = input_dtype.into();
                let target_kind: TensorKind = target_dtype.into();
                let dtype_tokens = target_dtype.to_tokens();

                if input_dtype == target_dtype {
                    // Exact same dtype: noop
                    quote! {
                        let #output = #input;
                    }
                } else if input_kind == target_kind {
                    // Same kind, different dtype (e.g. F32->F16, I64->I32): cast within kind
                    quote! {
                        let #output = #input.cast(#dtype_tokens);
                    }
                } else if target_kind == TensorKind::Bool {
                    // Cross-kind to Bool: only one bool dtype, no cast needed
                    quote! {
                        let #output = #input.bool();
                    }
                } else {
                    // Cross-kind to Int or Float: convert kind, then cast to exact dtype
                    let kind_fn = match target_kind {
                        TensorKind::Int => quote! { int() },
                        TensorKind::Float => quote! { float() },
                        TensorKind::Bool => unreachable!(),
                    };
                    quote! {
                        let #output = #input.#kind_fn.cast(#dtype_tokens);
                    }
                }
            }

            // -----------------------
            // Shape -> Shape
            // -----------------------
            (ArgType::Shape(_), ArgType::Shape(_)) => {
                let input = arg_to_ident(input_arg);
                let output = arg_to_ident(output_arg);
                // Shapes stay as [i64; N] regardless of ONNX target. No cast.
                quote! {
                    let #output = #input;
                }
            }

            // -----------------------
            // Shape -> Tensor
            // (Mostly for float/bool visualization or downstream ops.)
            // -----------------------
            (ArgType::Shape(input_rank), ArgType::Tensor(_)) => {
                let input = arg_to_ident(input_arg);
                let output = arg_to_ident(output_arg);
                let rank = *input_rank;

                match &self.config.to {
                    dtype if dtype.is_float() => {
                        let dtype_tokens = self.config.to.to_tokens();
                        // Use f64 intermediate for precision, then from_data
                        // to convert to the exact target dtype
                        quote! {
                            let #output = {
                                let shape_array = #input as [i64; #rank];
                                let float_array: [f64; #rank] = shape_array.map(|x| x as f64);
                                Tensor::<1>::from_data(
                                    TensorData::from(float_array),
                                    (self.device(), #dtype_tokens)
                                )
                            };
                        }
                    }
                    dtype if dtype.is_bool() => {
                        let dtype_tokens = self.config.to.to_tokens();
                        quote! {
                            let #output = {
                                let shape_array = #input as [i64; #rank];
                                let bool_array: [bool; #rank] = shape_array.map(|x| x != 0);
                                Tensor::<1, Bool>::from_data(
                                    TensorData::from(bool_array),
                                    (self.device(), #dtype_tokens)
                                )
                            };
                        }
                    }
                    // For all integer widths (Int32, Int64, Int8, Uint8), we keep Shape as Shape
                    // in onnx-ir and shouldn't go through Shape->Tensor here.
                    dtype if dtype.is_int() || dtype.is_uint() => {
                        panic!(
                            "Cast: Shape to Int tensor should be handled as Shape->Shape in onnx-ir"
                        )
                    }
                    _ => panic!("Unsupported DType for Cast: {:?}", self.config.to),
                }
            }

            _ => panic!(
                "Cast: unsupported type combination: input={:?}, output={:?}",
                input_arg.ty, output_arg.ty
            ),
        }
    }

    fn register_imports(&self, imports: &mut BurnImports) {
        let input_arg = self.inputs.first().unwrap();
        let output_arg = self.outputs.first().unwrap();

        // Only register imports when actually needed
        match (&input_arg.ty, &output_arg.ty) {
            // Shape -> Tensor casts need TensorData
            (ArgType::Shape(_), ArgType::Tensor(_)) => {
                imports.register("burn::tensor::TensorData");
                // Bool is only needed for Shape -> Bool tensor
                if self.config.to.is_bool() {
                    imports.register("burn::tensor::Bool");
                }
            }
            _ => {
                // Other cast types don't need these imports
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::{BoolStore, DType};
    use insta::assert_snapshot;
    use onnx_ir::cast::{CastConfig, CastNode, CastNodeBuilder};

    fn create_cast_node_tensor(name: &str, input_dtype: DType, output_dtype: DType) -> CastNode {
        let config = CastConfig::new(output_dtype);
        CastNodeBuilder::new(name)
            .input_tensor("input", 2, input_dtype)
            .output_tensor("output", 2, output_dtype)
            .config(config)
            .build()
    }

    fn create_cast_node_scalar(name: &str, input_dtype: DType, output_dtype: DType) -> CastNode {
        let config = CastConfig::new(output_dtype);
        CastNodeBuilder::new(name)
            .input_scalar("input", input_dtype)
            .output_scalar("output", output_dtype)
            .config(config)
            .build()
    }

    #[test]
    fn test_cast_int_to_float() {
        let node = create_cast_node_tensor("cast1", DType::I32, DType::F32);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<2, Int>) -> Tensor<2> {
            let output = input.float().cast(burn::tensor::DType::F32);
            output
        }
        ");
    }

    #[test]
    fn test_cast_float_to_int() {
        let node = create_cast_node_tensor("cast1", DType::F32, DType::I32);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<2>) -> Tensor<2, Int> {
            let output = input.int().cast(burn::tensor::DType::I32);
            output
        }
        ");
    }

    #[test]
    fn test_cast_float_to_bool() {
        let node = create_cast_node_tensor("cast1", DType::F32, DType::Bool(BoolStore::Native));
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<2>) -> Tensor<2, Bool> {
            let output = input.bool();
            output
        }
        ");
    }

    #[test]
    fn test_cast_noop_float32_to_float32() {
        let node = create_cast_node_tensor("cast1", DType::F32, DType::F32);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<2>) -> Tensor<2> {
            let output = input;
            output
        }
        ");
    }

    #[test]
    fn test_cast_scalar_int_to_float() {
        let node = create_cast_node_scalar("cast1", DType::I32, DType::F32);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: i32) -> f32 {
            let output = input as f32;
            output
        }
        ");
    }

    #[test]
    fn test_cast_scalar_float_to_int() {
        let node = create_cast_node_scalar("cast1", DType::F32, DType::I64);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: f32) -> i64 {
            let output = input as i64;
            output
        }
        ");
    }

    #[test]
    fn test_cast_float32_to_float16() {
        let node = create_cast_node_tensor("cast1", DType::F32, DType::F16);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<2>) -> Tensor<2> {
            let output = input.cast(burn::tensor::DType::F16);
            output
        }
        ");
    }

    #[test]
    fn test_cast_int64_to_int32() {
        let node = create_cast_node_tensor("cast1", DType::I64, DType::I32);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<2, Int>) -> Tensor<2, Int> {
            let output = input.cast(burn::tensor::DType::I32);
            output
        }
        ");
    }

    #[test]
    fn test_cast_bool_to_int64() {
        let node = create_cast_node_tensor("cast1", DType::Bool(BoolStore::Native), DType::I64);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<2, Bool>) -> Tensor<2, Int> {
            let output = input.int().cast(burn::tensor::DType::I64);
            output
        }
        ");
    }

    /// The line that converts a native scalar `input` from one dtype to another.
    fn scalar_cast(from: DType, to: DType) -> String {
        let code = codegen_forward_default(&create_cast_node_scalar("cast1", from, to));
        let line = code.lines().find(|l| l.contains("let output")).unwrap();
        line.trim().to_string()
    }

    #[test]
    fn test_cast_scalar_bool_and_half() {
        let bool_ty = DType::Bool(BoolStore::Native);
        assert_snapshot!(scalar_cast(DType::F32, bool_ty), @"let output = input != 0.0;");
        assert_snapshot!(scalar_cast(DType::I64, bool_ty), @"let output = input != 0;");
        assert_snapshot!(scalar_cast(DType::F16, bool_ty), @"let output = input != half::f16::ZERO;");
        assert_snapshot!(scalar_cast(bool_ty, DType::F32), @"let output = input as u8 as f32;");
        assert_snapshot!(scalar_cast(bool_ty, DType::I64), @"let output = input as i64;");
        assert_snapshot!(scalar_cast(bool_ty, DType::F16), @"let output = half::f16::from_f64(input as u8 as f64);");
        assert_snapshot!(scalar_cast(DType::F16, DType::F32), @"let output = input.to_f64() as f32;");
        assert_snapshot!(scalar_cast(DType::F32, DType::F16), @"let output = half::f16::from_f64(input as f64);");
        assert_snapshot!(scalar_cast(DType::F16, DType::BF16), @"let output = half::bf16::from_f64(input.to_f64());");
        assert_snapshot!(scalar_cast(DType::BF16, DType::I64), @"let output = input.to_f64() as i64;");
        assert_snapshot!(scalar_cast(DType::I32, DType::I64), @"let output = input as i64;");
    }

    #[test]
    fn test_cast_scalar_noop() {
        let node = create_cast_node_scalar("cast1", DType::F32, DType::F32);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: f32) -> f32 {
            let output = input;
            output
        }
        ");
    }
}
