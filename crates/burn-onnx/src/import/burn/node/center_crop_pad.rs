use super::prelude::*;
use onnx_ir::center_crop_pad::CenterCropPadShape;

impl NodeCodegen for onnx_ir::center_crop_pad::CenterCropPadNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let output = arg_to_ident(&self.outputs[0]);
        let rank = self.outputs[0].ty.rank();

        // onnx-ir has validated the axes against the rank.
        let axes: Vec<usize> = match &self.config.axes {
            Some(axes) => axes
                .iter()
                .map(|&a| a.rem_euclid(rank as i64) as usize)
                .collect(),
            None => (0..rank).collect(),
        };
        let num_axes = axes.len().to_tokens();
        let axes = axes.to_tokens();
        let rank = rank.to_tokens();

        // Both inputs are read in one binding, so that no temporary can shadow them.
        let input = scope.arg(&self.inputs[0]);
        let bindings = match &self.config.shape {
            CenterCropPadShape::Static(values) => {
                let values = values.to_tokens();
                quote! { let (input, target): (_, [i64; #num_axes]) = (#input, #values); }
            }
            CenterCropPadShape::Runtime(runtime_ref) => {
                let shape_arg = &self.inputs[runtime_ref.input_index];
                let shape = scope.arg(shape_arg);
                match &shape_arg.ty {
                    ArgType::Shape(_) => quote! {
                        let (input, target): (_, [i64; #num_axes]) = (#input, #shape);
                    },
                    _ => {
                        let to_vec = crate::burn::codegen::tensor_to_i64_vec(&shape);
                        quote! {
                            let (input, target) = (#input, #to_vec);
                            assert_eq!(
                                target.len(),
                                #num_axes,
                                "CenterCropPad: 'shape' must have one value per axis"
                            );
                        }
                    }
                }
            }
        };

        // Crop windows start at floor((in - out) / 2); padding puts the odd
        // element on the end side, as the spec requires.
        quote! {
            let #output = {
                #bindings
                let dims = input.dims();
                let mut ranges = dims.map(|d| 0..d);
                let mut pads = [(0usize, 0usize); #rank];
                for (&axis, &size) in #axes.iter().zip(target.iter()) {
                    let size = usize::try_from(size)
                        .expect("CenterCropPad: 'shape' values must be non-negative");
                    let dim = dims[axis];
                    if dim >= size {
                        let start = (dim - size) / 2;
                        ranges[axis] = start..start + size;
                    } else {
                        let diff = size - dim;
                        pads[axis] = (diff / 2, diff - diff / 2);
                    }
                }
                input.slice(ranges).pad(pads, burn::tensor::ops::PadMode::Constant(0.0))
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::center_crop_pad::{
        CenterCropPadConfig, CenterCropPadNodeBuilder, CenterCropPadShape,
    };
    use onnx_ir::ir::RuntimeInputRef;

    #[test]
    fn test_center_crop_pad_static_all_axes() {
        let config = CenterCropPadConfig::new(CenterCropPadShape::Static(vec![10, 7, 3]), None);
        let node = CenterCropPadNodeBuilder::new("ccp1")
            .input_tensor("input", 3, DType::F32)
            .input_tensor("shape", 1, DType::I64)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r#"
        pub fn forward(&self, input: Tensor<3>, shape: Tensor<1, Int>) -> Tensor<3> {
            let output = {
                let (input, target): (_, [i64; 3]) = (input, [10, 7, 3]);
                let dims = input.dims();
                let mut ranges = dims.map(|d| 0..d);
                let mut pads = [(0usize, 0usize); 3];
                for (&axis, &size) in [0, 1, 2].iter().zip(target.iter()) {
                    let size = usize::try_from(size)
                        .expect("CenterCropPad: 'shape' values must be non-negative");
                    let dim = dims[axis];
                    if dim >= size {
                        let start = (dim - size) / 2;
                        ranges[axis] = start..start + size;
                    } else {
                        let diff = size - dim;
                        pads[axis] = (diff / 2, diff - diff / 2);
                    }
                }
                input.slice(ranges).pad(pads, burn::tensor::ops::PadMode::Constant(0.0))
            };
            output
        }
        "#);
    }

    #[test]
    fn test_center_crop_pad_runtime_tensor_negative_axes() {
        let config = CenterCropPadConfig::new(
            CenterCropPadShape::Runtime(RuntimeInputRef::new("shape".to_string(), 1)),
            Some(vec![-3, -2]),
        );
        let node = CenterCropPadNodeBuilder::new("ccp1")
            .input_tensor("input", 3, DType::F32)
            .input_tensor("shape", 1, DType::I64)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r#"
        pub fn forward(&self, input: Tensor<3>, shape: Tensor<1, Int>) -> Tensor<3> {
            let output = {
                let (input, target) = (
                    input,
                    shape.to_data().convert::<i64>().try_into_vec::<i64>().unwrap(),
                );
                assert_eq!(
                    target.len(), 2, "CenterCropPad: 'shape' must have one value per axis"
                );
                let dims = input.dims();
                let mut ranges = dims.map(|d| 0..d);
                let mut pads = [(0usize, 0usize); 3];
                for (&axis, &size) in [0, 1].iter().zip(target.iter()) {
                    let size = usize::try_from(size)
                        .expect("CenterCropPad: 'shape' values must be non-negative");
                    let dim = dims[axis];
                    if dim >= size {
                        let start = (dim - size) / 2;
                        ranges[axis] = start..start + size;
                    } else {
                        let diff = size - dim;
                        pads[axis] = (diff / 2, diff - diff / 2);
                    }
                }
                input.slice(ranges).pad(pads, burn::tensor::ops::PadMode::Constant(0.0))
            };
            output
        }
        "#);
    }

    #[test]
    fn test_center_crop_pad_runtime_shape_int_input() {
        let config = CenterCropPadConfig::new(
            CenterCropPadShape::Runtime(RuntimeInputRef::new("shape".to_string(), 1)),
            Some(vec![1]),
        );
        let node = CenterCropPadNodeBuilder::new("ccp1")
            .input_tensor("input", 2, DType::I64)
            .input_shape("shape", 1)
            .output_tensor("output", 2, DType::I64)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r#"
        pub fn forward(&self, input: Tensor<2, Int>, shape: [i64; 1]) -> Tensor<2, Int> {
            let output = {
                let (input, target): (_, [i64; 1]) = (input, shape);
                let dims = input.dims();
                let mut ranges = dims.map(|d| 0..d);
                let mut pads = [(0usize, 0usize); 2];
                for (&axis, &size) in [1].iter().zip(target.iter()) {
                    let size = usize::try_from(size)
                        .expect("CenterCropPad: 'shape' values must be non-negative");
                    let dim = dims[axis];
                    if dim >= size {
                        let start = (dim - size) / 2;
                        ranges[axis] = start..start + size;
                    } else {
                        let diff = size - dim;
                        pads[axis] = (diff / 2, diff - diff / 2);
                    }
                }
                input.slice(ranges).pad(pads, burn::tensor::ops::PadMode::Constant(0.0))
            };
            output
        }
        "#);
    }
}
