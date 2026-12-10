use super::prelude::*;
use onnx_ir::node::dft::{DftAxis, DftConfig};

impl NodeCodegen for onnx_ir::node::dft::DftNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        let input_arg = self.inputs.first().unwrap();
        let output_arg = self.outputs.first().unwrap();

        let input_tensor = match &input_arg.ty {
            ArgType::Tensor(t) => t,
            other => unreachable!("DFT input type validated in onnx-ir, got {other:?}"),
        };

        let input_rank = input_tensor.rank;
        let config = &self.config;

        let input = scope.arg(input_arg);
        // Capture the graph input before binding any temporary named axis.
        let (axis_prep, axis, input) = match &config.axis {
            DftAxis::Static(axis) => (quote! {}, quote! { #axis }, input),
            DftAxis::Runtime(r) => {
                let axis_arg = &self.inputs[r.input_index];
                let value = scalar_as_i64(axis_arg, scope.arg(axis_arg));
                let rank = input_rank as i64;
                let prep = quote! {
                    let (input, axis) = (#input, {
                        let axis = #value;
                        (if axis < 0 { axis + #rank } else { axis }) as usize
                    });
                };
                (prep, quote! { axis }, quote! { input })
            }
        };

        let output = arg_to_ident(output_arg);

        // With onesided, onnx-ir only lets a real forward or a complex inverse transform through.
        let body = if config.inverse || !config.is_real_input {
            forward_cfft(config, input, &axis, input_rank)
        } else if config.onesided {
            forward_rfft(config, input, &axis, input_rank)
        } else {
            forward_rfft_full(config, input, &axis, input_rank)
        };

        quote! {
            let #output = {
                #axis_prep
                #body
            };
        }
    }

    fn register_imports(&self, imports: &mut BurnImports) {
        // The cfft path spells its call out in full.
        if !self.config.inverse && self.config.is_real_input {
            imports.register("burn::tensor::signal::rfft");
        }
    }
}

/// Forward real DFT with onesided output via rfft
///
/// ONNX: [..., N, 1] -> [..., N/2+1, 2]
fn forward_rfft(
    config: &DftConfig,
    input: TokenStream,
    axis: &TokenStream,
    input_rank: usize,
) -> TokenStream {
    // After squeezing trailing [1] dim: signal has rank = input_rank - 1
    let signal_rank = input_rank - 1;
    let out_rank = input_rank; // output [..., K, 2] same rank as input [..., N, 1]
    // squeeze_dims takes &[isize]
    let squeeze_dim = signal_rank as isize;

    let n = dft_length_tokens(config);

    quote! {
        let signal = #input.squeeze_dims::<#signal_rank>(&[#squeeze_dim]);
        let (re, im) = rfft(signal, #axis, #n);
        // Stack re and im along new last dim: [.., K] + [.., K] -> [.., K, 2]
        Tensor::<#signal_rank>::stack::<#out_rank>(
            [re, im].to_vec(),
            #signal_rank,
        )
    }
}

/// Forward real DFT with full (non-onesided) output
///
/// ONNX: [..., N, 1] -> [..., N, 2]
///
/// Computes rfft (onesided), then reconstructs the full spectrum
/// using conjugate symmetry: X[N-k] = conj(X[k])
fn forward_rfft_full(
    config: &DftConfig,
    input: TokenStream,
    axis: &TokenStream,
    input_rank: usize,
) -> TokenStream {
    let signal_rank = input_rank - 1;
    let out_rank = input_rank;
    let squeeze_dim = signal_rank as isize;

    // flip() takes &[isize]
    let flip_axis = match &config.axis {
        DftAxis::Static(axis) => {
            let axis = *axis as isize;
            quote! { #axis }
        }
        DftAxis::Runtime(_) => quote! { #axis as isize },
    };

    let dft_length = dft_length_tokens(config);
    let n = match config.dft_length {
        Some(dft_length) => quote! { #dft_length },
        None => quote! { signal.dims()[#axis] },
    };

    quote! {
        let signal = #input.squeeze_dims::<#signal_rank>(&[#squeeze_dim]);
        let n = #n;
        let (re_half, im_half) = rfft(signal, #axis, #dft_length);
        let half_len = re_half.dims()[#axis];
        let mirror_len = n - half_len;

        if mirror_len == 0 {
            // Degenerate case (n <= 1): no mirrored bins to reconstruct
            Tensor::<#signal_rank>::stack::<#out_rank>(
                [re_half, im_half].to_vec(),
                #signal_rank,
            )
        } else {
            // Mirror conjugate symmetry: X[N-k] = conj(X[k])
            let mirror_re = re_half
                .clone()
                .narrow(#axis, 1, mirror_len)
                .flip([#flip_axis]);
            let mirror_im = im_half
                .clone()
                .narrow(#axis, 1, mirror_len)
                .flip([#flip_axis])
                .neg();

            let re_full = Tensor::<#signal_rank>::cat(
                [re_half, mirror_re].to_vec(), #axis,
            );
            let im_full = Tensor::<#signal_rank>::cat(
                [im_half, mirror_im].to_vec(), #axis,
            );

            Tensor::<#signal_rank>::stack::<#out_rank>(
                [re_full, im_full].to_vec(),
                #signal_rank,
            )
        }
    }
}

/// Complex or inverse DFT via cfft / ifft / irfft, which take the real and imaginary
/// parts separately.
///
/// ONNX: [..., N, 1] (real) or [..., N, 2] (complex) -> [..., N, 2]
/// Onesided inverse: [..., K, 2] -> [..., N, 1]
fn forward_cfft(
    config: &DftConfig,
    input: TokenStream,
    axis: &TokenStream,
    input_rank: usize,
) -> TokenStream {
    let signal_rank = input_rank - 1;
    let out_rank = input_rank;
    let last = signal_rank as isize;
    let n = dft_length_tokens(config);

    let split = if config.is_real_input {
        quote! {
            let re = #input.squeeze_dims::<#signal_rank>(&[#last]);
            let im = re.zeros_like();
        }
    } else {
        quote! {
            let (re, im) = (
                #input.clone().narrow(#signal_rank, 0, 1).squeeze_dims::<#signal_rank>(&[#last]),
                #input.narrow(#signal_rank, 1, 1).squeeze_dims::<#signal_rank>(&[#last]),
            );
        }
    };

    if config.inverse && config.onesided {
        return quote! {
            #split
            burn::tensor::signal::irfft(re, im, #axis, #n).unsqueeze_dim::<#out_rank>(#signal_rank)
        };
    }

    let transform = if config.inverse {
        quote! {
            let (re, im) = burn::tensor::signal::ifft(re, im, #axis, #n);
        }
    } else {
        quote! {
            let (re, im) = burn::tensor::signal::cfft(re, im, #axis, #n);
        }
    };

    quote! {
        #split
        #transform
        Tensor::<#signal_rank>::stack::<#out_rank>([re, im].to_vec(), #signal_rank)
    }
}

/// The `n` argument of rfft/cfft/ifft/irfft, which zero-pads or truncates the signal to
/// `dft_length`.
fn dft_length_tokens(config: &DftConfig) -> TokenStream {
    match config.dft_length {
        Some(dft_length) => quote! { Some(#dft_length) },
        None => quote! { None },
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use burn::tensor::DType;
    use insta::assert_snapshot;
    use onnx_ir::ir::RuntimeInputRef;
    use onnx_ir::node::dft::{DftAxis, DftConfig, DftNodeBuilder};

    #[test]
    fn test_dft_forward_onesided_real() {
        let config = DftConfig {
            inverse: false,
            onesided: true,
            axis: DftAxis::Static(1),
            dft_length: None,
            is_real_input: true,
        };
        let node = DftNodeBuilder::new("dft1")
            .input_tensor("input", 3, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
            let output = {
                let signal = input.squeeze_dims::<2usize>(&[2isize]);
                let (re, im) = rfft(signal, 1usize, None);
                Tensor::<2usize>::stack::<3usize>([re, im].to_vec(), 2usize)
            };
            output
        }
        ");
    }

    #[test]
    fn test_dft_forward_full_real() {
        let config = DftConfig {
            inverse: false,
            onesided: false,
            axis: DftAxis::Static(1),
            dft_length: None,
            is_real_input: true,
        };
        let node = DftNodeBuilder::new("dft1")
            .input_tensor("input", 3, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
            let output = {
                let signal = input.squeeze_dims::<2usize>(&[2isize]);
                let n = signal.dims()[1usize];
                let (re_half, im_half) = rfft(signal, 1usize, None);
                let half_len = re_half.dims()[1usize];
                let mirror_len = n - half_len;
                if mirror_len == 0 {
                    Tensor::<2usize>::stack::<3usize>([re_half, im_half].to_vec(), 2usize)
                } else {
                    let mirror_re = re_half.clone().narrow(1usize, 1, mirror_len).flip([1isize]);
                    let mirror_im = im_half
                        .clone()
                        .narrow(1usize, 1, mirror_len)
                        .flip([1isize])
                        .neg();
                    let re_full = Tensor::<2usize>::cat([re_half, mirror_re].to_vec(), 1usize);
                    let im_full = Tensor::<2usize>::cat([im_half, mirror_im].to_vec(), 1usize);
                    Tensor::<2usize>::stack::<3usize>([re_full, im_full].to_vec(), 2usize)
                }
            };
            output
        }
        ");
    }

    #[test]
    fn test_dft_forward_onesided_with_dft_length() {
        let config = DftConfig {
            inverse: false,
            onesided: true,
            axis: DftAxis::Static(1),
            dft_length: Some(32),
            is_real_input: true,
        };
        let node = DftNodeBuilder::new("dft1")
            .input_tensor("input", 3, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
            let output = {
                let signal = input.squeeze_dims::<2usize>(&[2isize]);
                let (re, im) = rfft(signal, 1usize, Some(32usize));
                Tensor::<2usize>::stack::<3usize>([re, im].to_vec(), 2usize)
            };
            output
        }
        ");
    }

    fn complex_node(inverse: bool) -> onnx_ir::node::dft::DftNode {
        let config = DftConfig {
            inverse,
            onesided: false,
            axis: DftAxis::Static(1),
            dft_length: None,
            is_real_input: false,
        };
        DftNodeBuilder::new("dft1")
            .input_tensor("input", 3, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build()
    }

    #[test]
    fn test_dft_forward_complex() {
        let code = codegen_forward_default(&complex_node(false));
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
            let output = {
                let (re, im) = (
                    input.clone().narrow(2usize, 0, 1).squeeze_dims::<2usize>(&[2isize]),
                    input.narrow(2usize, 1, 1).squeeze_dims::<2usize>(&[2isize]),
                );
                let (re, im) = burn::tensor::signal::cfft(re, im, 1usize, None);
                Tensor::<2usize>::stack::<3usize>([re, im].to_vec(), 2usize)
            };
            output
        }
        ");
    }

    #[test]
    fn test_dft_inverse_complex() {
        let code = codegen_forward_default(&complex_node(true));
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
            let output = {
                let (re, im) = (
                    input.clone().narrow(2usize, 0, 1).squeeze_dims::<2usize>(&[2isize]),
                    input.narrow(2usize, 1, 1).squeeze_dims::<2usize>(&[2isize]),
                );
                let (re, im) = burn::tensor::signal::ifft(re, im, 1usize, None);
                Tensor::<2usize>::stack::<3usize>([re, im].to_vec(), 2usize)
            };
            output
        }
        ");
    }

    #[test]
    fn test_dft_inverse_real_with_dft_length() {
        let config = DftConfig {
            inverse: true,
            onesided: false,
            axis: DftAxis::Static(1),
            dft_length: Some(16),
            is_real_input: true,
        };
        let node = DftNodeBuilder::new("dft1")
            .input_tensor("input", 3, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
            let output = {
                let re = input.squeeze_dims::<2usize>(&[2isize]);
                let im = re.zeros_like();
                let (re, im) = burn::tensor::signal::ifft(re, im, 1usize, Some(16usize));
                Tensor::<2usize>::stack::<3usize>([re, im].to_vec(), 2usize)
            };
            output
        }
        ");
    }

    #[test]
    fn test_dft_irfft_with_dft_length() {
        let config = DftConfig {
            inverse: true,
            onesided: true,
            axis: DftAxis::Static(1),
            dft_length: Some(9),
            is_real_input: false,
        };
        let node = DftNodeBuilder::new("dft1")
            .input_tensor("input", 3, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
            let output = {
                let (re, im) = (
                    input.clone().narrow(2usize, 0, 1).squeeze_dims::<2usize>(&[2isize]),
                    input.narrow(2usize, 1, 1).squeeze_dims::<2usize>(&[2isize]),
                );
                burn::tensor::signal::irfft(re, im, 1usize, Some(9usize))
                    .unsqueeze_dim::<3usize>(2usize)
            };
            output
        }
        ");
    }

    fn runtime_axis_node(
        onesided: bool,
        inverse: bool,
        is_real_input: bool,
        axis_ty: DType,
        scalar_tensor: bool,
    ) -> onnx_ir::node::dft::DftNode {
        let config = DftConfig {
            inverse,
            onesided,
            axis: DftAxis::Runtime(RuntimeInputRef::new("axis".to_string(), 1)),
            dft_length: None,
            is_real_input,
        };
        let builder = DftNodeBuilder::new("dft1").input_tensor("input", 4, DType::F32);
        let builder = if scalar_tensor {
            builder.input_scalar_tensor("axis", axis_ty)
        } else {
            builder.input_scalar("axis", axis_ty)
        };
        builder
            .output_tensor("output", 4, DType::F32)
            .config(config)
            .build()
    }

    #[test]
    fn test_dft_runtime_axis_onesided_real() {
        let node = runtime_axis_node(true, false, true, DType::I64, false);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>, axis: i64) -> Tensor<4> {
            let output = {
                let (input, axis) = (
                    input,
                    {
                        let axis = axis;
                        (if axis < 0 { axis + 4i64 } else { axis }) as usize
                    },
                );
                let signal = input.squeeze_dims::<3usize>(&[3isize]);
                let (re, im) = rfft(signal, axis, None);
                Tensor::<3usize>::stack::<4usize>([re, im].to_vec(), 3usize)
            };
            output
        }
        ");
    }

    #[test]
    fn test_dft_runtime_axis_full_real() {
        let node = runtime_axis_node(false, false, true, DType::I32, false);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>, axis: i32) -> Tensor<4> {
            let output = {
                let (input, axis) = (
                    input,
                    {
                        let axis = axis as i64;
                        (if axis < 0 { axis + 4i64 } else { axis }) as usize
                    },
                );
                let signal = input.squeeze_dims::<3usize>(&[3isize]);
                let n = signal.dims()[axis];
                let (re_half, im_half) = rfft(signal, axis, None);
                let half_len = re_half.dims()[axis];
                let mirror_len = n - half_len;
                if mirror_len == 0 {
                    Tensor::<3usize>::stack::<4usize>([re_half, im_half].to_vec(), 3usize)
                } else {
                    let mirror_re = re_half
                        .clone()
                        .narrow(axis, 1, mirror_len)
                        .flip([axis as isize]);
                    let mirror_im = im_half
                        .clone()
                        .narrow(axis, 1, mirror_len)
                        .flip([axis as isize])
                        .neg();
                    let re_full = Tensor::<3usize>::cat([re_half, mirror_re].to_vec(), axis);
                    let im_full = Tensor::<3usize>::cat([im_half, mirror_im].to_vec(), axis);
                    Tensor::<3usize>::stack::<4usize>([re_full, im_full].to_vec(), 3usize)
                }
            };
            output
        }
        ");
    }

    #[test]
    fn test_dft_runtime_axis_irfft() {
        let node = runtime_axis_node(true, true, false, DType::I64, false);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>, axis: i64) -> Tensor<4> {
            let output = {
                let (input, axis) = (
                    input,
                    {
                        let axis = axis;
                        (if axis < 0 { axis + 4i64 } else { axis }) as usize
                    },
                );
                let (re, im) = (
                    input.clone().narrow(3usize, 0, 1).squeeze_dims::<3usize>(&[3isize]),
                    input.narrow(3usize, 1, 1).squeeze_dims::<3usize>(&[3isize]),
                );
                burn::tensor::signal::irfft(re, im, axis, None).unsqueeze_dim::<4usize>(3usize)
            };
            output
        }
        ");
    }

    #[test]
    fn test_dft_runtime_axis_inverse_complex_scalar_tensor() {
        let node = runtime_axis_node(false, true, false, DType::I64, true);
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>, axis: Tensor<1, Int>) -> Tensor<4> {
            let output = {
                let (input, axis) = (
                    input,
                    {
                        let axis = (axis).into_scalar::<i64>();
                        (if axis < 0 { axis + 4i64 } else { axis }) as usize
                    },
                );
                let (re, im) = (
                    input.clone().narrow(3usize, 0, 1).squeeze_dims::<3usize>(&[3isize]),
                    input.narrow(3usize, 1, 1).squeeze_dims::<3usize>(&[3isize]),
                );
                let (re, im) = burn::tensor::signal::ifft(re, im, axis, None);
                Tensor::<3usize>::stack::<4usize>([re, im].to_vec(), 3usize)
            };
            output
        }
        ");
    }
}
