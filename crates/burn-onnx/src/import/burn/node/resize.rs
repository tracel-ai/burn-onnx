use super::prelude::*;

impl NodeCodegen for onnx_ir::node::resize::ResizeNode {
    fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    fn field(&self) -> Option<Field> {
        use onnx_ir::node::resize::{ResizeScales, ResizeSizes};

        // Only create a field for static resize (no runtime inputs)
        let has_runtime_scales = matches!(&self.config.scales, Some(ResizeScales::Runtime(_)));
        let has_runtime_sizes = matches!(&self.config.sizes, Some(ResizeSizes::Runtime(_)));

        if has_runtime_scales || has_runtime_sizes {
            return None; // Runtime resize doesn't need a field
        }

        // Check if we have static scales or sizes
        let has_static = matches!(&self.config.scales, Some(ResizeScales::Static(_)))
            || matches!(&self.config.sizes, Some(ResizeSizes::Static(_)));

        if !has_static {
            return None;
        }

        // Determine field type based on input rank
        let input_arg = self.inputs.first().unwrap();
        let input_rank = match &input_arg.ty {
            ArgType::Tensor(t) => t.rank,
            _ => panic!("Resize input must be a tensor"),
        };

        let name = syn::Ident::new(&self.name, proc_macro2::Span::call_site());
        let mode = interpolate_mode(&self.config).ok()?;

        if input_rank == 3 {
            let size = match &self.config.sizes {
                Some(ResizeSizes::Static(sizes)) if !sizes.is_empty() => {
                    let size = sizes[0].to_tokens();
                    quote! { Some(#size) }
                }
                _ => quote! { None },
            };

            let scale_factor = match &self.config.scales {
                Some(ResizeScales::Static(scales)) if !scales.is_empty() => {
                    let scale = scales[0].to_tokens();
                    quote! { Some(#scale) }
                }
                _ => quote! { None },
            };

            Some(Field::new(
                &self.name,
                quote! { burn::nn::interpolate::Interpolate1d },
                quote! {
                    let #name = burn::nn::interpolate::Interpolate1dConfig::new()
                        .with_output_size(#size)
                        .with_scale_factor(#scale_factor)
                        .with_mode(#mode)
                        .init();
                },
            ))
        } else if input_rank == 4 {
            let size = match &self.config.sizes {
                Some(ResizeSizes::Static(sizes)) if sizes.len() >= 2 => {
                    let h = sizes[0].to_tokens();
                    let w = sizes[1].to_tokens();
                    quote! { Some([#h, #w]) }
                }
                _ => quote! { None },
            };

            let scale_factor = match &self.config.scales {
                Some(ResizeScales::Static(scales)) if scales.len() >= 2 => {
                    let h = scales[0].to_tokens();
                    let w = scales[1].to_tokens();
                    quote! { Some([#h, #w]) }
                }
                _ => quote! { None },
            };

            Some(Field::new(
                &self.name,
                quote! { burn::nn::interpolate::Interpolate2d },
                quote! {
                    let #name = burn::nn::interpolate::Interpolate2dConfig::new()
                        .with_output_size(#size)
                        .with_scale_factor(#scale_factor)
                        .with_mode(#mode)
                        .init();
                },
            ))
        } else {
            None
        }
    }

    fn forward(&self, scope: &mut ScopeAtPosition<'_>) -> TokenStream {
        use onnx_ir::node::resize::{KeepAspectRatioPolicy, ResizeScales, ResizeSizes};

        // Before scope.arg, which counts a use of the input
        if needs_nearest_indices(&self.config) {
            return forward_nearest_indices(self, scope);
        }

        let input_arg = self.inputs.first().unwrap();
        let input = scope.arg(input_arg);
        let output = arg_to_ident(self.outputs.first().unwrap());

        let mode = match interpolate_mode(&self.config) {
            Ok(mode) => mode,
            Err(reason) => {
                let message = format!("Resize node '{}': {reason}", self.name);
                return quote! { let #output = compile_error!(#message); };
            }
        };

        // Check if this is static (has field) or runtime resize
        let has_runtime = matches!(&self.config.scales, Some(ResizeScales::Runtime(_)))
            || matches!(&self.config.sizes, Some(ResizeSizes::Runtime(_)));
        let has_static = matches!(&self.config.scales, Some(ResizeScales::Static(_)))
            || matches!(&self.config.sizes, Some(ResizeSizes::Static(_)));

        if !has_runtime && has_static {
            // Static resize - use the field
            let field_name = syn::Ident::new(&self.name, proc_macro2::Span::call_site());
            quote! {
                let #output = self.#field_name.forward(#input);
            }
        } else {
            // Runtime resize - use tensor operations directly
            //
            // Position of each spatial axis (2 = height, 3 = width) in the runtime values.
            // With the `axes` attribute the values only cover the listed axes, in that
            // order; an unlisted axis is left unchanged.
            let position = |dim: usize| match &self.config.axes {
                Some(axes) => axes.iter().position(|&axis| axis == dim),
                None => Some(dim),
            };
            let (height_pos, width_pos) = (position(2), position(3));
            // Sizes only need the input dims when an axis is left unchanged
            let sizes_input_dims = if height_pos.is_none() || width_pos.is_none() {
                quote! { let input_dims = #input.dims(); }
            } else {
                quote! {}
            };
            // Target size of a spatial axis, read from sizes.
            let target = |pos: Option<usize>, dim: usize, values: TokenStream| {
                let dim = proc_macro2::Literal::usize_unsuffixed(dim);
                match pos {
                    Some(pos) => {
                        let pos = proc_macro2::Literal::usize_unsuffixed(pos);
                        quote! { #values[#pos] as usize }
                    }
                    None => quote! { input_dims[#dim] },
                }
            };

            // Handle runtime sizes or scales input
            // Per ONNX spec: either sizes or scales must be provided (mutually exclusive)
            if let Some(ResizeSizes::Runtime(sizes_ref)) = &self.config.sizes {
                // Runtime sizes input
                let sizes_arg = &self.inputs[sizes_ref.input_index];
                let policy = self.config.keep_aspect_ratio_policy;

                if policy != KeepAspectRatioPolicy::Stretch {
                    // keep_aspect_ratio_policy: one scale, the smallest (not_larger) or largest
                    // (not_smaller) ratio sizes[i] / input_dims[d] over the listed axes (`axes`,
                    // or all four without it), applied to each listed spatial axis and rounded
                    // half up. The ratio stays an exact fraction (num / den) so halfway cases
                    // round like the spec. Burn only resizes the spatial axes, so listed batch
                    // and channel sizes must not change. All temporaries live in the block that
                    // computes the target size, so none can shadow the input read afterwards.
                    // burn's interpolate samples with out/in per axis, not the common scale, so
                    // values differ from ONNX when rounding makes them differ (#546).
                    let adjusted = |pos: Option<usize>, dim: usize| {
                        let dim = proc_macro2::Literal::usize_unsuffixed(dim);
                        match pos {
                            Some(_) => quote! { resize(input_dims[#dim]) },
                            None => quote! { input_dims[#dim] },
                        }
                    };
                    let (target_height, target_width) =
                        (adjusted(height_pos, 2), adjusted(width_pos, 3));
                    let common_scale =
                        common_scale(&self.config, &input, sizes_arg, scope, 4, true);
                    return quote! {
                        let #output = {
                            let [target_height, target_width] = {
                                #common_scale
                                [#target_height, #target_width]
                            };
                            burn::tensor::module::interpolate(
                                #input,
                                burn::tensor::ops::InterpolateOptions::new((#mode).into())
                                    .with_output_size([target_height, target_width])
                            )
                        };
                    };
                }

                match &sizes_arg.ty {
                    ArgType::Shape(_) => {
                        let sizes_name = arg_to_ident(sizes_arg);
                        let target_height = target(height_pos, 2, quote! { #sizes_name });
                        let target_width = target(width_pos, 3, quote! { #sizes_name });
                        quote! {
                            let #output = {
                                #sizes_input_dims
                                let target_height = #target_height;
                                let target_width = #target_width;
                                burn::tensor::module::interpolate(
                                    #input,
                                    burn::tensor::ops::InterpolateOptions::new((#mode).into())
                                        .with_output_size([target_height, target_width])
                                )
                            };
                        }
                    }
                    ArgType::Tensor(_) => {
                        let sizes_name = scope.arg(sizes_arg);
                        let target_height = target(height_pos, 2, quote! { sizes_array });
                        let target_width = target(width_pos, 3, quote! { sizes_array });
                        quote! {
                            let #output = {
                                #sizes_input_dims
                                let sizes_data = #sizes_name.to_data().convert::<i64>();
                                let sizes_array = sizes_data.as_slice::<i64>().unwrap();
                                let target_height = #target_height;
                                let target_width = #target_width;
                                burn::tensor::module::interpolate(
                                    #input,
                                    burn::tensor::ops::InterpolateOptions::new((#mode).into())
                                        .with_output_size([target_height, target_width])
                                )
                            };
                        }
                    }
                    _ => panic!("Runtime resize sizes must be Shape or Tensor"),
                }
            } else if let Some(ResizeScales::Runtime(scales_ref)) = &self.config.scales {
                // Preserve the supplied scales: resolving sizes and recomputing the ratio
                // changes sampling positions when the scaled size is fractional.
                let scales_arg = &self.inputs[scales_ref.input_index];
                let scale = |pos: Option<usize>, values: TokenStream| match pos {
                    Some(pos) => {
                        let pos = proc_macro2::Literal::usize_unsuffixed(pos);
                        quote! { #values[#pos] as f32 }
                    }
                    None => quote! { 1.0f32 },
                };

                match &scales_arg.ty {
                    ArgType::Shape(_) => {
                        let scales_name = arg_to_ident(scales_arg);
                        let height = scale(height_pos, quote! { #scales_name });
                        let width = scale(width_pos, quote! { #scales_name });
                        quote! {
                            let #output = burn::tensor::module::interpolate(
                                #input,
                                burn::tensor::ops::InterpolateOptions::new((#mode).into())
                                    .with_scale_factor([#height, #width])
                            );
                        }
                    }
                    ArgType::Tensor(_) => {
                        let scales_name = scope.arg(scales_arg);
                        let height = scale(height_pos, quote! { scales_array });
                        let width = scale(width_pos, quote! { scales_array });
                        quote! {
                            let #output = burn::tensor::module::interpolate(
                                #input,
                                {
                                    let scales_data = #scales_name.to_data().convert::<f32>();
                                    let scales_array = scales_data.as_slice::<f32>().unwrap();
                                    burn::tensor::ops::InterpolateOptions::new((#mode).into())
                                        .with_scale_factor([#height, #width])
                                }
                            );
                        }
                    }
                    _ => panic!("Runtime resize scales must be Shape or Tensor"),
                }
            } else {
                panic!("Runtime resize requires either sizes or scales input")
            }
        }
    }
}

/// Bind `input_dims` and `sizes`, the runtime `sizes` input of a Resize.
fn read_sizes(
    input: &TokenStream,
    sizes_arg: &Argument,
    scope: &mut ScopeAtPosition<'_>,
) -> TokenStream {
    match &sizes_arg.ty {
        ArgType::Shape(_) => {
            let sizes_name = arg_to_ident(sizes_arg);
            quote! { let (input_dims, sizes) = (#input.dims(), #sizes_name); }
        }
        ArgType::Tensor(_) => {
            let sizes_name = scope.arg(sizes_arg);
            quote! {
                let (input_dims, sizes_data) =
                    (#input.dims(), #sizes_name.to_data().convert::<i64>());
                let sizes = sizes_data.as_slice::<i64>().unwrap();
            }
        }
        _ => panic!("Runtime resize sizes must be Shape or Tensor"),
    }
}

/// Bind the common scale of a runtime keep_aspect_ratio_policy as the fraction `num / den`,
/// and `resize`, which applies it to an input size.
fn common_scale(
    config: &onnx_ir::node::resize::ResizeConfig,
    input: &TokenStream,
    sizes_arg: &Argument,
    scope: &mut ScopeAtPosition<'_>,
    rank: usize,
    assert_leading_unchanged: bool,
) -> TokenStream {
    use onnx_ir::node::resize::KeepAspectRatioPolicy;

    let read_sizes = read_sizes(input, sizes_arg, scope);
    let listed: Vec<(usize, usize)> = match &config.axes {
        Some(axes) => axes.iter().copied().enumerate().collect(),
        None => (0..rank).map(|dim| (dim, dim)).collect(),
    };
    let ratios = listed.iter().map(|&(pos, dim)| {
        let (pos, dim) = (
            proc_macro2::Literal::usize_unsuffixed(pos),
            proc_macro2::Literal::usize_unsuffixed(dim),
        );
        quote! { (sizes[#pos] as i128, input_dims[#dim] as i128) }
    });
    let compare = match config.keep_aspect_ratio_policy {
        KeepAspectRatioPolicy::NotLarger => quote! { <= },
        _ => quote! { >= },
    };
    let unchanged: Vec<_> = if assert_leading_unchanged {
        listed
            .iter()
            .filter(|&&(_, dim)| dim < 2)
            .map(|&(_, dim)| {
                let message = format!("Resize: keep_aspect_ratio_policy would resize axis {dim}");
                let dim = proc_macro2::Literal::usize_unsuffixed(dim);
                quote! { assert!(resize(input_dims[#dim]) == input_dims[#dim], #message); }
            })
            .collect()
    } else {
        Vec::new()
    };
    quote! {
        #read_sizes
        let (num, den) = [#(#ratios),*]
            .into_iter()
            .reduce(|a, b| if a.0 * b.1 #compare b.0 * a.1 { a } else { b })
            .unwrap();
        let resize = |size: usize| {
            (2 * num * size as i128 + den).div_euclid(2 * den) as usize
        };
        #(#unchanged)*
    }
}

/// Whether a nearest Resize samples in a way burn's `interpolate` cannot express, so that
/// `forward` computes the source indices itself. Burn only has asymmetric/floor (`Nearest`)
/// and half_pixel/round_prefer_ceil (`NearestExact`).
fn needs_nearest_indices(config: &onnx_ir::node::resize::ResizeConfig) -> bool {
    use onnx_ir::node::resize::{CoordinateTransformMode, NearestMode, ResizeMode};

    config.mode == ResizeMode::Nearest
        && config.exclude_outside == 0
        && match config.coordinate_transformation_mode {
            CoordinateTransformMode::HalfPixel => {
                config.nearest_mode != NearestMode::RoundPreferCeil
            }
            CoordinateTransformMode::Asymmetric => config.nearest_mode != NearestMode::Floor,
            CoordinateTransformMode::AlignCorners => true,
            _ => false,
        }
}

/// Nearest Resize as one `select` per resized axis, with the source indices computed on
/// the host from the ONNX coordinate and rounding formulas.
///
/// Each axis is `(dim, size, num, den)`: `num / den` is the input step per output element,
/// kept as a fraction so that f64 represents halfway positions exactly. It is `in / out`
/// for sizes, `1 / scale` for scales and the inverse of the common scale for
/// keep_aspect_ratio_policy. The temporaries reading the inputs live in the block before
/// `into_iter`, so none can shadow the data input.
fn forward_nearest_indices(
    node: &onnx_ir::node::resize::ResizeNode,
    scope: &mut ScopeAtPosition<'_>,
) -> TokenStream {
    use onnx_ir::node::resize::{
        CoordinateTransformMode, KeepAspectRatioPolicy, NearestMode, ResizeScales, ResizeSizes,
    };
    use proc_macro2::Literal;

    let config = &node.config;
    let input_arg = node.inputs.first().unwrap();
    let input = scope.arg(input_arg);
    let output = arg_to_ident(node.outputs.first().unwrap());
    let rank = input_arg.ty.rank();
    let policy = config.keep_aspect_ratio_policy;

    // onnx-ir already applied the policy to constant sizes and only keeps the rounded
    // result, not the common scale the coordinates depend on
    if policy != KeepAspectRatioPolicy::Stretch
        && matches!(config.sizes, Some(ResizeSizes::Static(_)))
        && config.coordinate_transformation_mode != CoordinateTransformMode::AlignCorners
    {
        let message = format!(
            "Resize node '{}': nearest interpolation with {:?} coordinates, {:?} rounding, constant sizes and keep_aspect_ratio_policy {policy:?} is not supported",
            node.name, config.coordinate_transformation_mode, config.nearest_mode
        );
        return quote! { let #output = compile_error!(#message); };
    }

    // Axes with their position in the runtime values. With `axes` the values only
    // cover the listed axes, in that order; an unlisted axis is left unchanged.
    let runtime_axes = (0..rank).filter_map(|dim| {
        let pos = match &config.axes {
            Some(axes) => axes.iter().position(|&axis| axis == dim)?,
            None => dim,
        };
        Some((
            Literal::usize_unsuffixed(dim),
            Literal::usize_unsuffixed(pos),
        ))
    });
    let from_size = |dim: &Literal, size: TokenStream| quote! { (#dim, #size, input_dims[#dim] as f64, #size as f64) };
    let from_scale = |dim: &Literal, scale: TokenStream| {
        quote! { (#dim, (input_dims[#dim] as f64 * #scale) as usize, 1.0, #scale) }
    };

    let (setup, entries): (TokenStream, Vec<TokenStream>) = match (&config.sizes, &config.scales) {
        (Some(ResizeSizes::Static(sizes)), _) => {
            let entries = (2..rank)
                .zip(sizes)
                .map(|(dim, size)| from_size(&Literal::usize_unsuffixed(dim), size.to_tokens()))
                .collect();
            (quote! { let input_dims = #input.dims(); }, entries)
        }
        (_, Some(ResizeScales::Static(scales))) => {
            let entries = (2..rank)
                .zip(scales)
                .map(|(dim, &scale)| {
                    let scale = Literal::f64_unsuffixed(f64::from(scale));
                    from_scale(&Literal::usize_unsuffixed(dim), quote! { #scale })
                })
                .collect();
            (quote! { let input_dims = #input.dims(); }, entries)
        }
        (Some(ResizeSizes::Runtime(sizes_ref)), _) => {
            let sizes_arg = &node.inputs[sizes_ref.input_index];
            if policy != KeepAspectRatioPolicy::Stretch {
                let entries = runtime_axes
                    .map(|(dim, _)| {
                        quote! { (#dim, resize(input_dims[#dim]), den as f64, num as f64) }
                    })
                    .collect();
                let common_scale = common_scale(config, &input, sizes_arg, scope, rank, false);
                (common_scale, entries)
            } else {
                let read = read_sizes(&input, sizes_arg, scope);
                let entries = runtime_axes
                    .map(|(dim, pos)| from_size(&dim, quote! { sizes[#pos] as usize }))
                    .collect();
                (read, entries)
            }
        }
        (_, Some(ResizeScales::Runtime(scales_ref))) => {
            let scales_arg = &node.inputs[scales_ref.input_index];
            let read = match &scales_arg.ty {
                ArgType::Shape(_) => {
                    let scales = arg_to_ident(scales_arg);
                    quote! { let (input_dims, scales) = (#input.dims(), #scales); }
                }
                _ => {
                    let scales = scope.arg(scales_arg);
                    quote! {
                        let (input_dims, scales_data) =
                            (#input.dims(), #scales.to_data().convert::<f32>());
                        let scales = scales_data.as_slice::<f32>().unwrap();
                    }
                }
            };
            let entries = runtime_axes
                .map(|(dim, pos)| from_scale(&dim, quote! { scales[#pos] as f64 }))
                .collect();
            (read, entries)
        }
        // onnx-ir rejects a Resize without scales or sizes
        (None, None) => {
            return quote! { let #output = compile_error!("Resize requires either sizes or scales"); };
        }
    };

    // Position in the input of output element `i`
    let position = match config.coordinate_transformation_mode {
        CoordinateTransformMode::Asymmetric => quote! { i as f64 * num / den },
        CoordinateTransformMode::AlignCorners => {
            quote! { i as f64 * last as f64 / (size - 1).max(1) as f64 }
        }
        _ => quote! { (i as f64 + 0.5) * num / den - 0.5 },
    };
    let step = match config.coordinate_transformation_mode {
        CoordinateTransformMode::AlignCorners => quote! { _, _ },
        _ => quote! { num, den },
    };
    // f64::floor and f64::ceil need std. The cast truncates and saturates at 0, which is
    // floor once clamped to the input; ceil adds 1 when the cast dropped a fraction.
    let ceil = quote! { floor + usize::from((floor as f64) < position) };
    let (position, nearest) = match config.nearest_mode {
        NearestMode::Floor => (position, quote! { floor }),
        NearestMode::Ceil => (position, ceil),
        NearestMode::RoundPreferCeil => (quote! { #position + 0.5 }, quote! { floor }),
        NearestMode::RoundPreferFloor => (quote! { #position - 0.5 }, ceil),
    };

    quote! {
        let #output = {
            #setup
            let mut axes = [#(#entries),*];
            axes.sort_unstable_by_key(|&(dim, size, _, _)| size >= input_dims[dim]);
            axes
        }
            .into_iter()
            .fold(#input, |tensor, (dim, size, #step)| {
                let last = tensor.dims()[dim].saturating_sub(1);
                let indices = (0..size)
                    .map(|i| {
                        let position = #position;
                        let floor = position as usize;
                        (#nearest).min(last) as i64
                    })
                    .collect::<alloc::vec::Vec<_>>();
                let indices = Tensor::<1, burn::tensor::Int>::from_data(
                    burn::tensor::TensorData::from(indices.as_slice()),
                    (&tensor.device(), burn::tensor::DType::I64),
                );
                tensor.select(dim, indices)
            });
    }
}

// Both module fields and runtime calls use the same ONNX-to-Burn translation.
fn interpolate_mode(config: &onnx_ir::node::resize::ResizeConfig) -> Result<TokenStream, String> {
    use onnx_ir::node::resize::{CoordinateTransformMode, NearestMode, ResizeMode};

    if config.exclude_outside != 0 {
        return Err("exclude_outside=1 is not supported by Burn interpolation".into());
    }
    if config.antialias != 0 && config.mode != ResizeMode::Nearest {
        return Err("antialias=1 is not supported by Burn interpolation".into());
    }
    match config.mode {
        ResizeMode::Nearest => match (&config.coordinate_transformation_mode, &config.nearest_mode)
        {
            (CoordinateTransformMode::Asymmetric, NearestMode::Floor) => {
                Ok(quote! { burn::nn::interpolate::InterpolateMode::Nearest })
            }
            (CoordinateTransformMode::HalfPixel, NearestMode::RoundPreferCeil) => {
                Ok(quote! { burn::nn::interpolate::InterpolateMode::NearestExact })
            }
            // HalfPixel, Asymmetric and AlignCorners take the needs_nearest_indices path
            (transform, _) => Err(format!(
                "nearest interpolation with {transform:?} coordinates is not supported"
            )),
        },
        ResizeMode::Linear | ResizeMode::Cubic => {
            let coordinate_transform = match config.coordinate_transformation_mode {
                CoordinateTransformMode::HalfPixel => {
                    quote! { burn::tensor::ops::CoordinateTransformMode::HalfPixel }
                }
                CoordinateTransformMode::AlignCorners => {
                    quote! { burn::tensor::ops::CoordinateTransformMode::AlignCorners }
                }
                ref transform => {
                    return Err(format!(
                        "{transform:?} coordinates are not supported by Burn linear/cubic interpolation"
                    ));
                }
            };
            if config.mode == ResizeMode::Linear {
                Ok(quote! {
                    burn::nn::interpolate::InterpolateMode::Linear { coordinate_transform: #coordinate_transform }
                })
            } else {
                let a = config.cubic_coeff_a.to_tokens();
                Ok(quote! {
                    burn::nn::interpolate::InterpolateMode::Cubic { coordinate_transform: #coordinate_transform, a: #a }
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_helpers::*;
    use insta::assert_snapshot;
    use onnx_ir::ir::{DType, RuntimeInputRef};
    use onnx_ir::node::resize::{
        CoordinateTransformMode, KeepAspectRatioPolicy, NearestMode, ResizeConfig, ResizeMode,
        ResizeNodeBuilder, ResizeScales, ResizeSizes,
    };

    #[test]
    fn nearest_exact_static_field() {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 4, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(ResizeConfig {
                sizes: Some(ResizeSizes::Static(vec![2, 2])),
                nearest_mode: onnx_ir::node::resize::NearestMode::RoundPreferCeil,
                ..Default::default()
            })
            .build();
        assert_snapshot!(codegen_field_init(&node), @r"
        let resize = burn::nn::interpolate::Interpolate2dConfig::new()
            .with_output_size(Some([2, 2]))
            .with_scale_factor(None)
            .with_mode(burn::nn::interpolate::InterpolateMode::NearestExact)
            .init();
        ");
    }

    #[test]
    fn cubic_static_field_preserves_coefficient_and_alignment() {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 4, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(ResizeConfig {
                mode: ResizeMode::Cubic,
                scales: Some(ResizeScales::Static(vec![1.5, 2.5])),
                coordinate_transformation_mode: CoordinateTransformMode::AlignCorners,
                cubic_coeff_a: -0.5,
                ..Default::default()
            })
            .build();
        assert_snapshot!(codegen_field_init(&node), @r"
        let resize = burn::nn::interpolate::Interpolate2dConfig::new()
            .with_output_size(None)
            .with_scale_factor(Some([1.5, 2.5]))
            .with_mode(burn::nn::interpolate::InterpolateMode::Cubic {
                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                a: -0.5,
            })
            .init();
        ");
    }

    #[test]
    fn linear_1d_static_field() {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 3, DType::F32)
            .output_tensor("y", 3, DType::F32)
            .config(ResizeConfig {
                mode: ResizeMode::Linear,
                sizes: Some(ResizeSizes::Static(vec![5])),
                ..Default::default()
            })
            .build();
        assert_snapshot!(codegen_field_init(&node), @r"
        let resize = burn::nn::interpolate::Interpolate1dConfig::new()
            .with_output_size(Some(5))
            .with_scale_factor(None)
            .with_mode(burn::nn::interpolate::InterpolateMode::Linear {
                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
            })
            .init();
        ");
    }

    #[test]
    fn nearest_exact_runtime() {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 4, DType::F32)
            .input_shape("sizes", 4)
            .output_tensor("y", 4, DType::F32)
            .config(ResizeConfig {
                sizes: Some(ResizeSizes::Runtime(RuntimeInputRef::new(
                    "sizes".into(),
                    1,
                ))),
                nearest_mode: onnx_ir::node::resize::NearestMode::RoundPreferCeil,
                ..Default::default()
            })
            .build();
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, x: Tensor<4>, sizes: [i64; 4]) -> Tensor<4> {
            let y = {
                let target_height = sizes[2] as usize;
                let target_width = sizes[3] as usize;
                burn::tensor::module::interpolate(
                    x,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::NearestExact).into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            y
        }
        ");
    }

    #[test]
    fn runtime_scales_preserve_unlisted_axis() {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("scales", 1, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(ResizeConfig {
                mode: ResizeMode::Linear,
                scales: Some(ResizeScales::Runtime(RuntimeInputRef::new(
                    "scales".into(),
                    1,
                ))),
                axes: Some(vec![3]),
                ..Default::default()
            })
            .build();
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, x: Tensor<4>, scales: Tensor<1>) -> Tensor<4> {
            let y = burn::tensor::module::interpolate(
                x,
                {
                    let scales_data = scales.to_data().convert::<f32>();
                    let scales_array = scales_data.as_slice::<f32>().unwrap();
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Linear {
                                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                            })
                                .into(),
                        )
                        .with_scale_factor([1.0f32, scales_array[0] as f32])
                },
            );
            y
        }
        ");
    }

    fn nearest_indices_node(
        rank: usize,
        config: ResizeConfig,
    ) -> onnx_ir::node::resize::ResizeNode {
        let builder = ResizeNodeBuilder::new("resize")
            .input_tensor("x", rank, DType::F32)
            .output_tensor("y", rank, DType::F32);
        let builder = match (&config.scales, &config.sizes) {
            (Some(ResizeScales::Runtime(_)), _) => builder.input_tensor("scales", 1, DType::F32),
            (_, Some(ResizeSizes::Runtime(_))) => builder.input_tensor("sizes", 1, DType::I64),
            _ => builder,
        };
        builder.config(config).build()
    }

    #[test]
    fn nearest_indices_static_sizes() {
        let node = nearest_indices_node(
            4,
            ResizeConfig {
                sizes: Some(ResizeSizes::Static(vec![2, 3])),
                ..Default::default()
            },
        );
        assert!(codegen_field_init(&node).is_empty());
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
            let y = {
                let input_dims = x.dims();
                let mut axes = [
                    (2, 2, input_dims[2] as f64, 2 as f64),
                    (3, 3, input_dims[3] as f64, 3 as f64),
                ];
                axes.sort_unstable_by_key(|&(dim, size, _, _)| size >= input_dims[dim]);
                axes
            }
                .into_iter()
                .fold(
                    x,
                    |tensor, (dim, size, num, den)| {
                        let last = tensor.dims()[dim].saturating_sub(1);
                        let indices = (0..size)
                            .map(|i| {
                                let position = (i as f64 + 0.5) * num / den - 0.5 - 0.5;
                                let floor = position as usize;
                                (floor + usize::from((floor as f64) < position)).min(last) as i64
                            })
                            .collect::<alloc::vec::Vec<_>>();
                        let indices = Tensor::<
                            1,
                            burn::tensor::Int,
                        >::from_data(
                            burn::tensor::TensorData::from(indices.as_slice()),
                            (&tensor.device(), burn::tensor::DType::I64),
                        );
                        tensor.select(dim, indices)
                    },
                );
            y
        }
        ");
    }

    #[test]
    fn nearest_indices_static_scales_1d_ceil() {
        let node = nearest_indices_node(
            3,
            ResizeConfig {
                scales: Some(ResizeScales::Static(vec![0.5])),
                coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
                nearest_mode: NearestMode::Ceil,
                ..Default::default()
            },
        );
        assert!(codegen_field_init(&node).is_empty());
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
            let y = {
                let input_dims = x.dims();
                let mut axes = [(2, (input_dims[2] as f64 * 0.5) as usize, 1.0, 0.5)];
                axes.sort_unstable_by_key(|&(dim, size, _, _)| size >= input_dims[dim]);
                axes
            }
                .into_iter()
                .fold(
                    x,
                    |tensor, (dim, size, num, den)| {
                        let last = tensor.dims()[dim].saturating_sub(1);
                        let indices = (0..size)
                            .map(|i| {
                                let position = i as f64 * num / den;
                                let floor = position as usize;
                                (floor + usize::from((floor as f64) < position)).min(last) as i64
                            })
                            .collect::<alloc::vec::Vec<_>>();
                        let indices = Tensor::<
                            1,
                            burn::tensor::Int,
                        >::from_data(
                            burn::tensor::TensorData::from(indices.as_slice()),
                            (&tensor.device(), burn::tensor::DType::I64),
                        );
                        tensor.select(dim, indices)
                    },
                );
            y
        }
        ");
    }

    #[test]
    fn nearest_indices_runtime_scales_axes() {
        let node = nearest_indices_node(
            4,
            ResizeConfig {
                scales: Some(ResizeScales::Runtime(RuntimeInputRef::new(
                    "scales".into(),
                    1,
                ))),
                nearest_mode: NearestMode::Floor,
                axes: Some(vec![3]),
                ..Default::default()
            },
        );
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, x: Tensor<4>, scales: Tensor<1>) -> Tensor<4> {
            let y = {
                let (input_dims, scales_data) = (x.dims(), scales.to_data().convert::<f32>());
                let scales = scales_data.as_slice::<f32>().unwrap();
                let mut axes = [
                    (
                        3,
                        (input_dims[3] as f64 * scales[0] as f64) as usize,
                        1.0,
                        scales[0] as f64,
                    ),
                ];
                axes.sort_unstable_by_key(|&(dim, size, _, _)| size >= input_dims[dim]);
                axes
            }
                .into_iter()
                .fold(
                    x,
                    |tensor, (dim, size, num, den)| {
                        let last = tensor.dims()[dim].saturating_sub(1);
                        let indices = (0..size)
                            .map(|i| {
                                let position = (i as f64 + 0.5) * num / den - 0.5;
                                let floor = position as usize;
                                (floor).min(last) as i64
                            })
                            .collect::<alloc::vec::Vec<_>>();
                        let indices = Tensor::<
                            1,
                            burn::tensor::Int,
                        >::from_data(
                            burn::tensor::TensorData::from(indices.as_slice()),
                            (&tensor.device(), burn::tensor::DType::I64),
                        );
                        tensor.select(dim, indices)
                    },
                );
            y
        }
        ");
    }

    #[test]
    fn nearest_indices_runtime_sizes_align_corners() {
        let node = nearest_indices_node(
            4,
            ResizeConfig {
                sizes: Some(ResizeSizes::Runtime(RuntimeInputRef::new(
                    "sizes".into(),
                    1,
                ))),
                coordinate_transformation_mode: CoordinateTransformMode::AlignCorners,
                nearest_mode: NearestMode::RoundPreferCeil,
                ..Default::default()
            },
        );
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, x: Tensor<4>, sizes: Tensor<1, Int>) -> Tensor<4> {
            let y = {
                let (input_dims, sizes_data) = (x.dims(), sizes.to_data().convert::<i64>());
                let sizes = sizes_data.as_slice::<i64>().unwrap();
                let mut axes = [
                    (0, sizes[0] as usize, input_dims[0] as f64, sizes[0] as usize as f64),
                    (1, sizes[1] as usize, input_dims[1] as f64, sizes[1] as usize as f64),
                    (2, sizes[2] as usize, input_dims[2] as f64, sizes[2] as usize as f64),
                    (3, sizes[3] as usize, input_dims[3] as f64, sizes[3] as usize as f64),
                ];
                axes.sort_unstable_by_key(|&(dim, size, _, _)| size >= input_dims[dim]);
                axes
            }
                .into_iter()
                .fold(
                    x,
                    |tensor, (dim, size, _, _)| {
                        let last = tensor.dims()[dim].saturating_sub(1);
                        let indices = (0..size)
                            .map(|i| {
                                let position = i as f64 * last as f64 / (size - 1).max(1) as f64
                                    + 0.5;
                                let floor = position as usize;
                                (floor).min(last) as i64
                            })
                            .collect::<alloc::vec::Vec<_>>();
                        let indices = Tensor::<
                            1,
                            burn::tensor::Int,
                        >::from_data(
                            burn::tensor::TensorData::from(indices.as_slice()),
                            (&tensor.device(), burn::tensor::DType::I64),
                        );
                        tensor.select(dim, indices)
                    },
                );
            y
        }
        ");
    }

    #[test]
    fn nearest_indices_runtime_keep_aspect_ratio() {
        let node = nearest_indices_node(
            4,
            ResizeConfig {
                sizes: Some(ResizeSizes::Runtime(RuntimeInputRef::new(
                    "sizes".into(),
                    1,
                ))),
                axes: Some(vec![2, 3]),
                keep_aspect_ratio_policy: KeepAspectRatioPolicy::NotLarger,
                ..Default::default()
            },
        );
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, x: Tensor<4>, sizes: Tensor<1, Int>) -> Tensor<4> {
            let y = {
                let (input_dims, sizes_data) = (x.dims(), sizes.to_data().convert::<i64>());
                let sizes = sizes_data.as_slice::<i64>().unwrap();
                let (num, den) = [
                    (sizes[0] as i128, input_dims[2] as i128),
                    (sizes[1] as i128, input_dims[3] as i128),
                ]
                    .into_iter()
                    .reduce(|a, b| if a.0 * b.1 <= b.0 * a.1 { a } else { b })
                    .unwrap();
                let resize = |size: usize| {
                    (2 * num * size as i128 + den).div_euclid(2 * den) as usize
                };
                let mut axes = [
                    (2, resize(input_dims[2]), den as f64, num as f64),
                    (3, resize(input_dims[3]), den as f64, num as f64),
                ];
                axes.sort_unstable_by_key(|&(dim, size, _, _)| size >= input_dims[dim]);
                axes
            }
                .into_iter()
                .fold(
                    x,
                    |tensor, (dim, size, num, den)| {
                        let last = tensor.dims()[dim].saturating_sub(1);
                        let indices = (0..size)
                            .map(|i| {
                                let position = (i as f64 + 0.5) * num / den - 0.5 - 0.5;
                                let floor = position as usize;
                                (floor + usize::from((floor as f64) < position)).min(last) as i64
                            })
                            .collect::<alloc::vec::Vec<_>>();
                        let indices = Tensor::<
                            1,
                            burn::tensor::Int,
                        >::from_data(
                            burn::tensor::TensorData::from(indices.as_slice()),
                            (&tensor.device(), burn::tensor::DType::I64),
                        );
                        tensor.select(dim, indices)
                    },
                );
            y
        }
        ");
    }

    #[test]
    fn nearest_indices_runtime_keep_aspect_ratio_omitted_axes() {
        let node = nearest_indices_node(
            4,
            ResizeConfig {
                sizes: Some(ResizeSizes::Runtime(RuntimeInputRef::new(
                    "sizes".into(),
                    1,
                ))),
                nearest_mode: NearestMode::Floor,
                keep_aspect_ratio_policy: KeepAspectRatioPolicy::NotSmaller,
                ..Default::default()
            },
        );
        assert_snapshot!(codegen_forward_default(&node), @r"
        pub fn forward(&self, x: Tensor<4>, sizes: Tensor<1, Int>) -> Tensor<4> {
            let y = {
                let (input_dims, sizes_data) = (x.dims(), sizes.to_data().convert::<i64>());
                let sizes = sizes_data.as_slice::<i64>().unwrap();
                let (num, den) = [
                    (sizes[0] as i128, input_dims[0] as i128),
                    (sizes[1] as i128, input_dims[1] as i128),
                    (sizes[2] as i128, input_dims[2] as i128),
                    (sizes[3] as i128, input_dims[3] as i128),
                ]
                    .into_iter()
                    .reduce(|a, b| if a.0 * b.1 >= b.0 * a.1 { a } else { b })
                    .unwrap();
                let resize = |size: usize| {
                    (2 * num * size as i128 + den).div_euclid(2 * den) as usize
                };
                let mut axes = [
                    (0, resize(input_dims[0]), den as f64, num as f64),
                    (1, resize(input_dims[1]), den as f64, num as f64),
                    (2, resize(input_dims[2]), den as f64, num as f64),
                    (3, resize(input_dims[3]), den as f64, num as f64),
                ];
                axes.sort_unstable_by_key(|&(dim, size, _, _)| size >= input_dims[dim]);
                axes
            }
                .into_iter()
                .fold(
                    x,
                    |tensor, (dim, size, num, den)| {
                        let last = tensor.dims()[dim].saturating_sub(1);
                        let indices = (0..size)
                            .map(|i| {
                                let position = (i as f64 + 0.5) * num / den - 0.5;
                                let floor = position as usize;
                                (floor).min(last) as i64
                            })
                            .collect::<alloc::vec::Vec<_>>();
                        let indices = Tensor::<
                            1,
                            burn::tensor::Int,
                        >::from_data(
                            burn::tensor::TensorData::from(indices.as_slice()),
                            (&tensor.device(), burn::tensor::DType::I64),
                        );
                        tensor.select(dim, indices)
                    },
                );
            y
        }
        ");
    }

    #[test]
    fn nearest_indices_static_keep_aspect_ratio_is_rejected() {
        let node = nearest_indices_node(
            4,
            ResizeConfig {
                sizes: Some(ResizeSizes::Static(vec![2, 3])),
                keep_aspect_ratio_policy: KeepAspectRatioPolicy::NotLarger,
                ..Default::default()
            },
        );
        assert_snapshot!(codegen_forward_default(&node), @r#"
        pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
            let y = compile_error!(
                "Resize node 'resize': nearest interpolation with HalfPixel coordinates, RoundPreferFloor rounding, constant sizes and keep_aspect_ratio_policy NotLarger is not supported"
            );
            y
        }
        "#);
    }

    #[test]
    fn nearest_indices_inputs_named_like_its_temporaries_are_accepted() {
        for temporary in [
            "input_dims",
            "axes",
            "sizes",
            "sizes_data",
            "num",
            "den",
            "resize",
            "tensor",
            "dim",
            "size",
            "last",
            "indices",
            "position",
            "floor",
            "i",
        ] {
            for policy in [
                KeepAspectRatioPolicy::Stretch,
                KeepAspectRatioPolicy::NotLarger,
            ] {
                for (data, sizes) in [(temporary, "size_values"), ("x", temporary)] {
                    let node = ResizeNodeBuilder::new("resize")
                        .input_tensor(data, 4, DType::F32)
                        .input_tensor(sizes, 1, DType::I64)
                        .output_tensor("y", 4, DType::F32)
                        .config(ResizeConfig {
                            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef::new(
                                sizes.into(),
                                1,
                            ))),
                            keep_aspect_ratio_policy: policy,
                            ..Default::default()
                        })
                        .build();
                    assert_eq!(
                        shadow_check_result(&node),
                        Ok(()),
                        "{data}, {sizes}, {policy:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn unsupported_nearest_emits_compile_error() {
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("x", 4, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(ResizeConfig {
                sizes: Some(ResizeSizes::Static(vec![2, 2])),
                coordinate_transformation_mode: CoordinateTransformMode::PytorchHalfPixel,
                ..Default::default()
            })
            .build();
        assert!(codegen_field_init(&node).is_empty());
        assert_snapshot!(codegen_forward_default(&node), @r#"
        pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
            let y = compile_error!(
                "Resize node 'resize': nearest interpolation with PytorchHalfPixel coordinates is not supported"
            );
            y
        }
        "#);
    }

    #[test]
    fn unsupported_resize_settings_are_rejected() {
        use super::interpolate_mode;
        for transform in [
            CoordinateTransformMode::Asymmetric,
            CoordinateTransformMode::PytorchHalfPixel,
            CoordinateTransformMode::HalfPixelSymmetric,
            CoordinateTransformMode::TfCropAndResize,
            CoordinateTransformMode::TfHalfPixelForNn,
        ] {
            let config = ResizeConfig {
                mode: ResizeMode::Linear,
                coordinate_transformation_mode: transform,
                ..Default::default()
            };
            assert!(
                interpolate_mode(&config)
                    .unwrap_err()
                    .contains("coordinates")
            );
        }
        for (attribute, config) in [
            (
                "exclude_outside",
                ResizeConfig {
                    mode: ResizeMode::Cubic,
                    exclude_outside: 1,
                    ..Default::default()
                },
            ),
            (
                "antialias",
                ResizeConfig {
                    mode: ResizeMode::Linear,
                    antialias: 1,
                    ..Default::default()
                },
            ),
        ] {
            assert!(interpolate_mode(&config).unwrap_err().contains(attribute));
        }
    }

    // ==================== Static Resize - Rank 3 (1D) Tests ====================

    #[test]
    fn test_resize_1d_static_sizes_nearest() {
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            scales: None,
            sizes: Some(ResizeSizes::Static(vec![64])),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("upsample")
            .input_tensor("signal", 3, DType::F32)
            .output_tensor("upsampled", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, signal: Tensor<3>) -> Tensor<3> {
            let upsampled = self.upsample.forward(signal);
            upsampled
        }
        ");
    }

    #[test]
    fn test_resize_1d_static_scales_linear() {
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            scales: Some(ResizeScales::Static(vec![2.0])),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("interpolate")
            .input_tensor("audio", 3, DType::F32)
            .output_tensor("resampled", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, audio: Tensor<3>) -> Tensor<3> {
            let resampled = self.interpolate.forward(audio);
            resampled
        }
        ");
    }

    #[test]
    fn test_resize_1d_static_sizes_cubic() {
        let config = ResizeConfig {
            mode: ResizeMode::Cubic,
            scales: None,
            sizes: Some(ResizeSizes::Static(vec![128])),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("resize1d")
            .input_tensor("waveform", 3, DType::F32)
            .output_tensor("output", 3, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, waveform: Tensor<3>) -> Tensor<3> {
            let output = self.resize1d.forward(waveform);
            output
        }
        ");
    }

    // ==================== Static Resize - Rank 4 (2D) Tests ====================

    #[test]
    fn test_resize_2d_static_sizes_nearest() {
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            scales: None,
            sizes: Some(ResizeSizes::Static(vec![224, 224])),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("resize")
            .input_tensor("image", 4, DType::F32)
            .output_tensor("resized", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, image: Tensor<4>) -> Tensor<4> {
            let resized = self.resize.forward(image);
            resized
        }
        ");
    }

    #[test]
    fn test_resize_2d_static_sizes_linear() {
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            scales: None,
            sizes: Some(ResizeSizes::Static(vec![512, 512])),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("upscale")
            .input_tensor("input_img", 4, DType::F32)
            .output_tensor("output_img", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input_img: Tensor<4>) -> Tensor<4> {
            let output_img = self.upscale.forward(input_img);
            output_img
        }
        ");
    }

    #[test]
    fn test_resize_2d_static_sizes_cubic() {
        let config = ResizeConfig {
            mode: ResizeMode::Cubic,
            scales: None,
            sizes: Some(ResizeSizes::Static(vec![128, 256])),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("bicubic_resize")
            .input_tensor("features", 4, DType::F32)
            .output_tensor("scaled", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, features: Tensor<4>) -> Tensor<4> {
            let scaled = self.bicubic_resize.forward(features);
            scaled
        }
        ");
    }

    #[test]
    fn test_resize_2d_static_scales_nearest() {
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            scales: Some(ResizeScales::Static(vec![2.0, 2.0])),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("double_size")
            .input_tensor("tensor", 4, DType::F32)
            .output_tensor("doubled", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, tensor: Tensor<4>) -> Tensor<4> {
            let doubled = self.double_size.forward(tensor);
            doubled
        }
        ");
    }

    #[test]
    fn test_resize_2d_static_scales_linear() {
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            scales: Some(ResizeScales::Static(vec![0.5, 0.5])),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("downsample")
            .input_tensor("hires", 4, DType::F32)
            .output_tensor("lores", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, hires: Tensor<4>) -> Tensor<4> {
            let lores = self.downsample.forward(hires);
            lores
        }
        ");
    }

    #[test]
    fn test_resize_2d_static_scales_cubic() {
        let config = ResizeConfig {
            mode: ResizeMode::Cubic,
            scales: Some(ResizeScales::Static(vec![1.5, 1.5])),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("scale_up")
            .input_tensor("data", 4, DType::F32)
            .output_tensor("result", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, data: Tensor<4>) -> Tensor<4> {
            let result = self.scale_up.forward(data);
            result
        }
        ");
    }

    // ==================== Runtime Resize with Shape Input Tests ====================

    #[test]
    fn test_resize_runtime_shape_nearest() {
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            scales: None,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "target_size".to_string(),
                input_index: 1,
            })),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("dynamic_resize")
            .input_tensor("input", 4, DType::F32)
            .input_shape("target_size", 4)
            .output_tensor("output", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>, target_size: [i64; 4]) -> Tensor<4> {
            let output = {
                let target_height = target_size[2] as usize;
                let target_width = target_size[3] as usize;
                burn::tensor::module::interpolate(
                    input,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            output
        }
        ");
    }

    #[test]
    fn test_resize_runtime_shape_linear() {
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            scales: None,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "new_dims".to_string(),
                input_index: 1,
            })),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("bilinear_resize")
            .input_tensor("img", 4, DType::F32)
            .input_shape("new_dims", 4)
            .output_tensor("resized_img", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, img: Tensor<4>, new_dims: [i64; 4]) -> Tensor<4> {
            let resized_img = {
                let target_height = new_dims[2] as usize;
                let target_width = new_dims[3] as usize;
                burn::tensor::module::interpolate(
                    img,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Linear {
                                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                            })
                                .into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            resized_img
        }
        ");
    }

    #[test]
    fn test_resize_runtime_shape_cubic() {
        let config = ResizeConfig {
            mode: ResizeMode::Cubic,
            scales: None,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "output_shape".to_string(),
                input_index: 1,
            })),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("cubic_interp")
            .input_tensor("source", 4, DType::F32)
            .input_shape("output_shape", 4)
            .output_tensor("dest", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, source: Tensor<4>, output_shape: [i64; 4]) -> Tensor<4> {
            let dest = {
                let target_height = output_shape[2] as usize;
                let target_width = output_shape[3] as usize;
                burn::tensor::module::interpolate(
                    source,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Cubic {
                                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                                a: -0.75,
                            })
                                .into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            dest
        }
        ");
    }

    // ==================== align_corners Test ====================

    #[test]
    fn test_resize_runtime_shape_align_corners() {
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            scales: None,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "target_size".to_string(),
                input_index: 1,
            })),
            coordinate_transformation_mode: CoordinateTransformMode::AlignCorners,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("resize_ac")
            .input_tensor("input", 4, DType::F32)
            .input_shape("target_size", 4)
            .output_tensor("output", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>, target_size: [i64; 4]) -> Tensor<4> {
            let output = {
                let target_height = target_size[2] as usize;
                let target_width = target_size[3] as usize;
                burn::tensor::module::interpolate(
                    input,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Linear {
                                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::AlignCorners,
                            })
                                .into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            output
        }
        ");
    }

    // ==================== Runtime Resize with Tensor Input Tests ====================

    #[test]
    fn test_resize_runtime_tensor_nearest() {
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            scales: None,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "size_tensor".to_string(),
                input_index: 1,
            })),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("resize_op")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("size_tensor", 1, DType::I64)
            .output_tensor("y", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, x: Tensor<4>, size_tensor: Tensor<1, Int>) -> Tensor<4> {
            let y = {
                let sizes_data = size_tensor.to_data().convert::<i64>();
                let sizes_array = sizes_data.as_slice::<i64>().unwrap();
                let target_height = sizes_array[2] as usize;
                let target_width = sizes_array[3] as usize;
                burn::tensor::module::interpolate(
                    x,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            y
        }
        ");
    }

    #[test]
    fn test_resize_runtime_tensor_linear() {
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            scales: None,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "dims_tensor".to_string(),
                input_index: 1,
            })),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("interp2d")
            .input_tensor("frame", 4, DType::F32)
            .input_tensor("dims_tensor", 1, DType::I64)
            .output_tensor("resampled_frame", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, frame: Tensor<4>, dims_tensor: Tensor<1, Int>) -> Tensor<4> {
            let resampled_frame = {
                let sizes_data = dims_tensor.to_data().convert::<i64>();
                let sizes_array = sizes_data.as_slice::<i64>().unwrap();
                let target_height = sizes_array[2] as usize;
                let target_width = sizes_array[3] as usize;
                burn::tensor::module::interpolate(
                    frame,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Linear {
                                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                            })
                                .into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            resampled_frame
        }
        ");
    }

    #[test]
    fn test_resize_runtime_tensor_cubic() {
        let config = ResizeConfig {
            mode: ResizeMode::Cubic,
            scales: None,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "target_dims".to_string(),
                input_index: 1,
            })),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("bicubic_op")
            .input_tensor("input_data", 4, DType::F32)
            .input_tensor("target_dims", 1, DType::I64)
            .output_tensor("output_data", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input_data: Tensor<4>, target_dims: Tensor<1, Int>) -> Tensor<4> {
            let output_data = {
                let sizes_data = target_dims.to_data().convert::<i64>();
                let sizes_array = sizes_data.as_slice::<i64>().unwrap();
                let target_height = sizes_array[2] as usize;
                let target_width = sizes_array[3] as usize;
                burn::tensor::module::interpolate(
                    input_data,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Cubic {
                                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                                a: -0.75,
                            })
                                .into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            output_data
        }
        ");
    }

    // ==================== Runtime Resize with Scales (Shape Input) Tests ====================

    #[test]
    fn test_resize_runtime_scales_shape_nearest() {
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            scales: Some(ResizeScales::Runtime(RuntimeInputRef {
                name: "scale_factors".to_string(),
                input_index: 1,
            })),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("scale_resize")
            .input_tensor("input", 4, DType::F32)
            .input_shape("scale_factors", 4)
            .output_tensor("output", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, input: Tensor<4>, scale_factors: [i64; 4]) -> Tensor<4> {
            let output = burn::tensor::module::interpolate(
                input,
                burn::tensor::ops::InterpolateOptions::new(
                        (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                    )
                    .with_scale_factor([scale_factors[2] as f32, scale_factors[3] as f32]),
            );
            output
        }
        ");
    }

    #[test]
    fn test_resize_runtime_scales_shape_linear() {
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            scales: Some(ResizeScales::Runtime(RuntimeInputRef {
                name: "scale_vals".to_string(),
                input_index: 1,
            })),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("bilinear_scale")
            .input_tensor("image", 4, DType::F32)
            .input_shape("scale_vals", 4)
            .output_tensor("scaled_image", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, image: Tensor<4>, scale_vals: [i64; 4]) -> Tensor<4> {
            let scaled_image = burn::tensor::module::interpolate(
                image,
                burn::tensor::ops::InterpolateOptions::new(
                        (burn::nn::interpolate::InterpolateMode::Linear {
                            coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                        })
                            .into(),
                    )
                    .with_scale_factor([scale_vals[2] as f32, scale_vals[3] as f32]),
            );
            scaled_image
        }
        ");
    }

    #[test]
    fn test_resize_runtime_scales_shape_cubic() {
        let config = ResizeConfig {
            mode: ResizeMode::Cubic,
            scales: Some(ResizeScales::Runtime(RuntimeInputRef {
                name: "cubic_scales".to_string(),
                input_index: 1,
            })),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("bicubic_scale")
            .input_tensor("features", 4, DType::F32)
            .input_shape("cubic_scales", 4)
            .output_tensor("upscaled", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, features: Tensor<4>, cubic_scales: [i64; 4]) -> Tensor<4> {
            let upscaled = burn::tensor::module::interpolate(
                features,
                burn::tensor::ops::InterpolateOptions::new(
                        (burn::nn::interpolate::InterpolateMode::Cubic {
                            coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                            a: -0.75,
                        })
                            .into(),
                    )
                    .with_scale_factor([cubic_scales[2] as f32, cubic_scales[3] as f32]),
            );
            upscaled
        }
        ");
    }

    // ==================== Runtime Resize with Scales (Tensor Input) Tests ====================

    #[test]
    fn test_resize_runtime_scales_tensor_axes_reordered() {
        // axes=[3, 2]: scales_tensor holds [width scale, height scale]
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            scales: Some(ResizeScales::Runtime(RuntimeInputRef {
                name: "scales_tensor".to_string(),
                input_index: 1,
            })),
            axes: Some(vec![3, 2]),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("nearest_scale_op")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("scales_tensor", 1, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, x: Tensor<4>, scales_tensor: Tensor<1>) -> Tensor<4> {
            let y = burn::tensor::module::interpolate(
                x,
                {
                    let scales_data = scales_tensor.to_data().convert::<f32>();
                    let scales_array = scales_data.as_slice::<f32>().unwrap();
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                        )
                        .with_scale_factor([scales_array[1] as f32, scales_array[0] as f32])
                },
            );
            y
        }
        ");
    }

    #[test]
    fn test_resize_runtime_sizes_tensor_single_axis() {
        // axes=[3]: only the width is resized, the height keeps its input size
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "sizes_tensor".to_string(),
                input_index: 1,
            })),
            axes: Some(vec![3]),
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("nearest_size_op")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("sizes_tensor", 1, DType::I64)
            .output_tensor("y", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, x: Tensor<4>, sizes_tensor: Tensor<1, Int>) -> Tensor<4> {
            let y = {
                let input_dims = x.dims();
                let sizes_data = sizes_tensor.to_data().convert::<i64>();
                let sizes_array = sizes_data.as_slice::<i64>().unwrap();
                let target_height = input_dims[2];
                let target_width = sizes_array[0] as usize;
                burn::tensor::module::interpolate(
                    x,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            y
        }
        ");
    }

    #[test]
    fn test_resize_runtime_sizes_keep_aspect_ratio_not_larger_axes() {
        // axes=[2, 3]: one scale, the min of sizes[i] / input_dims[axes[i]]
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "sizes_tensor".to_string(),
                input_index: 1,
            })),
            axes: Some(vec![2, 3]),
            keep_aspect_ratio_policy: KeepAspectRatioPolicy::NotLarger,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("aspect_op")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("sizes_tensor", 1, DType::I64)
            .output_tensor("y", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, x: Tensor<4>, sizes_tensor: Tensor<1, Int>) -> Tensor<4> {
            let y = {
                let [target_height, target_width] = {
                    let (input_dims, sizes_data) = (
                        x.dims(),
                        sizes_tensor.to_data().convert::<i64>(),
                    );
                    let sizes = sizes_data.as_slice::<i64>().unwrap();
                    let (num, den) = [
                        (sizes[0] as i128, input_dims[2] as i128),
                        (sizes[1] as i128, input_dims[3] as i128),
                    ]
                        .into_iter()
                        .reduce(|a, b| if a.0 * b.1 <= b.0 * a.1 { a } else { b })
                        .unwrap();
                    let resize = |size: usize| {
                        (2 * num * size as i128 + den).div_euclid(2 * den) as usize
                    };
                    [resize(input_dims[2]), resize(input_dims[3])]
                };
                burn::tensor::module::interpolate(
                    x,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            y
        }
        ");
    }

    #[test]
    fn test_resize_runtime_sizes_keep_aspect_ratio_not_smaller_all_axes() {
        // Without axes all four axes are listed, so batch and channel must stay unchanged
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "sizes".to_string(),
                input_index: 1,
            })),
            keep_aspect_ratio_policy: KeepAspectRatioPolicy::NotSmaller,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("aspect_op")
            .input_tensor("x", 4, DType::F32)
            .input_shape("sizes", 4)
            .output_tensor("y", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r#"
        pub fn forward(&self, x: Tensor<4>, sizes: [i64; 4]) -> Tensor<4> {
            let y = {
                let [target_height, target_width] = {
                    let (input_dims, sizes) = (x.dims(), sizes);
                    let (num, den) = [
                        (sizes[0] as i128, input_dims[0] as i128),
                        (sizes[1] as i128, input_dims[1] as i128),
                        (sizes[2] as i128, input_dims[2] as i128),
                        (sizes[3] as i128, input_dims[3] as i128),
                    ]
                        .into_iter()
                        .reduce(|a, b| if a.0 * b.1 >= b.0 * a.1 { a } else { b })
                        .unwrap();
                    let resize = |size: usize| {
                        (2 * num * size as i128 + den).div_euclid(2 * den) as usize
                    };
                    assert!(
                        resize(input_dims[0]) == input_dims[0],
                        "Resize: keep_aspect_ratio_policy would resize axis 0"
                    );
                    assert!(
                        resize(input_dims[1]) == input_dims[1],
                        "Resize: keep_aspect_ratio_policy would resize axis 1"
                    );
                    [resize(input_dims[2]), resize(input_dims[3])]
                };
                burn::tensor::module::interpolate(
                    x,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            y
        }
        "#);
    }

    #[test]
    fn test_resize_runtime_sizes_keep_aspect_ratio_single_axis() {
        // axes=[3]: the scale comes from the width alone and the unlisted height is kept
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: "sizes_tensor".to_string(),
                input_index: 1,
            })),
            axes: Some(vec![3]),
            keep_aspect_ratio_policy: KeepAspectRatioPolicy::NotSmaller,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("aspect_op")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("sizes_tensor", 1, DType::I64)
            .output_tensor("y", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, x: Tensor<4>, sizes_tensor: Tensor<1, Int>) -> Tensor<4> {
            let y = {
                let [target_height, target_width] = {
                    let (input_dims, sizes_data) = (
                        x.dims(),
                        sizes_tensor.to_data().convert::<i64>(),
                    );
                    let sizes = sizes_data.as_slice::<i64>().unwrap();
                    let (num, den) = [(sizes[0] as i128, input_dims[3] as i128)]
                        .into_iter()
                        .reduce(|a, b| if a.0 * b.1 >= b.0 * a.1 { a } else { b })
                        .unwrap();
                    let resize = |size: usize| {
                        (2 * num * size as i128 + den).div_euclid(2 * den) as usize
                    };
                    [input_dims[2], resize(input_dims[3])]
                };
                burn::tensor::module::interpolate(
                    x,
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                        )
                        .with_output_size([target_height, target_width]),
                )
            };
            y
        }
        ");
    }

    /// A runtime-sizes Resize with keep_aspect_ratio_policy whose data and sizes inputs
    /// have the given names.
    fn keep_aspect_ratio_node(
        data: &str,
        sizes: &str,
        sizes_is_shape: bool,
    ) -> onnx_ir::node::resize::ResizeNode {
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            sizes: Some(ResizeSizes::Runtime(RuntimeInputRef {
                name: sizes.to_string(),
                input_index: 1,
            })),
            axes: Some(vec![2, 3]),
            keep_aspect_ratio_policy: KeepAspectRatioPolicy::NotLarger,
            ..Default::default()
        };
        let builder = ResizeNodeBuilder::new("aspect_op").input_tensor(data, 4, DType::F32);
        let builder = if sizes_is_shape {
            builder.input_shape(sizes, 2)
        } else {
            builder.input_tensor(sizes, 1, DType::I64)
        };
        builder
            .output_tensor("y", 4, DType::F32)
            .config(config)
            .build()
    }

    #[test]
    fn keep_aspect_ratio_inputs_named_like_its_temporaries_are_accepted() {
        // Every temporary of the keep_aspect_ratio_policy path lives in the block computing
        // the target size, which ends before the data input is passed to interpolate
        for temporary in [
            "input_dims",
            "axes",
            "sizes",
            "sizes_data",
            "num",
            "den",
            "resize",
            "scale",
        ] {
            for sizes_is_shape in [false, true] {
                let as_data = keep_aspect_ratio_node(temporary, "size_values", sizes_is_shape);
                assert_eq!(
                    shadow_check_result(&as_data),
                    Ok(()),
                    "data input named {temporary}, shape sizes: {sizes_is_shape}"
                );
                let as_sizes = keep_aspect_ratio_node("x", temporary, sizes_is_shape);
                assert_eq!(
                    shadow_check_result(&as_sizes),
                    Ok(()),
                    "sizes input named {temporary}, shape sizes: {sizes_is_shape}"
                );
            }
        }
    }

    #[test]
    fn test_resize_runtime_scales_tensor_nearest() {
        let config = ResizeConfig {
            mode: ResizeMode::Nearest,
            coordinate_transformation_mode: CoordinateTransformMode::Asymmetric,
            nearest_mode: onnx_ir::node::resize::NearestMode::Floor,
            scales: Some(ResizeScales::Runtime(RuntimeInputRef {
                name: "scales_tensor".to_string(),
                input_index: 1,
            })),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("nearest_scale_op")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("scales_tensor", 1, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, x: Tensor<4>, scales_tensor: Tensor<1>) -> Tensor<4> {
            let y = burn::tensor::module::interpolate(
                x,
                {
                    let scales_data = scales_tensor.to_data().convert::<f32>();
                    let scales_array = scales_data.as_slice::<f32>().unwrap();
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Nearest).into(),
                        )
                        .with_scale_factor([scales_array[2] as f32, scales_array[3] as f32])
                },
            );
            y
        }
        ");
    }

    #[test]
    fn test_resize_runtime_scales_tensor_linear() {
        let config = ResizeConfig {
            mode: ResizeMode::Linear,
            scales: Some(ResizeScales::Runtime(RuntimeInputRef {
                name: "scale_input".to_string(),
                input_index: 1,
            })),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("bilinear_dynamic")
            .input_tensor("frame", 4, DType::F32)
            .input_tensor("scale_input", 1, DType::F32)
            .output_tensor("resized_frame", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, frame: Tensor<4>, scale_input: Tensor<1>) -> Tensor<4> {
            let resized_frame = burn::tensor::module::interpolate(
                frame,
                {
                    let scales_data = scale_input.to_data().convert::<f32>();
                    let scales_array = scales_data.as_slice::<f32>().unwrap();
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Linear {
                                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                            })
                                .into(),
                        )
                        .with_scale_factor([scales_array[2] as f32, scales_array[3] as f32])
                },
            );
            resized_frame
        }
        ");
    }

    #[test]
    fn test_resize_runtime_scales_tensor_cubic() {
        let config = ResizeConfig {
            mode: ResizeMode::Cubic,
            scales: Some(ResizeScales::Runtime(RuntimeInputRef {
                name: "cubic_scale_tensor".to_string(),
                input_index: 1,
            })),
            sizes: None,
            ..Default::default()
        };
        let node = ResizeNodeBuilder::new("bicubic_dynamic")
            .input_tensor("data", 4, DType::F32)
            .input_tensor("cubic_scale_tensor", 1, DType::F32)
            .output_tensor("result", 4, DType::F32)
            .config(config)
            .build();
        let code = codegen_forward_default(&node);
        assert_snapshot!(code, @r"
        pub fn forward(&self, data: Tensor<4>, cubic_scale_tensor: Tensor<1>) -> Tensor<4> {
            let result = burn::tensor::module::interpolate(
                data,
                {
                    let scales_data = cubic_scale_tensor.to_data().convert::<f32>();
                    let scales_array = scales_data.as_slice::<f32>().unwrap();
                    burn::tensor::ops::InterpolateOptions::new(
                            (burn::nn::interpolate::InterpolateMode::Cubic {
                                coordinate_transform: burn::tensor::ops::CoordinateTransformMode::HalfPixel,
                                a: -0.75,
                            })
                                .into(),
                        )
                        .with_scale_factor([scales_array[2] as f32, scales_array[3] as f32])
                },
            );
            result
        }
        ");
    }
}
