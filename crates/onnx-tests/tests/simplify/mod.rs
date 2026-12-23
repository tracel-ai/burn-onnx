// Tests that verify simplified and unsimplified models produce identical outputs
// but generate different code (proving simplification is effective).
//
// Each ONNX model here is purpose-built to exercise a specific simplification
// pattern. Both simplified and unsimplified codegen are tested to ensure they
// produce the same results, while insta snapshots verify the generated code
// actually differs and matches expected simplification output.

use crate::include_simplified_models;

include_simplified_models!(
    simplify_runtime_size,
    simplify_equal_shapes,
    simplify_range_name,
    simplify_partial_expand,
    simplify_equal_vector,
    simplify_multinomial,
    simplify_shape_folding,
    simplify_gather_on_shape,
    simplify_slice_on_shape,
    simplify_concat_shapes,
    simplify_reshape_from_shape,
    simplify_binary_ops_on_shape,
    simplify_cast_shape,
    simplify_where_on_shapes,
    simplify_expand_from_shape,
    simplify_constant_of_shape_opt,
    simplify_gather_shape_chain,
    simplify_permute_via_shape_gather,
    simplify_sdpa_coalesce,
    simplify_sdpa_prescale_alias,
    simplify_constant_fold,
    simplify_expand_shape_chain,
    simplify_squeeze_shape_dim,
    simplify_reshape_concat_shape,
    simplify_resize_sizes_from_shape,
    simplify_pool_output_dims,
    simplify_reshape_symbolic_dims,
    simplify_pad_from_constants,
    simplify_ones_times_minus_one,
    simplify_expand_minus_one_sizes,
    simplify_expand_constant_sizes,
    simplify_expand_runtime_sizes,
    simplify_ones_cumsum_positions
);

/// Extract the `forward` method body from generated source code.
///
/// Strips the surrounding struct/impl boilerplate and file-system-dependent paths
/// so snapshots are stable across machines and build directories.
#[cfg(test)]
fn extract_forward(source: &str) -> &str {
    // Find the forward method signature
    let start = source
        .find("pub fn forward(")
        .expect("no forward method found");
    // The forward method is the last item in the impl block, ended by closing braces
    &source[start..]
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Int, Tensor, TensorData};

    // -- Output equality tests --

    #[test]
    fn shape_folding() {
        let device = Default::default();
        let s = simplified::simplify_shape_folding::Model::new(&device);
        let u = unsimplified::simplify_shape_folding::Model::new(&device);
        let input = Tensor::<3>::ones([2, 3, 4], &device);
        assert_eq!(s.forward(input.clone()), u.forward(input));
    }

    #[test]
    fn gather_on_shape() {
        let device = Default::default();
        let s = simplified::simplify_gather_on_shape::Model::new(&device);
        let u = unsimplified::simplify_gather_on_shape::Model::new(&device);
        let input = Tensor::<3>::ones([2, 3, 4], &device);
        assert_eq!(s.forward(input.clone()), u.forward(input));
    }

    #[test]
    fn slice_on_shape() {
        let device = Default::default();
        let s = simplified::simplify_slice_on_shape::Model::new(&device);
        let u = unsimplified::simplify_slice_on_shape::Model::new(&device);
        let input = Tensor::<4>::ones([2, 3, 4, 5], &device);
        assert_eq!(s.forward(input.clone()), u.forward(input));
    }

    #[test]
    fn concat_shapes() {
        let device = Default::default();
        let s = simplified::simplify_concat_shapes::Model::new(&device);
        let u = unsimplified::simplify_concat_shapes::Model::new(&device);
        let x = Tensor::<2>::ones([2, 3], &device);
        let y = Tensor::<3>::ones([4, 5, 6], &device);
        assert_eq!(s.forward(x.clone(), y.clone()), u.forward(x, y));
    }

    #[test]
    fn reshape_from_shape() {
        let device = Default::default();
        let s = simplified::simplify_reshape_from_shape::Model::new(&device);
        let u = unsimplified::simplify_reshape_from_shape::Model::new(&device);
        let x =
            Tensor::<1>::from_floats([0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11.], &device);
        let shape_source = Tensor::<2>::zeros([3, 4], &device);
        assert_eq!(
            s.forward(x.clone(), shape_source.clone()).to_data(),
            u.forward(x, shape_source).to_data()
        );
    }

    #[test]
    fn binary_ops_on_shape() {
        let device = Default::default();
        let s = simplified::simplify_binary_ops_on_shape::Model::new(&device);
        let u = unsimplified::simplify_binary_ops_on_shape::Model::new(&device);
        let input = Tensor::<3>::ones([2, 3, 4], &device);
        assert_eq!(s.forward(input.clone()), u.forward(input));
    }

    #[test]
    fn cast_shape() {
        let device = Default::default();
        let s = simplified::simplify_cast_shape::Model::new(&device);
        let u = unsimplified::simplify_cast_shape::Model::new(&device);
        let input = Tensor::<3>::ones([2, 3, 4], &device);
        assert_eq!(
            s.forward(input.clone()).to_data(),
            u.forward(input).to_data()
        );
    }

    #[test]
    fn where_on_shapes() {
        let device = Default::default();
        let s = simplified::simplify_where_on_shapes::Model::new(&device);
        let u = unsimplified::simplify_where_on_shapes::Model::new(&device);
        let x = Tensor::<3>::ones([2, 3, 4], &device);
        let y = Tensor::<3>::ones([5, 6, 7], &device);
        assert_eq!(s.forward(true, x.clone(), y.clone()), u.forward(true, x, y));
    }

    #[test]
    fn expand_from_shape() {
        let device = Default::default();
        let s = simplified::simplify_expand_from_shape::Model::new(&device);
        let u = unsimplified::simplify_expand_from_shape::Model::new(&device);
        let x = Tensor::<3>::ones([1, 1, 4], &device);
        let shape_source = Tensor::<3>::ones([2, 3, 4], &device);
        assert_eq!(
            s.forward(x.clone(), shape_source.clone()).to_data(),
            u.forward(x, shape_source).to_data()
        );
    }

    #[test]
    fn pool_output_dims() {
        // Pooled heights from gen_models.py, in its order.
        let device = Default::default();
        let s = simplified::simplify_pool_output_dims::Model::new(&device);
        let u = unsimplified::simplify_pool_output_dims::Model::new(&device);
        let x = Tensor::<4>::ones([1, 3, 7, 7], &device);
        assert_eq!(s.forward(x.clone()), (3, 4, 2, 4, 3, 2));
        assert_eq!(u.forward(x), (3, 4, 2, 4, 3, 2));
    }

    #[test]
    fn gather_shape_chain() {
        let device = Default::default();
        let s = simplified::simplify_gather_shape_chain::Model::new(&device);
        let u = unsimplified::simplify_gather_shape_chain::Model::new(&device);
        let x = Tensor::<3>::ones([3, 1, 4], &device);
        let y = Tensor::<3>::ones([5, 6, 7], &device);
        assert_eq!(s.forward(x.clone(), y.clone()), u.forward(x, y));
    }

    #[test]
    fn permute_via_shape_gather() {
        let device = Default::default();
        let s = simplified::simplify_permute_via_shape_gather::Model::new(&device);
        let u = unsimplified::simplify_permute_via_shape_gather::Model::new(&device);
        let input = Tensor::<4>::ones([2, 3, 4, 5], &device);
        assert_eq!(
            s.forward(input.clone()).to_data(),
            u.forward(input).to_data()
        );
    }

    #[test]
    fn constant_of_shape_opt() {
        let device = Default::default();
        let s = simplified::simplify_constant_of_shape_opt::Model::new(&device);
        let u = unsimplified::simplify_constant_of_shape_opt::Model::new(&device);
        let input = Tensor::<2>::ones([2, 3], &device);
        assert_eq!(
            s.forward(input.clone()).to_data(),
            u.forward(input).to_data()
        );
    }

    #[test]
    fn sdpa_coalesce() {
        use burn::tensor::{Device, Tolerance};
        let device = Default::default();
        let s = simplified::simplify_sdpa_coalesce::Model::new(&device);
        let u = unsimplified::simplify_sdpa_coalesce::Model::new(&device);
        // Use distinct tensors to catch Q/K/V ordering bugs
        let q = Tensor::<4>::from_floats(
            [[
                [
                    [1.0, 2.0, 3.0, 4.0],
                    [5.0, 6.0, 7.0, 8.0],
                    [9.0, 10.0, 11.0, 12.0],
                ],
                [
                    [0.1, 0.2, 0.3, 0.4],
                    [0.5, 0.6, 0.7, 0.8],
                    [0.9, 1.0, 1.1, 1.2],
                ],
            ]],
            &device,
        );
        let k = Tensor::<4>::from_floats(
            [[
                [
                    [0.1, 0.3, 0.5, 0.7],
                    [0.2, 0.4, 0.6, 0.8],
                    [0.9, 1.1, 1.3, 1.5],
                ],
                [
                    [1.0, 1.2, 1.4, 1.6],
                    [1.1, 1.3, 1.5, 1.7],
                    [1.8, 2.0, 2.2, 2.4],
                ],
            ]],
            &device,
        );
        let v = Tensor::<4>::from_floats(
            [[
                [
                    [2.0, 0.5, 1.0, 3.0],
                    [1.5, 2.5, 0.5, 1.0],
                    [0.5, 1.5, 2.5, 0.5],
                ],
                [
                    [3.0, 1.0, 2.0, 0.5],
                    [2.5, 0.5, 1.5, 2.0],
                    [1.0, 3.0, 0.5, 1.5],
                ],
            ]],
            &device,
        );
        let s_out = s.forward(q.clone(), k.clone(), v.clone());
        let u_out = u.forward(q, k, v);
        s_out
            .to_data()
            .assert_approx_eq::<f32>(&u_out.to_data(), Tolerance::default());
    }

    /// Q is pre-scaled behind an Add(0) that only a later pass removes, so attention
    /// coalescing never sees the scale. The Attention node must not fall back to
    /// 1/sqrt(head_dim) on top of the retained pre-scale.
    ///
    /// Built with `from_file` rather than `new` because the result hinges on the value
    /// of a constant: `new` leaves non-scalar constants zeroed, which would make both
    /// models agree on garbage and pass vacuously.
    #[test]
    fn sdpa_prescale_alias() {
        use burn::tensor::Tolerance;
        let device = Default::default();
        let s = simplified::simplify_sdpa_prescale_alias::Model::from_file(
            concat!(
                env!("OUT_DIR"),
                "/model_simplified/simplify_sdpa_prescale_alias.bpk"
            ),
            &device,
        );
        let u = unsimplified::simplify_sdpa_prescale_alias::Model::from_file(
            concat!(
                env!("OUT_DIR"),
                "/model_unsimplified/simplify_sdpa_prescale_alias.bpk"
            ),
            &device,
        );
        let q = Tensor::<4>::from_floats([[[[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0.5, 1.0, 1.5, 2.0], [2.0, 1.5, 1.0, 0.5]]]], &device);
        let v = Tensor::<4>::from_floats([[[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]]], &device);
        let s_out = s.forward(q.clone(), k.clone(), v.clone());
        let u_out = u.forward(q, k, v);
        s_out
            .to_data()
            .assert_approx_eq::<f32>(&u_out.to_data(), Tolerance::default());
    }

    // -- Codegen snapshot tests --
    // Verify that simplification actually changes the generated code and
    // snapshot the simplified forward() method for regression tracking.
    //
    // Only models where simplification produces different codegen are tested here.
    // Models that exercise patterns not yet optimized (e.g., standalone Shape without
    // Gather/Slice, binary ops on shapes without constant folding) are covered by
    // the output equality tests above.

    fn assert_codegen_differs(simplified: &str, unsimplified: &str, model: &str) {
        let s = extract_forward(simplified);
        let u = extract_forward(unsimplified);
        assert_ne!(
            s, u,
            "simplified and unsimplified codegen should differ for {model}"
        );
    }

    #[test]
    fn codegen_gather_on_shape() {
        let s = simplified_source::simplify_gather_on_shape();
        let u = unsimplified_source::simplify_gather_on_shape();
        assert_codegen_differs(s, u, "gather_on_shape");
        insta::assert_snapshot!(extract_forward(u), @r"
        pub fn forward(&self, x: Tensor<3>) -> i64 {
                let shape1_out1: [i64; 3] = {
                    let axes = &x.dims()[0..3];
                    let mut output = [0i64; 3];
                    for i in 0..3 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let gather1_out1 = shape1_out1[1] as i64;
                gather1_out1
            }
        }
        ");
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<3>) -> i64 {
                let gather1_out1 = 3i64;
                gather1_out1
            }
        }
        ");
    }

    #[test]
    fn codegen_slice_on_shape() {
        let s = simplified_source::simplify_slice_on_shape();
        let u = unsimplified_source::simplify_slice_on_shape();
        assert_codegen_differs(s, u, "slice_on_shape");
        insta::assert_snapshot!(extract_forward(u), @r"
        pub fn forward(&self, x: Tensor<4>) -> [i64; 2] {
                let shape1_out1: [i64; 4] = {
                    let axes = &x.dims()[0..4];
                    let mut output = [0i64; 4];
                    for i in 0..4 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let slice1_out1: [i64; 2] = shape1_out1[1..3].try_into().unwrap();
                slice1_out1
            }
        }
        ");
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<4>) -> [i64; 2] {
                let slice1_out1: [i64; 2] = [3i64, 4i64];
                slice1_out1
            }
        }
        ");
    }

    #[test]
    fn codegen_gather_shape_chain() {
        let s = simplified_source::simplify_gather_shape_chain();
        let u = unsimplified_source::simplify_gather_shape_chain();
        assert_codegen_differs(s, u, "gather_shape_chain");
        insta::assert_snapshot!(extract_forward(u), @r"
        pub fn forward(&self, x: Tensor<3>, y: Tensor<3>) -> i64 {
                let shape1_out1: [i64; 3] = {
                    let axes = &x.dims()[0..3];
                    let mut output = [0i64; 3];
                    for i in 0..3 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let gather1_out1 = shape1_out1[1] as i64;
                let shape2_out1: [i64; 3] = {
                    let axes = &y.dims()[0..3];
                    let mut output = [0i64; 3];
                    for i in 0..3 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let actual_idx = if gather1_out1 < 0 {
                    (shape2_out1.len() as i64 + gather1_out1) as usize
                } else {
                    gather1_out1 as usize
                };
                let gather2_out1 = shape2_out1[actual_idx] as i64;
                gather2_out1
            }
        }
        ");
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<3>, y: Tensor<3>) -> i64 {
                let gather2_out1 = 6i64;
                gather2_out1
            }
        }
        ");
    }

    #[test]
    fn codegen_permute_via_shape_gather() {
        let s = simplified_source::simplify_permute_via_shape_gather();
        let u = unsimplified_source::simplify_permute_via_shape_gather();
        assert_codegen_differs(s, u, "permute_via_shape_gather");
        insta::assert_snapshot!(extract_forward(u), @r"
        pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
                let shape1_out1: [i64; 4] = {
                    let axes = &input.clone().dims()[0..4];
                    let mut output = [0i64; 4];
                    for i in 0..4 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let shape2_out1: [i64; 4] = {
                    let axes = &input.clone().dims()[0..4];
                    let mut output = [0i64; 4];
                    for i in 0..4 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let shape3_out1: [i64; 4] = {
                    let axes = &input.clone().dims()[0..4];
                    let mut output = [0i64; 4];
                    for i in 0..4 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let shape4_out1: [i64; 4] = {
                    let axes = &input.clone().dims()[0..4];
                    let mut output = [0i64; 4];
                    for i in 0..4 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let gather1_out1 = shape1_out1[0] as i64;
                let gather2_out1 = shape2_out1[1] as i64;
                let gather3_out1 = shape3_out1[3] as i64;
                let gather4_out1 = shape4_out1[2] as i64;
                let unsqueeze1_out1 = [gather1_out1 as i64];
                let unsqueeze2_out1 = [gather2_out1 as i64];
                let unsqueeze3_out1 = [gather3_out1 as i64];
                let unsqueeze4_out1 = [gather4_out1 as i64];
                let concat1_out1: [i64; 4usize] = [
                    &unsqueeze1_out1[..],
                    &unsqueeze2_out1[..],
                    &unsqueeze3_out1[..],
                    &unsqueeze4_out1[..],
                ]
                    .concat()
                    .try_into()
                    .unwrap();
                let reshape1_out1 = input
                    .reshape(burn::tensor::ZeroDimPlaceholders(concat1_out1));
                reshape1_out1
            }
        }
        ");
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
                let reshape1_out1 = input.permute([0, 1, 3, 2]);
                reshape1_out1
            }
        }
        ");
    }

    #[test]
    fn expand_shape_chain() {
        let device = Default::default();
        let s = simplified::simplify_expand_shape_chain::Model::from_file(
            concat!(
                env!("OUT_DIR"),
                "/model_simplified/simplify_expand_shape_chain.bpk"
            ),
            &device,
        );
        let u = unsimplified::simplify_expand_shape_chain::Model::from_file(
            concat!(
                env!("OUT_DIR"),
                "/model_unsimplified/simplify_expand_shape_chain.bpk"
            ),
            &device,
        );
        let x = Tensor::<2>::from_floats([[1.0], [2.0]], &device);
        let y = Tensor::<2>::zeros([2, 3], &device);
        let expected = burn::tensor::TensorData::from([[1.0f32, 1.0, 1.0], [2.0, 2.0, 2.0]]);
        s.forward(x.clone(), y.clone())
            .into_data()
            .assert_eq(&expected, true);
        u.forward(x, y).into_data().assert_eq(&expected, true);
    }

    #[test]
    fn squeeze_shape_dim() {
        let device = Default::default();
        let s = simplified::simplify_squeeze_shape_dim::Model::from_file(
            concat!(
                env!("OUT_DIR"),
                "/model_simplified/simplify_squeeze_shape_dim.bpk"
            ),
            &device,
        );
        let u = unsimplified::simplify_squeeze_shape_dim::Model::from_file(
            concat!(
                env!("OUT_DIR"),
                "/model_unsimplified/simplify_squeeze_shape_dim.bpk"
            ),
            &device,
        );
        let x = Tensor::<1, burn::tensor::Int>::from_data(
            burn::tensor::TensorData::from([10i64, 20]),
            (&device, burn::tensor::DType::I64),
        );
        let y = Tensor::<2>::zeros([2, 3], &device);
        let expected = burn::tensor::TensorData::from([13i64, 23]);
        s.forward(x.clone(), y.clone())
            .into_data()
            .assert_eq(&expected, true);
        u.forward(x, y).into_data().assert_eq(&expected, true);
    }

    #[test]
    fn constant_fold() {
        let device = Default::default();
        let s = simplified::simplify_constant_fold::Model::new(&device);
        let u = unsimplified::simplify_constant_fold::Model::new(&device);
        let input = Tensor::<3>::ones([2, 3, 4], &device);
        assert_eq!(s.forward(input.clone()), u.forward(input));
    }

    #[test]
    fn codegen_constant_fold() {
        let s = simplified_source::simplify_constant_fold();
        let u = unsimplified_source::simplify_constant_fold();
        assert_codegen_differs(s, u, "constant_fold");
        insta::assert_snapshot!(extract_forward(u), @r"
        pub fn forward(&self, x: Tensor<3>) -> i64 {
                let shape1_out1: [i64; 3] = {
                    let axes = &x.clone().dims()[0..3];
                    let mut output = [0i64; 3];
                    for i in 0..3 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let shape2_out1: [i64; 3] = {
                    let axes = &x.dims()[0..3];
                    let mut output = [0i64; 3];
                    for i in 0..3 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let gather1_out1 = shape1_out1[1] as i64;
                let gather2_out1 = shape2_out1[2] as i64;
                let mul1_out1 = gather1_out1 * gather2_out1;
                mul1_out1
            }
        }
        ");
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<3>) -> i64 {
                let mul1_out1 = 12i64;
                mul1_out1
            }
        }
        ");
    }

    #[test]
    fn reshape_concat_shape() {
        let device = Default::default();
        // `Model::default()` loads constants from the bpk; `new` would zero them.
        let s = simplified::simplify_reshape_concat_shape::Model::default();
        let u = unsimplified::simplify_reshape_concat_shape::Model::default();
        let input = Tensor::<3>::from_floats(
            [
                [[0., 1., 2., 3.], [4., 5., 6., 7.], [8., 9., 10., 11.]],
                [
                    [12., 13., 14., 15.],
                    [16., 17., 18., 19.],
                    [20., 21., 22., 23.],
                ],
            ],
            &device,
        );
        let out = s.forward(input.clone());
        assert_eq!(out.dims(), [2, 12]);
        assert_eq!(out.to_data(), u.forward(input).to_data());
    }

    #[test]
    fn codegen_reshape_concat_shape() {
        let s = simplified_source::simplify_reshape_concat_shape();
        let u = unsimplified_source::simplify_reshape_concat_shape();
        assert_codegen_differs(s, u, "reshape_concat_shape");
        // The Concat folds to a constant only during simplification; the Reshape
        // must still lift it so no unused `concat1_out1` binding is emitted.
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<3>) -> Tensor<2> {
                let reshape1_out1 = x.reshape(burn::tensor::ZeroDimPlaceholders([2, -1]));
                reshape1_out1
            }
        }
        ");
    }

    #[test]
    fn resize_sizes_from_shape() {
        let device = Default::default();
        let s = simplified::simplify_resize_sizes_from_shape::Model::default();
        let u = unsimplified::simplify_resize_sizes_from_shape::Model::default();
        let input = Tensor::<4>::from_floats(
            [[
                [
                    [0., 1., 2., 3.],
                    [4., 5., 6., 7.],
                    [8., 9., 10., 11.],
                    [12., 13., 14., 15.],
                ],
                [
                    [16., 17., 18., 19.],
                    [20., 21., 22., 23.],
                    [24., 25., 26., 27.],
                    [28., 29., 30., 31.],
                ],
                [
                    [32., 33., 34., 35.],
                    [36., 37., 38., 39.],
                    [40., 41., 42., 43.],
                    [44., 45., 46., 47.],
                ],
            ]],
            &device,
        );
        let out = s.forward(input.clone());
        assert_eq!(out.dims(), [1, 3, 8, 8]);
        assert_eq!(out.to_data(), u.forward(input).to_data());
    }

    #[test]
    fn codegen_pool_output_dims() {
        let s = simplified_source::simplify_pool_output_dims();
        let u = unsimplified_source::simplify_pool_output_dims();
        assert_codegen_differs(s, u, "pool_output_dims");
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<4>) -> (i64, i64, i64, i64, i64, i64) {
                let gather1_out1 = 3i64;
                let gather2_out1 = 4i64;
                let gather3_out1 = 2i64;
                let gather4_out1 = 4i64;
                let gather5_out1 = 3i64;
                let gather6_out1 = 2i64;
                (
                    gather1_out1,
                    gather2_out1,
                    gather3_out1,
                    gather4_out1,
                    gather5_out1,
                    gather6_out1,
                )
            }
        }
        ");
    }

    #[test]
    fn codegen_resize_sizes_from_shape() {
        let s = simplified_source::simplify_resize_sizes_from_shape();
        let u = unsimplified_source::simplify_resize_sizes_from_shape();
        assert_codegen_differs(s, u, "resize_sizes_from_shape");
        // The folded sizes are Shape-typed; Resize must read their value into a
        // static config instead of referencing the lifted (nameless) input.
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
                let resize1_out1 = self.resize1.forward(x);
                resize1_out1
            }
        }
        ");
    }

    #[test]
    fn codegen_sdpa_coalesce() {
        let s = simplified_source::simplify_sdpa_coalesce();
        let u = unsimplified_source::simplify_sdpa_coalesce();
        assert_codegen_differs(s, u, "sdpa_coalesce");
        insta::assert_snapshot!(extract_forward(u), @r"
        pub fn forward(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<4> {
                let transpose1_out1 = k.permute([0, 1, 3, 2]);
                let matmul1_out1 = q.matmul(transpose1_out1);
                let constant1_out1 = self.constant1.val();
                let div1_out1 = matmul1_out1
                    .div((constant1_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
                let softmax1_out1 = burn::tensor::activation::softmax(div1_out1, 3);
                let matmul2_out1 = softmax1_out1.matmul(v);
                matmul2_out1
            }
        }
        ");
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<4> {
                let (matmul2_out1,) = {
                    let q = q;
                    let k = k;
                    let v = v;
                    let matmul2_out1 = burn::tensor::module::attention(
                        q,
                        k,
                        v,
                        None,
                        None,
                        None,
                        burn::tensor::ops::AttentionModuleOptions {
                            scale: Some(0.5f64),
                            softcap: None,
                            is_causal: false,
                            ..Default::default()
                        },
                    );
                    (matmul2_out1,)
                };
                matmul2_out1
            }
        }
        ");
    }

    #[test]
    fn codegen_sdpa_prescale_alias() {
        let s = simplified_source::simplify_sdpa_prescale_alias();
        let u = unsimplified_source::simplify_sdpa_prescale_alias();
        assert_codegen_differs(s, u, "sdpa_prescale_alias");
        // The retained Q pre-scale must be paired with an explicit unit scale
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<4> {
                let constant1_out1 = self.constant1.val();
                let mul1_out1 = q
                    .mul((constant1_out1).unsqueeze_dims(&[0isize, 1isize, 2isize]));
                let (matmul2_out1,) = {
                    let q = mul1_out1;
                    let k = k;
                    let v = v;
                    let matmul2_out1 = burn::tensor::module::attention(
                        q,
                        k,
                        v,
                        None,
                        None,
                        None,
                        burn::tensor::ops::AttentionModuleOptions {
                            scale: Some(1f64),
                            softcap: None,
                            is_causal: false,
                            ..Default::default()
                        },
                    );
                    (matmul2_out1,)
                };
                matmul2_out1
            }
        }
        ");
    }

    #[test]
    fn codegen_expand_shape_chain() {
        let s = simplified_source::simplify_expand_shape_chain();
        let u = unsimplified_source::simplify_expand_shape_chain();
        assert_codegen_differs(s, u, "expand_shape_chain");
        // The folded Concat stays a Shape array, and with Shape(target) folded the whole
        // -1 fixup runs on host arrays
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<2>, y: Tensor<2>) -> Tensor<2> {
                let concat1_out1: [i64; 2] = [1i64, 3i64];
                let constantofshape1_out1: [i64; 2] = [1i64, 1i64];
                let mul1_out1: [i64; 2] = [-1i64, -1i64];
                let equal1_out1 = {
                    let __lhs = concat1_out1;
                    let __rhs = mul1_out1;
                    core::array::from_fn::<
                        i64,
                        2usize,
                        _,
                    >(|__i| if __lhs[__i] == __rhs[__i] { 1i64 } else { 0i64 })
                };
                let where1_out1 = {
                    let mut result = concat1_out1;
                    for (i, (cond_item, x_item)) in equal1_out1
                        .iter()
                        .zip(constantofshape1_out1.iter())
                        .enumerate()
                    {
                        if *cond_item != 0 {
                            result[i] = *x_item;
                        }
                    }
                    result
                };
                let expand1_out1 = {
                    let onnx_shape: [i64; 2usize] = where1_out1;
                    let input_dims = x.dims();
                    let mut shape = onnx_shape;
                    #[allow(clippy::needless_range_loop)]
                    for i in 0..2usize {
                        let dim_offset = i;
                        if shape[dim_offset] == 1 && input_dims[i] > 1 {
                            shape[dim_offset] = input_dims[i] as i64;
                        }
                    }
                    x.expand(shape)
                };
                expand1_out1
            }
        }
        ");
    }

    #[test]
    fn reshape_symbolic_dims() {
        let device = Default::default();
        // `Model::default()` loads constants from the bpk; `new` would zero them.
        let s = simplified::simplify_reshape_symbolic_dims::Model::default();
        let u = unsimplified::simplify_reshape_symbolic_dims::Model::default();
        let input = Tensor::<1, Int>::arange(0..30, &device)
            .float()
            .reshape([1, 2, 3, 5]);
        let out = s.forward(input.clone());
        // Relative-position shift of each [3, 5] block, from ReferenceEvaluator
        let expected = TensorData::from([[
            [
                [2f32, 3., 4., 0., 5.],
                [6., 7., 8., 9., 0.],
                [10., 11., 12., 13., 14.],
            ],
            [
                [17., 18., 19., 0., 20.],
                [21., 22., 23., 24., 0.],
                [25., 26., 27., 28., 29.],
            ],
        ]]);
        out.to_data().assert_eq(&expected, false);
        assert_eq!(out.to_data(), u.forward(input).to_data());
    }

    #[test]
    fn pad_from_constants() {
        let device = Default::default();
        // `Model::default()` loads constants from the bpk; `new` would zero them.
        let s = simplified::simplify_pad_from_constants::Model::default();
        let u = unsimplified::simplify_pad_from_constants::Model::default();
        let input = Tensor::<3>::from_floats(
            [[[0., 1., 2.], [3., 4., 5.], [6., 7., 8.], [9., 10., 11.]]],
            &device,
        );
        let out = s.forward(input.clone());
        // F.pad(x, (0, 1)), from ReferenceEvaluator
        let expected = TensorData::from([[
            [0f32, 1., 2., 0.],
            [3., 4., 5., 0.],
            [6., 7., 8., 0.],
            [9., 10., 11., 0.],
        ]]);
        out.to_data().assert_eq(&expected, false);
        assert_eq!(out.to_data(), u.forward(input).to_data());
    }

    #[test]
    fn codegen_pad_from_constants() {
        let s = simplified_source::simplify_pad_from_constants();
        let u = unsimplified_source::simplify_pad_from_constants();
        assert_codegen_differs(s, u, "pad_from_constants");
        // The pads chain folds to a constant, so Pad takes static amounts with no readback
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
                let pad1_out1 = x
                    .pad(
                        [(0usize, 0usize), (0usize, 0usize), (0usize, 1usize)],
                        burn::tensor::ops::PadMode::Constant(0f32),
                    );
                pad1_out1
            }
        }
        ");
    }

    #[test]
    fn ones_times_minus_one() {
        let device = Default::default();
        // `Model::default()` loads constants from the bpk; `new` would zero them.
        let s = simplified::simplify_ones_times_minus_one::Model::default();
        let u = unsimplified::simplify_ones_times_minus_one::Model::default();
        let input = Tensor::<1, Int>::from_data(
            TensorData::from([2i64, -1, 5]),
            (&device, burn::tensor::DType::I64),
        );
        let out = s.forward(input.clone());
        out.to_data()
            .assert_eq(&TensorData::from([2i64, 1, 5]), false);
        assert_eq!(out.to_data(), u.forward(input).to_data());
    }

    #[test]
    fn expand_minus_one_sizes() {
        let device = Default::default();
        // `Model::default()` loads constants from the bpk; `new` would zero them.
        let s = simplified::simplify_expand_minus_one_sizes::Model::default();
        let u = unsimplified::simplify_expand_minus_one_sizes::Model::default();
        let x = Tensor::<3>::from_floats([[[0.], [1.], [2.], [3.]]], &device);
        let y = Tensor::<3>::zeros([2, 4, 3], &device);
        let out = s.forward(x.clone(), y.clone());
        // x.expand(2, -1, 3), from ReferenceEvaluator
        let row = [[0f32, 0., 0.], [1., 1., 1.], [2., 2., 2.], [3., 3., 3.]];
        out.to_data()
            .assert_eq(&TensorData::from([row, row]), false);
        assert_eq!(out.to_data(), u.forward(x, y).to_data());
    }

    #[test]
    fn expand_constant_sizes() {
        let device = Default::default();
        // `Model::default()` loads constants from the bpk; `new` would zero them.
        let s = simplified::simplify_expand_constant_sizes::Model::default();
        let u = unsimplified::simplify_expand_constant_sizes::Model::default();
        let x = Tensor::<3>::from_floats([[[1., 2., 3.]]], &device);
        let out = s.forward(x.clone());
        out.to_data()
            .assert_eq(&TensorData::from([[[1f32, 2., 3.]], [[1., 2., 3.]]]), false);
        assert_eq!(out.to_data(), u.forward(x).to_data());
    }

    #[test]
    fn codegen_expand_constant_sizes() {
        let s = simplified_source::simplify_expand_constant_sizes();
        let u = unsimplified_source::simplify_expand_constant_sizes();
        assert_codegen_differs(s, u, "expand_constant_sizes");
        // The target shape is constant, so it must not be read back from the device
        let forward = extract_forward(s);
        assert!(!forward.contains("to_data"), "{forward}");
        assert!(!forward.contains("mask_where"), "{forward}");
    }

    #[test]
    fn expand_runtime_sizes() {
        let device = Default::default();
        let s = simplified::simplify_expand_runtime_sizes::Model::default();
        let u = unsimplified::simplify_expand_runtime_sizes::Model::default();
        let x = Tensor::<3>::from_floats([[[1., 2., 3.]]], &device);
        for (sizes, dims) in [([2, -1, -1], [2, 1, 3]), ([-1, 4, 3], [1, 4, 3])] {
            let sizes = Tensor::<1, Int>::from_ints(sizes, &device);
            let out = s.forward(x.clone(), sizes.clone());
            assert_eq!(out.dims(), dims);
            assert_eq!(out.to_data(), u.forward(x.clone(), sizes).to_data());
        }
    }

    #[test]
    fn codegen_expand_minus_one_sizes() {
        let s = simplified_source::simplify_expand_minus_one_sizes();
        let u = unsimplified_source::simplify_expand_minus_one_sizes();
        assert_codegen_differs(s, u, "expand_minus_one_sizes");
        // Shape(sizes) folds to [3], so the -1 fixup runs on host arrays with no readback
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<3>, y: Tensor<3>) -> Tensor<3> {
                let shape1_out1: [i64; 3] = {
                    let axes = &y.dims()[0..3];
                    let mut output = [0i64; 3];
                    for i in 0..3 {
                        output[i] = axes[i] as i64;
                    }
                    output
                };
                let gather1_out1 = shape1_out1[0] as i64;
                let gather2_out1 = shape1_out1[2] as i64;
                let unsqueeze1_out1 = [gather1_out1 as i64];
                let constant4_out1: [i64; 1] = [-1i64];
                let unsqueeze2_out1 = [gather2_out1 as i64];
                let concat1_out1: [i64; 3usize] = [
                    &unsqueeze1_out1[..],
                    &constant4_out1[..],
                    &unsqueeze2_out1[..],
                ]
                    .concat()
                    .try_into()
                    .unwrap();
                let reshape1_out1 = concat1_out1;
                let constantofshape1_out1: [i64; 3] = [1i64, 1i64, 1i64];
                let mul1_out1: [i64; 3] = [-1i64, -1i64, -1i64];
                let equal1_out1 = {
                    let __lhs = reshape1_out1;
                    let __rhs = mul1_out1;
                    core::array::from_fn::<
                        i64,
                        3usize,
                        _,
                    >(|__i| if __lhs[__i] == __rhs[__i] { 1i64 } else { 0i64 })
                };
                let where1_out1 = {
                    let mut result = reshape1_out1;
                    for (i, (cond_item, x_item)) in equal1_out1
                        .iter()
                        .zip(constantofshape1_out1.iter())
                        .enumerate()
                    {
                        if *cond_item != 0 {
                            result[i] = *x_item;
                        }
                    }
                    result
                };
                let expand1_out1 = {
                    let onnx_shape: [i64; 3usize] = where1_out1;
                    let input_dims = x.dims();
                    let mut shape = onnx_shape;
                    #[allow(clippy::needless_range_loop)]
                    for i in 0..3usize {
                        let dim_offset = i;
                        if shape[dim_offset] == 1 && input_dims[i] > 1 {
                            shape[dim_offset] = input_dims[i] as i64;
                        }
                    }
                    x.expand(shape)
                };
                expand1_out1
            }
        }
        ");
    }

    #[test]
    fn ones_cumsum_positions() {
        let device = Default::default();
        // `Model::default()` loads constants from the bpk; `new` would zero them.
        let s = simplified::simplify_ones_cumsum_positions::Model::default();
        let u = unsimplified::simplify_ones_cumsum_positions::Model::default();
        let x = Tensor::<2>::zeros([2, 8], &device);
        let out = s.forward(x.clone());
        // x + [1, 2, ..., 8], from ReferenceEvaluator
        let row = [1f32, 2., 3., 4., 5., 6., 7., 8.];
        out.to_data()
            .assert_eq(&TensorData::from([row, row]), false);
        assert_eq!(out.to_data(), u.forward(x).to_data());
    }

    #[test]
    fn codegen_squeeze_shape_dim() {
        let s = simplified_source::simplify_squeeze_shape_dim();
        let u = unsimplified_source::simplify_squeeze_shape_dim();
        assert_codegen_differs(s, u, "squeeze_shape_dim");
        // The folded Squeeze stays a native scalar, not a rank-0 tensor param
        insta::assert_snapshot!(extract_forward(s), @r"
        pub fn forward(&self, x: Tensor<1, Int>, y: Tensor<2>) -> Tensor<1, Int> {
                let squeeze1_out1 = 3i64;
                let add1_out1 = x.add_scalar(squeeze1_out1);
                add1_out1
            }
        }
        ");
    }
}

#[test]
fn folded_equal_keeps_tensor_mask() {
    let device = Default::default();
    let model = simplified::simplify_equal_vector::Model::from_file(
        concat!(
            env!("OUT_DIR"),
            "/model_simplified/simplify_equal_vector.bpk"
        ),
        &device,
    );
    let output = model.forward(
        burn::tensor::Tensor::<1>::from_data([1., 2., 3.], &device),
        burn::tensor::Tensor::<1>::from_data([4., 5., 6.], &device),
    );
    assert_eq!(output.to_data().to_vec::<f32>().unwrap(), [1., 2., 3.]);
}

#[test]
fn partial_expand_is_not_removed() {
    use burn::tensor::{Int, Tensor};
    let device = Default::default();
    let model = simplified::simplify_partial_expand::Model::from_file(
        concat!(
            env!("OUT_DIR"),
            "/model_simplified/simplify_partial_expand.bpk"
        ),
        &device,
    );
    let output = model.forward(
        Tensor::<2>::from_data([[1f32, 2., 3.]], &device),
        Tensor::<1, Int>::from_ints([4, 3], &device),
    );
    assert_eq!(output.dims(), [4, 3]);
    assert_eq!(
        output.into_data().to_vec::<f32>().unwrap(),
        [1., 2., 3., 1., 2., 3., 1., 2., 3., 1., 2., 3.]
    );
}

#[test]
fn size_uses_runtime_dimensions() {
    use burn::tensor::{DType, Tensor};
    let device = Default::default();
    let model = simplified::simplify_runtime_size::Model::from_file(
        concat!(
            env!("OUT_DIR"),
            "/model_simplified/simplify_runtime_size.bpk"
        ),
        &device,
    );
    for rows in [2, 4] {
        let (count, matches) = model.forward(Tensor::<2>::ones([rows, 3], (&device, DType::F32)));
        assert_eq!(count, (rows * 3) as i64);
        assert_eq!(matches, rows == 2);
    }
}

#[test]
fn folded_shape_comparisons_keep_shape_storage() {
    use burn::tensor::{DType, Tensor};
    let device = Default::default();
    let model = simplified::simplify_equal_shapes::Model::from_file(
        concat!(
            env!("OUT_DIR"),
            "/model_simplified/simplify_equal_shapes.bpk"
        ),
        &device,
    );
    let (same, different) = model.forward(
        Tensor::<2>::ones([2, 3], (&device, DType::F32)),
        Tensor::<2>::ones([4, 3], (&device, DType::F32)),
    );
    assert_eq!(same, [1i64]);
    assert_eq!(
        different.into_data().try_into_vec::<bool>().unwrap(),
        [false]
    );
}

#[test]
fn range_runtime_limit_named_start() {
    use burn::tensor::{DType, Int, Tensor};
    let device = Default::default();
    let model = simplified::simplify_range_name::Model::from_file(
        concat!(env!("OUT_DIR"), "/model_simplified/simplify_range_name.bpk"),
        &device,
    );
    let out = model.forward(Tensor::<1, Int>::from_data([4i64], (&device, DType::I64)));
    assert_eq!(out.into_data().try_into_vec::<i64>().unwrap(), [0, 1, 2, 3]);
}

#[test]
fn multinomial_draws_remain_independent() {
    let device = Default::default();
    let model = simplified::simplify_multinomial::Model::from_file(
        concat!(
            env!("OUT_DIR"),
            "/model_simplified/simplify_multinomial.bpk"
        ),
        &device,
    );
    let samples = model
        .forward(burn::tensor::Tensor::<2>::from_data([[0f32, 0.]], &device))
        .into_data()
        .to_vec::<i32>()
        .unwrap();
    assert!(
        samples.contains(&1),
        "independent binary draws must not become twice one draw"
    );
}
