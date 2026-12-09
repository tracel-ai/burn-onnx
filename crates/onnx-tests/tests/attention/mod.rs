// Import the shared macro
use crate::include_models;
include_models!(
    attention_lengths_nativecausal,
    attention_lengths_shape,
    attention_lengths_plain,
    attention_lengths_plain3d,
    attention_lengths_causal,
    attention_lengths_qk,
    attention_optional_native,
    attention_optional_qk,
    attention_4d,
    attention_3d,
    attention_attn_mask_bool,
    attention_attn_mask_int,
    attention_attn_mask_float,
    attention_softcap,
    attention_cache,
    attention_custom_scale,
    attention_is_causal,
    attention_qk_output_0,
    attention_qk_output_1,
    attention_qk_output_2,
    attention_qk_output_3,
    attention_gqa_causal,
    attention_kv_cache_causal,
    attention_padding_mask_causal,
    attention_softcap_bias,
    attention_rank1_mask,
    attention_softmax_precision,
    attention_local_window_past,
    attention_bidirectional_window,
    attention_window_qk_output,
    attention_window_lengths,
    attention_softmax_precision_downcast,
    attention_softmax_precision_downcast_no_mask,
    attention_mask_named_positions
);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Bool, Device, Int, Tensor, TensorData, Tolerance};

    #[test]
    fn external_cache_shape_lengths() {
        let device = Default::default();
        let model = attention_lengths_shape::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_lengths_shape.bpk"),
            &device,
        );
        let q = Tensor::<4>::from_data(
            TensorData::new(
                (0..8)
                    .map(|i| i as f32 / 10.)
                    .collect::<alloc::vec::Vec<_>>(),
                [1, 2, 2, 2],
            ),
            (&device, burn::tensor::DType::F32),
        );
        let k = Tensor::<4>::from_data(
            TensorData::new(
                (0..8)
                    .map(|i| i as f32 / 10.)
                    .collect::<alloc::vec::Vec<_>>(),
                [1, 1, 4, 2],
            ),
            (&device, burn::tensor::DType::F32),
        );
        let v = Tensor::<4>::from_data(
            TensorData::new(
                (0..8)
                    .map(|i| i as f32 / 5.)
                    .collect::<alloc::vec::Vec<_>>(),
                [1, 1, 4, 2],
            ),
            (&device, burn::tensor::DType::F32),
        );
        let expected = TensorData::from([[
            [[0.60707068f32, 0.80707067], [0.63530535, 0.83530533]],
            [[0.66334939, 0.86334932], [0.69105482, 0.89105475]],
        ]]);
        model
            .forward(q, k, v)
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::absolute(1e-5));
    }

    #[test]
    fn external_cache_lengths() {
        let device = Default::default();
        let nativecausal = attention_lengths_nativecausal::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_lengths_nativecausal.bpk"),
            &device,
        );
        let plain3d = attention_lengths_plain3d::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_lengths_plain3d.bpk"),
            &device,
        );
        let plain = attention_lengths_plain::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_lengths_plain.bpk"),
            &device,
        );
        let causal = attention_lengths_causal::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_lengths_causal.bpk"),
            &device,
        );
        let custom = attention_lengths_qk::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_lengths_qk.bpk"),
            &device,
        );
        let q = Tensor::<4>::from_data(
            TensorData::new(
                (0..16)
                    .map(|i| i as f32 / 10.)
                    .collect::<alloc::vec::Vec<_>>(),
                [2, 2, 2, 2],
            ),
            (&device, burn::tensor::DType::F32),
        );
        let k = Tensor::<4>::from_data(
            TensorData::new(
                (0..16)
                    .map(|i| i as f32 / 10.)
                    .collect::<alloc::vec::Vec<_>>(),
                [2, 1, 4, 2],
            ),
            (&device, burn::tensor::DType::F32),
        );
        let v = Tensor::<4>::from_data(
            TensorData::new(
                (0..16)
                    .map(|i| i as f32 / 5.)
                    .collect::<alloc::vec::Vec<_>>(),
                [2, 1, 4, 2],
            ),
            (&device, burn::tensor::DType::F32),
        );
        let mask = Tensor::<4, Bool>::from_bool(
            TensorData::new(
                alloc::vec![
                    true, true, false, true, true, true, false, false, false, true, false, true
                ],
                [2, 1, 2, 3],
            ),
            &device,
        );
        for (lengths, expected) in [
            (
                [3i64, 2],
                [
                    // Unmasked attention
                    TensorData::from([
                        [
                            [[0.40377113f32, 0.60377115], [0.41884053, 0.61884052]],
                            [[0.43384984, 0.63384986], [0.44875193, 0.64875191]],
                        ],
                        [
                            [[1.8239266, 2.0239265], [1.8294821, 2.0294821]],
                            [[1.8349917, 2.0349915], [1.8404469, 2.0404468]],
                        ],
                    ]),
                    // Masked causal attention
                    TensorData::from([
                        [
                            [[0.20141418f32, 0.40141419], [0.41884053, 0.61884052]],
                            [[0.21271077, 0.41271079], [0.44875193, 0.64875191]],
                        ],
                        [[[0.0, 0.0], [1.6, 1.8]], [[0.0, 0.0], [1.6, 1.8]]],
                    ]),
                    // Attention with qk output
                    TensorData::from([
                        [
                            [[0.20141418f32, 0.40141419], [0.41884053, 0.61884052]],
                            [[0.21271077, 0.41271079], [0.44875193, 0.64875191]],
                        ],
                        [[[0.0, 0.0], [1.6, 1.8]], [[0.0, 0.0], [1.6, 1.8]]],
                    ]),
                    // Qk probabilities
                    TensorData::from([
                        [
                            [
                                [0.49646452f32, 0.50353545, 0.0, 0.0],
                                [0.31006017, 0.33277848, 0.35716137, 0.0],
                            ],
                            [
                                [0.46822309, 0.53177691, 0.0, 0.0],
                                [0.27425548, 0.32960927, 0.39613524, 0.0],
                            ],
                        ],
                        [
                            [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                            [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                        ],
                    ]),
                    // Unmasked causal attention
                    TensorData::from([
                        [
                            [[0.20141418f32, 0.40141419], [0.41884053, 0.61884052]],
                            [[0.21271077, 0.41271079], [0.44875193, 0.64875191]],
                        ],
                        [
                            [[1.6, 1.8], [1.8294821, 2.0294821]],
                            [[1.6, 1.8], [1.8404469, 2.0404468]],
                        ],
                    ]),
                ],
            ),
            (
                [0i64, 2],
                [
                    // Unmasked attention
                    TensorData::from([
                        [[[0.0f32, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
                        [
                            [[1.8239266, 2.0239265], [1.8294821, 2.0294821]],
                            [[1.8349917, 2.0349915], [1.8404469, 2.0404468]],
                        ],
                    ]),
                    // Masked causal attention
                    TensorData::from([
                        [[[0.0f32, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
                        [[[0.0, 0.0], [1.6, 1.8]], [[0.0, 0.0], [1.6, 1.8]]],
                    ]),
                    // Attention with qk output
                    TensorData::from([
                        [[[0.0f32, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
                        [[[0.0, 0.0], [1.6, 1.8]], [[0.0, 0.0], [1.6, 1.8]]],
                    ]),
                    // Qk probabilities
                    TensorData::from([
                        [
                            [[0.0f32, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                        ],
                        [
                            [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                            [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                        ],
                    ]),
                    // Unmasked causal attention
                    TensorData::from([
                        [[[0.0f32, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]],
                        [
                            [[1.6, 1.8], [1.8294821, 2.0294821]],
                            [[1.6, 1.8], [1.8404469, 2.0404468]],
                        ],
                    ]),
                ],
            ),
        ] {
            let lengths = Tensor::<1, Int>::from_data(
                TensorData::from(lengths),
                (&device, burn::tensor::DType::I64),
            );
            let e = nativecausal.forward(q.clone(), k.clone(), v.clone(), lengths.clone());
            let a = plain.forward(q.clone(), k.clone(), v.clone(), lengths.clone());
            let a3d = plain3d.forward(
                q.clone().permute([0, 2, 1, 3]).reshape([2, 2, 4]),
                k.clone().permute([0, 2, 1, 3]).reshape([2, 4, 2]),
                v.clone().permute([0, 2, 1, 3]).reshape([2, 4, 2]),
                lengths.clone(),
            );
            let a3d = a3d.reshape([2, 2, 2, 2]).permute([0, 2, 1, 3]);
            a3d.to_data()
                .assert_approx_eq::<f32>(&a.to_data(), Tolerance::absolute(1e-5));
            let b = causal.forward(
                q.clone(),
                k.clone(),
                v.clone(),
                lengths.clone(),
                mask.clone(),
            );
            let (c, d) = custom.forward(q.clone(), k.clone(), v.clone(), lengths, mask.clone());
            for (actual, expected) in [a, b, c, d, e].into_iter().zip(expected) {
                actual
                    .to_data()
                    .assert_approx_eq::<f32>(&expected, Tolerance::absolute(1e-5));
            }
        }
    }

    #[test]
    fn omitted_past_and_present_slots() {
        let device = Default::default();
        let native = attention_optional_native::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_optional_native.bpk"),
            &device,
        );
        let intermediate = attention_optional_qk::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_optional_qk.bpk"),
            &device,
        );
        let q = Tensor::<4>::from_floats([[[[1., 0.], [0., 1.]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0., 1.], [1., 0.]]]], &device);
        let v = Tensor::<4>::from_floats([[[[0.25, 0.5], [0.3, 0.6]]]], &device);
        let y = native.forward(q.clone(), k.clone(), v.clone());
        let (y_qk, qk) = intermediate.forward(q, k, v);
        for (actual, bytes) in [
            (y, &include_bytes!("attention_optional_native_y.bin")[..]),
            (y_qk, &include_bytes!("attention_optional_qk_y.bin")[..]),
            (qk, &include_bytes!("attention_optional_qk_qk.bin")[..]),
        ] {
            let expected = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<alloc::vec::Vec<_>>();
            actual.to_data().assert_approx_eq::<f32>(
                &TensorData::new(expected, [1, 1, 2, 2]),
                Tolerance::absolute(1e-6),
            );
        }
    }

    #[test]
    fn simple_4d() {
        let device = Default::default();
        let model: attention_4d::Model = attention_4d::Model::new(&device);

        let q = Tensor::<4>::from_floats([[[[1.0, 0.0], [0.0, 1.0]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0.0, 1.0], [1.0, 0.0]]]], &device);
        let v = Tensor::<4>::from_floats([[[[0.25, 0.5], [0.3, 0.6]]]], &device);

        let output = model.forward(q, k, v);
        let expected = TensorData::from([[[[0.283488f32, 0.566976], [0.266511, 0.533023]]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn simple_3d() {
        let device = Default::default();
        let model: attention_3d::Model = attention_3d::Model::new(&device);

        let q = Tensor::<3>::from_floats([[[1.0, 0.0], [0.0, 1.0]]], &device);
        let k = Tensor::<3>::from_floats([[[0.0, 1.0], [1.0, 0.0]]], &device);
        let v = Tensor::<3>::from_floats([[[0.25, 0.5], [0.3, 0.6]]], &device);

        let output = model.forward(q, k, v);
        let expected = TensorData::from([[[0.283488f32, 0.566976], [0.266511, 0.533023]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn attn_mask_bool() {
        let device = Default::default();
        let model: attention_attn_mask_bool::Model = attention_attn_mask_bool::Model::new(&device);

        let q = Tensor::<4>::from_floats([[[[1.0, 0.0], [0.0, 1.0]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0.0, 1.0], [1.0, 0.0]]]], &device);
        let v = Tensor::<4>::from_floats([[[[0.25, 0.5], [0.3, 0.6]]]], &device);
        let attn_mask =
            Tensor::<2, Bool>::from_bool(TensorData::from([[true, false], [false, true]]), &device);

        let output = model.forward(q, k, v, attn_mask);
        let expected = TensorData::from([[[[0.25f32, 0.5], [0.3, 0.6]]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn attn_mask_int() {
        let device = Default::default();
        let model: attention_attn_mask_int::Model = attention_attn_mask_int::Model::new(&device);

        let q = Tensor::<4>::from_floats([[[[1.0, 0.0], [0.0, 1.0]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0.0, 1.0], [1.0, 0.0]]]], &device);
        let v = Tensor::<4>::from_floats([[[[0.25, 0.5], [0.3, 0.6]]]], &device);
        let attn_mask = Tensor::<2, Int>::from_ints([[2, 0], [0, 3]], &device);

        let output = model.forward(q, k, v, attn_mask);
        let expected = TensorData::from([[[[0.260768f32, 0.521536], [0.295414, 0.590828]]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn attn_mask_float() {
        let device = Default::default();
        let model: attention_attn_mask_float::Model =
            attention_attn_mask_float::Model::new(&device);

        let q = Tensor::<4>::from_floats([[[[1.0, 0.0], [0.0, 1.0]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0.0, 1.0], [1.0, 0.0]]]], &device);
        let v = Tensor::<4>::from_floats([[[[0.25, 0.5], [0.3, 0.6]]]], &device);
        let attn_mask = Tensor::<2>::from_floats([[2.0, 0.0], [0.0, 3.0]], &device);

        let output = model.forward(q, k, v, attn_mask);
        let expected = TensorData::from([[[[0.260768f32, 0.521536], [0.295414, 0.590828]]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn softcap() {
        let device = Default::default();
        let model: attention_softcap::Model = attention_softcap::Model::new(&device);

        let q = Tensor::<4>::from_floats([[[[1.0, 0.0], [0.0, 1.0]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0.0, 1.0], [1.0, 0.0]]]], &device);
        let v = Tensor::<4>::from_floats([[[[0.25, 0.5], [0.3, 0.6]]]], &device);

        let output = model.forward(q, k, v);
        let expected = TensorData::from([[[[0.283176f32, 0.566352], [0.266823, 0.533647]]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[allow(clippy::type_complexity)]
    fn cached_attn_inputs() -> (
        Tensor<4>,
        Tensor<4>,
        Tensor<4>,
        Tensor<2, Bool>,
        Tensor<4>,
        Tensor<4>,
    ) {
        let device = &Default::default();
        let q = Tensor::<4>::from_floats([[[[1.0, 0.0], [0.0, 1.0]]]], device);
        let k = Tensor::<4>::from_floats([[[[1.0, 0.0]]]], device);
        let v = Tensor::<4>::from_floats([[[[0.3, 0.6]]]], device);
        let attn_mask =
            Tensor::<2, Bool>::from_bool(TensorData::from([[true, true], [true, true]]), device);
        let past_k = Tensor::<4>::from_floats([[[[0.0, 1.0]]]], device);
        let past_v = Tensor::<4>::from_floats([[[[0.25, 0.5]]]], device);

        (q, k, v, attn_mask, past_k, past_v)
    }

    #[test]
    fn cache() {
        let device = Default::default();
        let model: attention_cache::Model = attention_cache::Model::new(&device);

        let (q, k, v, attn_mask, past_k, past_v) = cached_attn_inputs();

        let (output, present_k, present_v) = model.forward(q, k, v, attn_mask, past_k, past_v);
        let expected = TensorData::from([[[[0.283488f32, 0.566976], [0.266511, 0.533023]]]]);
        let expected_k = TensorData::from([[[[0.0, 1.0], [1.0, 0.0]]]]);
        let expected_v = TensorData::from([[[[0.25, 0.5], [0.3, 0.6]]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
        present_k
            .to_data()
            .assert_approx_eq::<f32>(&expected_k, Tolerance::default());
        present_v
            .to_data()
            .assert_approx_eq::<f32>(&expected_v, Tolerance::default());
    }

    #[test]
    fn custom_scale() {
        let device = Default::default();
        let model: attention_custom_scale::Model = attention_custom_scale::Model::new(&device);

        let q = Tensor::<4>::from_floats([[[[1.0, 0.0], [0.0, 1.0]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0.0, 1.0], [1.0, 0.0]]]], &device);
        let v = Tensor::<4>::from_floats([[[[0.25, 0.5], [0.3, 0.6]]]], &device);

        let output = model.forward(q, k, v);
        let expected = TensorData::from([[[[0.294039f32, 0.588079], [0.255960, 0.511920]]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn is_causal() {
        let device = Default::default();
        let model: attention_is_causal::Model = attention_is_causal::Model::new(&device);

        let q = Tensor::<4>::from_floats([[[[1.0, 0.0], [0.0, 1.0]]]], &device);
        let k = Tensor::<4>::from_floats([[[[0.0, 1.0], [1.0, 0.0]]]], &device);
        let v = Tensor::<4>::from_floats([[[[0.25, 0.5], [0.3, 0.6]]]], &device);

        let output = model.forward(q, k, v);
        let expected = TensorData::from([[[[0.25f32, 0.5], [0.266511, 0.533023]]]]);

        output
            .to_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[test]
    fn qk_matmul_output_0() {
        let device = Default::default();
        let model: attention_qk_output_0::Model = attention_qk_output_0::Model::new(&device);

        let (q, k, v, attn_mask, past_k, past_v) = cached_attn_inputs();

        let (_, _, _, qk_output) = model.forward(q, k, v, attn_mask, past_k, past_v);
        #[allow(clippy::approx_constant)]
        let expected_qk = TensorData::from([[[[0.0f32, 0.707106], [0.707106, 0.0]]]]);

        qk_output
            .to_data()
            .assert_approx_eq::<f32>(&expected_qk, Tolerance::default());
    }

    #[test]
    fn qk_matmul_output_1() {
        let device = Default::default();
        let model: attention_qk_output_1::Model = attention_qk_output_1::Model::new(&device);

        let (q, k, v, attn_mask, past_k, past_v) = cached_attn_inputs();

        let (_, _, _, qk_output) = model.forward(q, k, v, attn_mask, past_k, past_v);
        // Mode 1 is the product after the softcap, before the mask.
        let expected_qk = TensorData::from([[[[0.0f32, 0.67904], [0.67904, 0.0]]]]);

        qk_output
            .to_data()
            .assert_approx_eq::<f32>(&expected_qk, Tolerance::default());
    }

    #[test]
    fn qk_matmul_output_2() {
        let device = Default::default();
        let model: attention_qk_output_2::Model = attention_qk_output_2::Model::new(&device);

        let (q, k, v, attn_mask, past_k, past_v) = cached_attn_inputs();

        let (_, _, _, qk_output) = model.forward(q, k, v, attn_mask, past_k, past_v);
        #[allow(clippy::approx_constant)]
        let expected_qk = TensorData::from([[[[0.0f32, 0.67904], [0.67904, 0.0]]]]);

        qk_output
            .to_data()
            .assert_approx_eq::<f32>(&expected_qk, Tolerance::default());
    }

    #[test]
    fn qk_matmul_output_3() {
        let device = Default::default();
        let model: attention_qk_output_3::Model = attention_qk_output_3::Model::new(&device);

        let (q, k, v, attn_mask, past_k, past_v) = cached_attn_inputs();

        let (_, _, _, qk_output) = model.forward(q, k, v, attn_mask, past_k, past_v);
        #[allow(clippy::approx_constant)]
        let expected_qk = TensorData::from([[[[0.336474f32, 0.663525], [0.663525, 0.336474]]]]);

        qk_output
            .to_data()
            .assert_approx_eq::<f32>(&expected_qk, Tolerance::default());
    }

    #[test]
    fn attention_gqa_causal() {
        let device = Default::default();
        let model = attention_gqa_causal::Model::new(&device);
        let seq = |shape: [usize; 4], scale: f32| {
            let n = shape.iter().product::<usize>() as i64;
            Tensor::<1, burn::tensor::Int>::arange(0..n, &device)
                .float()
                .reshape(shape)
                .mul_scalar(scale)
                .remainder_scalar(1.7)
                .sub_scalar(0.8)
        };
        let mask = Tensor::<2>::from_floats([[0.0, -0.5, 0.3], [0.2, 0.0, -1.0]], &device);

        let y = model.forward(
            seq([1, 4, 2, 4], 0.37),
            seq([1, 2, 3, 4], 0.23),
            seq([1, 2, 3, 4], 0.41),
            mask,
        );

        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[
                [
                    [-0.8f32, -0.39, 0.02, 0.43],
                    [-0.091_481, -0.415_921, -0.005_921, 0.404_078],
                ],
                [
                    [-0.8, -0.39, 0.02, 0.43],
                    [-0.102_567, -0.415_516, -0.005_516, 0.404_484],
                ],
                [
                    [0.72, -0.57, -0.16, 0.25],
                    [0.700_911, -0.589_089, -0.179_089, 0.230_911],
                ],
                [
                    [0.72, -0.57, -0.16, 0.25],
                    [0.685_064, -0.604_937, -0.194_936, 0.215_064],
                ],
            ]]),
            burn::tensor::Tolerance::absolute(1e-4),
        );
    }

    fn seq<const D: usize>(shape: [usize; D], scale: f32) -> Tensor<D> {
        let device = Default::default();
        let n = shape.iter().product::<usize>() as i64;
        Tensor::<1, Int>::arange(0..n, &device)
            .float()
            .reshape(shape)
            .mul_scalar(scale)
            .remainder_scalar(1.7)
            .sub_scalar(0.8)
    }

    #[test]
    fn attention_kv_cache_causal() {
        // A decode step: the causal mask is offset by the two cached keys, so the
        // single new query sees all three.
        let device = Default::default();
        let model = attention_kv_cache_causal::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/attention_kv_cache_causal.bpk"),
            &device,
        );
        let k = seq([1, 2, 1, 4], 0.23);
        let v = seq([1, 2, 1, 4], 0.41);
        let past_k = seq([1, 2, 2, 4], 0.29);
        let past_v = seq([1, 2, 2, 4], 0.53);
        let expected_k = Tensor::cat(alloc::vec![past_k.clone(), k.clone()], 2).into_data();
        let expected_v = Tensor::cat(alloc::vec![past_v.clone(), v.clone()], 2).into_data();

        let (y, present_k, present_v) =
            model.forward(seq([1, 2, 1, 4], 0.37), k, v, past_k, past_v);

        // ONNX caches are concatenated before the attention call, rather than
        // being passed to Burn's fixed-capacity/paged cache interface.
        assert_eq!(present_k.dims(), [1, 2, 3, 4]);
        assert_eq!(present_v.dims(), [1, 2, 3, 4]);
        present_k.into_data().assert_eq(&expected_k, true);
        present_v.into_data().assert_eq(&expected_v, true);
        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[
                [[-0.72138f32, -0.23987, 0.241639, 0.404923]],
                [[0.447403, -0.204451, -0.27166, 0.218809]],
            ]]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn attention_padding_mask_causal() {
        // A [batch, 1, 1, keys] padding mask broadcast against a non-square causal
        // mask. The second batch hides every key, so its rows are zeros.
        let device = Default::default();
        let model = attention_padding_mask_causal::Model::new(&device);
        let mask = Tensor::<4, Bool>::from_data(
            TensorData::from([[[[true, true, false]]], [[[false, false, false]]]]),
            &device,
        );

        let y = model.forward(
            seq([2, 2, 2, 4], 0.37),
            seq([2, 2, 3, 4], 0.23),
            seq([2, 2, 3, 4], 0.41),
            mask,
        );

        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([
                [
                    [
                        [-0.8f32, -0.39, 0.02, 0.43],
                        [-0.010_162, -0.418_897, -0.008_897, 0.401_103],
                    ],
                    [
                        [0.72, -0.57, -0.16, 0.25],
                        [0.693_164, -0.596_837, -0.186_837, 0.223_164],
                    ],
                ],
                [[[0.0; 4], [0.0; 4]], [[0.0; 4], [0.0; 4]]],
            ]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn attention_softcap_bias() {
        // The softcap is applied before the additive mask.
        let device = Default::default();
        let model = attention_softcap_bias::Model::new(&device);
        let mask = Tensor::<2>::from_floats([[0.0, 3.0, -2.0], [2.5, 0.0, 1.0]], &device);

        let y = model.forward(
            seq([1, 1, 2, 4], 1.37),
            seq([1, 1, 3, 4], 1.23),
            seq([1, 1, 3, 4], 0.41),
            mask,
        );

        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[[
                [0.699_025f32, -0.445_199, -0.035_199, 0.374_801],
                [-0.461_619, -0.412_644, -0.002_644, 0.407_356],
            ]]]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn attention_rank1_mask() {
        // A rank-1 mask broadcasts over batch, heads and queries.
        let device = Default::default();
        let model = attention_rank1_mask::Model::new(&device);
        let mask =
            Tensor::<1, Bool>::from_data(TensorData::from([true, true, false, true]), &device);

        let y = model.forward(
            seq([1, 2, 3, 4], 0.37),
            seq([1, 2, 4, 4], 0.23),
            seq([1, 2, 4, 4], 0.41),
            mask,
        );

        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[
                [
                    [0.030_692f32, -0.447_541, -0.037_541, 0.372_459],
                    [0.213_355, -0.465_152, -0.055_152, 0.354_848],
                    [0.375_411, -0.483_038, -0.073_038, 0.336_962],
                ],
                [
                    [0.553_65, 0.112_287, -0.326_35, 0.083_65],
                    [0.581_356, -0.247_258, -0.298_644, 0.111_357],
                    [0.582_057, -0.229_302, -0.297_942, 0.112_058],
                ],
            ]]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn attention_softmax_precision() {
        // softmax_precision=DOUBLE with the post-softmax scores exposed and no KV
        // cache. The first query hides every key, so its rows are zeros.
        let device = Default::default();
        let model = attention_softmax_precision::Model::new(&device);
        let mask = Tensor::<2, Bool>::from_data(
            TensorData::from([[false, false, false], [true, false, true]]),
            &device,
        );

        let (y, qk) = model.forward(
            seq([1, 2, 2, 4], 1.37),
            seq([1, 2, 3, 4], 1.23),
            seq([1, 2, 3, 4], 0.41),
            mask,
        );

        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[
                [[0.0f32; 4], [-0.035_153, -0.448_09, -0.038_09, 0.371_91]],
                [[0.0; 4], [0.664_801, -0.625_199, -0.215_199, 0.194_802]],
            ]]),
            Tolerance::absolute(1e-4),
        );
        qk.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[
                [[0.0f32; 3], [0.515_92, 0.0, 0.484_08]],
                [[0.0; 3], [0.540_014, 0.0, 0.459_986]],
            ]]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn attention_local_window_past() {
        // A causal window of two preceding keys, offset by four cached keys.
        let device = Default::default();
        let model = attention_local_window_past::Model::new(&device);

        let (y, present_k, _) = model.forward(
            seq([1, 2, 3, 4], 0.37),
            seq([1, 2, 2, 4], 0.23),
            seq([1, 2, 2, 4], 0.41),
            seq([1, 2, 4, 4], 0.29),
            seq([1, 2, 4, 4], 0.53),
        );

        assert_eq!(present_k.dims(), [1, 2, 6, 4]);
        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[
                [
                    [-0.118_701f32, -0.240_91, -0.221_749, 0.264_118],
                    [0.146_717, -0.516_03, -0.065_989, 0.384_052],
                    [0.143_529, -0.424_519, -0.014_519, 0.395_481],
                ],
                [
                    [0.425_99, -0.373_598, -0.273_945, 0.226_087],
                    [0.655_424, -0.601_002, -0.157_427, 0.286_147],
                    [0.742_054, -0.547_947, -0.137_947, 0.272_053],
                ],
            ]]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn attention_bidirectional_window() {
        // One key to the left and two to the right, combined with a float mask.
        let device = Default::default();
        let model = attention_bidirectional_window::Model::new(&device);

        let y = model.forward(
            seq([1, 1, 5, 4], 0.37),
            seq([1, 1, 5, 4], 0.23),
            seq([1, 1, 5, 4], 0.41),
            seq([5, 5], 0.61),
        );

        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[[
                [0.497_04f32, -0.474_321, -0.064_321, 0.345_679],
                [0.220_316, -0.482_147, -0.072_147, 0.337_853],
                [0.778_31, -0.511_69, -0.101_69, 0.308_31],
                [0.698_688, -0.591_312, -0.181_312, 0.228_688],
                [0.691_626, -0.598_374, -0.188_374, 0.221_626],
            ]]]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn attention_window_qk_output() {
        // A causal window of one preceding key on the path that exposes the
        // post-softmax scores.
        let device = Default::default();
        let model = attention_window_qk_output::Model::new(&device);

        let (y, qk) = model.forward(
            seq([1, 2, 4, 4], 0.37),
            seq([1, 2, 4, 4], 0.23),
            seq([1, 2, 4, 4], 0.41),
        );

        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[
                [
                    [-0.8f32, -0.39, 0.02, 0.43],
                    [-0.010_162, -0.418_897, -0.008_897, 0.401_103],
                    [0.813_84, -0.476_16, -0.066_16, 0.343_84],
                    [0.747_065, -0.542_935, -0.132_935, 0.277_065],
                ],
                [
                    [0.66, -0.63, -0.22, 0.19],
                    [0.622_053, -0.667_947, -0.257_947, 0.152_054],
                    [0.564_427, -0.725_573, -0.315_574, 0.094_427],
                    [0.519_297, -0.184_129, -0.360_703, 0.049_297],
                ],
            ]]),
            Tolerance::absolute(1e-4),
        );
        qk.to_data().assert_approx_eq::<f32>(
            &TensorData::from([[
                [
                    [1.0f32, 0.0, 0.0, 0.0],
                    [0.518_392, 0.481_608, 0.0, 0.0],
                    [0.0, 0.563_997, 0.436_003, 0.0],
                    [0.0, 0.0, 0.451_082, 0.548_918],
                ],
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.367_56, 0.632_44, 0.0, 0.0],
                    [0.0, 0.407_116, 0.592_884, 0.0],
                    [0.0, 0.0, 0.654_957, 0.345_043],
                ],
            ]]),
            Tolerance::absolute(1e-4),
        );
    }

    #[test]
    fn attention_window_lengths() {
        // A causal window of one preceding key over an external cache: the window
        // is offset by nonpad_kv_seqlen - q_len, which differs per batch.
        let device = Default::default();
        let model = attention_window_lengths::Model::new(&device);
        let lengths = Tensor::<1, Int>::from_data(
            TensorData::from([3i64, 5]),
            (&device, burn::tensor::DType::I64),
        );

        let y = model.forward(
            seq([2, 2, 2, 4], 0.37),
            seq([2, 2, 5, 4], 0.23),
            seq([2, 2, 5, 4], 0.41),
            seq([1, 5], 0.61),
            lengths,
        );

        y.to_data().assert_approx_eq::<f32>(
            &TensorData::from([
                [
                    [
                        [0.085_134f32, -0.422_383, -0.012_383, 0.397_617],
                        [0.800_278, -0.489_722, -0.079_723, 0.330_277],
                    ],
                    [
                        [0.566_386, -0.723_614, -0.313_614, 0.096_386],
                        [0.491_695, 0.570_318, -0.388_305, 0.021_695],
                    ],
                ],
                [
                    [
                        [0.167_39, 0.577_39, -0.712_61, -0.302_61],
                        [0.082_917, 0.492_917, 0.253_571, -0.387_083],
                    ],
                    [
                        [-0.129_269, 0.280_731, 0.690_731, -0.599_267],
                        [-0.2264, 0.1836, 0.5936, -0.6964],
                    ],
                ],
            ]),
            Tolerance::absolute(1e-4),
        );
    }

    /// Q, K and V of the downcast and `positions` models. The last query's scores are
    /// far below the float16 range.
    fn small_qkv(device: &burn::tensor::Device) -> (Tensor<4>, Tensor<4>, Tensor<4>) {
        (
            Tensor::from_floats([[[[0.01, 0.0], [0.0, 0.01], [-1000.0, -1000.0]]]], device),
            Tensor::from_floats([[[[300.0, 300.0], [400.0, 200.0]]]], device),
            Tensor::from_floats([[[[1.0, 2.0], [3.0, 5.0]]]], device),
        )
    }

    #[test]
    fn attention_softmax_precision_downcast() {
        // The cast to float16 turns a finite mask row (first query) and finite scores
        // (last query) into -inf. Such rows are zeros, not NaN.
        let device = Default::default();
        let model = attention_softmax_precision_downcast::Model::new(&device);
        let (q, k, v) = small_qkv(&device);
        let mask = Tensor::<2>::from_floats([[-1e9, -1e9], [0.0, 0.5], [0.0, 0.0]], &device);

        model
            .forward(q, k, v, mask)
            .to_data()
            .assert_approx_eq::<f32>(
                &TensorData::from([[[[0.0f32, 0.0], [1.897_217, 3.345_947], [0.0, 0.0]]]]),
                Tolerance::absolute(5e-3),
            );
    }

    #[test]
    fn attention_softmax_precision_downcast_no_mask() {
        let device = Default::default();
        let model = attention_softmax_precision_downcast_no_mask::Model::new(&device);
        let (q, k, v) = small_qkv(&device);

        model.forward(q, k, v).to_data().assert_approx_eq::<f32>(
            &TensorData::from([[[
                [2.340_088f32, 4.010_254],
                [1.660_889, 2.991_455],
                [0.0, 0.0],
            ]]]),
            Tolerance::absolute(5e-3),
        );
    }

    #[test]
    fn attention_mask_named_positions() {
        // The mask has the name of a temporary in the generated code.
        let device = Default::default();
        let model = attention_mask_named_positions::Model::new(&device);
        let (q, k, v) = small_qkv(&device);
        let mask = Tensor::<2, Bool>::from_data(
            TensorData::from([[true, true], [true, true], [false, true]]),
            &device,
        );

        model
            .forward(q, k, v, mask)
            .to_data()
            .assert_approx_eq::<f32>(
                &TensorData::from([[[[1.0f32, 2.0], [1.660_477, 2.990_716], [3.0, 5.0]]]]),
                Tolerance::absolute(1e-4),
            );
    }
}
