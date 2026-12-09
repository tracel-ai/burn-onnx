use crate::include_models;
include_models!(
    reverse_sequence_time_major,
    reverse_sequence_batch_major,
    reverse_sequence_names
);

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{DType, Int, Tensor, TensorData};

    #[test]
    fn reverse_sequence_time_major_test() {
        let device = Default::default();
        let model = reverse_sequence_time_major::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/reverse_sequence_time_major.bpk"),
            &device,
        );

        let input = Tensor::<1, Int>::arange(0..12, (&device, DType::I64)).reshape([4, 3]);
        let lens =
            Tensor::<1, Int>::from_data(TensorData::from([4i64, 2, 1]), (&device, DType::I64));
        let output = model.forward(input, lens);

        let expected = TensorData::from([[9i64, 4, 2], [6, 1, 5], [3, 7, 8], [0, 10, 11]]);
        output.to_data().assert_eq(&expected, true);
    }

    /// The graph inputs are named `lens` and `dims`, like temporaries of the generated code.
    #[test]
    fn reverse_sequence_names_test() {
        let device = Default::default();
        let model = reverse_sequence_names::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/reverse_sequence_names.bpk"),
            &device,
        );

        let input = Tensor::<1, Int>::arange(0..12, (&device, DType::I64)).reshape([4, 3]);
        let lens =
            Tensor::<1, Int>::from_data(TensorData::from([4i64, 2, 1]), (&device, DType::I64));
        let output = model.forward(input, lens);

        let expected = TensorData::from([[9i64, 4, 2], [6, 1, 5], [3, 7, 8], [0, 10, 11]]);
        output.to_data().assert_eq(&expected, true);
    }

    #[test]
    fn reverse_sequence_batch_major_test() {
        let device = Default::default();
        let model = reverse_sequence_batch_major::Model::from_file(
            concat!(env!("OUT_DIR"), "/model/reverse_sequence_batch_major.bpk"),
            &device,
        );

        let input = Tensor::<1, Int>::arange(0..16, (&device, DType::I64))
            .float()
            .cast(DType::F32)
            .reshape([2, 4, 2]);
        let lens = Tensor::<1, Int>::from_data(TensorData::from([3i64, 4]), (&device, DType::I64));
        let output = model.forward(input, lens);

        let expected = TensorData::from([
            [[4.0f32, 5.0], [2.0, 3.0], [0.0, 1.0], [6.0, 7.0]],
            [[14.0, 15.0], [12.0, 13.0], [10.0, 11.0], [8.0, 9.0]],
        ]);
        output.to_data().assert_eq(&expected, true);
    }
}
