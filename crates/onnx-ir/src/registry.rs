//! Processor registry for ONNX node types.
//!
//! This module provides a centralized registry that maps ONNX node types
//! to their corresponding processor implementations.

use crate::ir::{Node, NodeType, RawNode};
use crate::processor::{InputPreferences, NodeSpec, OutputPreferences, ProcessError};
use std::collections::HashMap;

/// Trait for registry-specific processor methods (without associated Config type).
///
/// This trait is object-safe and used only for storing processors in the registry.
pub trait ProcessorMethods: Send + Sync {
    fn spec(&self) -> NodeSpec;
    fn input_preferences(
        &self,
        node: &RawNode,
        opset: usize,
    ) -> Result<Option<InputPreferences>, ProcessError>;
    fn native_shape_inputs(&self) -> &'static [usize];
    fn lift_constants(&self, node: &mut RawNode, opset: usize) -> Result<(), ProcessError>;
    fn infer_types(
        &self,
        node: &mut RawNode,
        opset: usize,
        output_preferences: &OutputPreferences,
    ) -> Result<(), ProcessError>;
    /// Whether common-subexpression elimination may merge this processor.
    fn is_deterministic(&self) -> bool;
    fn is_noop(&self, node: &RawNode) -> bool;
    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError>;
}

/// Blanket implementation: all NodeProcessor types implement ProcessorMethods
impl<T: crate::processor::NodeProcessor> ProcessorMethods for T {
    fn spec(&self) -> NodeSpec {
        crate::processor::NodeProcessor::spec(self)
    }

    fn input_preferences(
        &self,
        node: &RawNode,
        opset: usize,
    ) -> Result<Option<InputPreferences>, ProcessError> {
        crate::processor::NodeProcessor::input_preferences(self, node, opset)
    }

    fn native_shape_inputs(&self) -> &'static [usize] {
        crate::processor::NodeProcessor::native_shape_inputs(self)
    }

    fn lift_constants(&self, node: &mut RawNode, opset: usize) -> Result<(), ProcessError> {
        crate::processor::NodeProcessor::lift_constants(self, node, opset)
    }

    fn infer_types(
        &self,
        node: &mut RawNode,
        opset: usize,
        output_preferences: &OutputPreferences,
    ) -> Result<(), ProcessError> {
        crate::processor::NodeProcessor::infer_types(self, node, opset, output_preferences)
    }

    fn is_deterministic(&self) -> bool {
        crate::processor::NodeProcessor::is_deterministic(self)
    }

    fn is_noop(&self, node: &RawNode) -> bool {
        crate::processor::NodeProcessor::is_noop(self, node)
    }

    fn build_node(&self, builder: RawNode, opset: usize) -> Result<Node, ProcessError> {
        crate::processor::NodeProcessor::build_node(self, builder, opset)
    }
}

/// Registry for node processors.
///
/// This registry maps node types to their corresponding processor implementations.
/// It provides a centralized way to look up and use processors for different node types.
pub struct ProcessorRegistry {
    processors: HashMap<NodeType, Box<dyn ProcessorMethods>>,
}

impl ProcessorRegistry {
    /// Create a new empty processor registry
    pub fn new() -> Self {
        Self {
            processors: HashMap::new(),
        }
    }

    /// Register a processor for a specific node type
    pub fn register(&mut self, node_type: NodeType, processor: Box<dyn ProcessorMethods>) {
        self.processors.insert(node_type, processor);
    }

    /// Check if a processor is registered for the given node type
    pub fn contains(&self, node_type: &NodeType) -> bool {
        self.processors.contains_key(node_type)
    }

    /// Get the processor for a node type, or the default processor if not found
    pub fn get(&self, node_type: &NodeType) -> &dyn ProcessorMethods {
        self.processors
            .get(node_type)
            .map(|b| b.as_ref())
            .unwrap_or(&crate::processor::DefaultProcessor)
    }
}

impl Default for ProcessorRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessorRegistry {
    /// Create a registry with all standard ONNX processors registered
    ///
    /// This function registers all supported ONNX operators with their processors.
    /// When adding a new node type, add its registration here.
    pub fn with_standard_processors() -> Self {
        let mut registry = Self::new();

        // Basic arithmetic binary operations (with Shape/Scalar type propagation)
        registry.register(
            NodeType::Add,
            Box::new(crate::node::arithmetic::ArithmeticBinaryProcessor),
        );
        registry.register(
            NodeType::Sub,
            Box::new(crate::node::arithmetic::ArithmeticBinaryProcessor),
        );
        registry.register(
            NodeType::Mul,
            Box::new(crate::node::arithmetic::ArithmeticBinaryProcessor),
        );
        registry.register(
            NodeType::Div,
            Box::new(crate::node::arithmetic::ArithmeticBinaryProcessor),
        );

        // Element-wise binary operations (simple broadcasting, no special type handling)
        registry.register(NodeType::Pow, Box::new(crate::node::pow::PowProcessor));
        registry.register(NodeType::Max, Box::new(crate::node::max::MaxProcessor));
        registry.register(NodeType::Min, Box::new(crate::node::min::MinProcessor));

        // Logical operations
        registry.register(NodeType::And, Box::new(crate::node::and::AndProcessor));
        registry.register(NodeType::Or, Box::new(crate::node::or::OrProcessor));
        registry.register(NodeType::Xor, Box::new(crate::node::xor::XorProcessor));
        registry.register(NodeType::Sum, Box::new(crate::node::sum::SumProcessor));
        registry.register(NodeType::Mean, Box::new(crate::node::mean::MeanProcessor));

        // Unary math operations
        registry.register(NodeType::Abs, Box::new(crate::node::abs::AbsProcessor));
        registry.register(NodeType::Neg, Box::new(crate::node::neg::NegProcessor));
        registry.register(NodeType::Ceil, Box::new(crate::node::ceil::CeilProcessor));
        registry.register(
            NodeType::Floor,
            Box::new(crate::node::floor::FloorProcessor),
        );
        registry.register(NodeType::Sqrt, Box::new(crate::node::sqrt::SqrtProcessor));
        registry.register(NodeType::Exp, Box::new(crate::node::exp::ExpProcessor));
        registry.register(NodeType::Log, Box::new(crate::node::log::LogProcessor));
        registry.register(
            NodeType::Reciprocal,
            Box::new(crate::node::reciprocal::ReciprocalProcessor),
        );
        registry.register(
            NodeType::Round,
            Box::new(crate::node::round::RoundProcessor),
        );
        registry.register(NodeType::Sign, Box::new(crate::node::sign::SignProcessor));
        registry.register(
            NodeType::ImageScaler,
            Box::new(crate::node::image_scaler::ImageScalerProcessor),
        );
        registry.register(
            NodeType::Shrink,
            Box::new(crate::node::shrink::ShrinkProcessor),
        );

        // Trigonometric operations
        registry.register(NodeType::Sin, Box::new(crate::node::sin::SinProcessor));
        registry.register(NodeType::Cos, Box::new(crate::node::cos::CosProcessor));
        registry.register(NodeType::Tan, Box::new(crate::node::tan::TanProcessor));
        registry.register(NodeType::Sinh, Box::new(crate::node::sinh::SinhProcessor));
        registry.register(NodeType::Cosh, Box::new(crate::node::cosh::CoshProcessor));
        registry.register(NodeType::Tanh, Box::new(crate::node::tanh::TanhProcessor));
        registry.register(NodeType::Asin, Box::new(crate::node::asin::AsinProcessor));
        registry.register(NodeType::Acos, Box::new(crate::node::acos::AcosProcessor));
        registry.register(NodeType::Atan, Box::new(crate::node::atan::AtanProcessor));
        registry.register(
            NodeType::Asinh,
            Box::new(crate::node::asinh::AsinhProcessor),
        );
        registry.register(
            NodeType::Acosh,
            Box::new(crate::node::acosh::AcoshProcessor),
        );
        registry.register(
            NodeType::Atanh,
            Box::new(crate::node::atanh::AtanhProcessor),
        );

        // Special functions
        registry.register(NodeType::Erf, Box::new(crate::node::erf::ErfProcessor));

        // Activation functions
        registry.register(NodeType::Relu, Box::new(crate::node::relu::ReluProcessor));
        registry.register(
            NodeType::Sigmoid,
            Box::new(crate::node::sigmoid::SigmoidProcessor),
        );
        registry.register(NodeType::Gelu, Box::new(crate::node::gelu::GeluProcessor));
        registry.register(NodeType::Mish, Box::new(crate::node::mish::MishProcessor));
        registry.register(
            NodeType::Softplus,
            Box::new(crate::node::softplus::SoftplusProcessor),
        );
        registry.register(
            NodeType::Softsign,
            Box::new(crate::node::softsign::SoftsignProcessor),
        );
        registry.register(NodeType::Celu, Box::new(crate::node::celu::CeluProcessor));
        registry.register(NodeType::Elu, Box::new(crate::node::elu::EluProcessor));
        registry.register(NodeType::Selu, Box::new(crate::node::selu::SeluProcessor));
        registry.register(
            NodeType::Swish,
            Box::new(crate::node::swish::SwishProcessor),
        );
        registry.register(
            NodeType::SwiGlu,
            Box::new(crate::node::swiglu::SwiGluProcessor),
        );

        // Logical operations
        registry.register(NodeType::Not, Box::new(crate::node::not::NotProcessor));

        // Pooling operations
        registry.register(
            NodeType::AveragePool1d,
            Box::new(crate::node::avg_pool1d::AvgPool1dProcessor),
        );
        registry.register(
            NodeType::AveragePool2d,
            Box::new(crate::node::avg_pool2d::AvgPool2dProcessor),
        );
        registry.register(
            NodeType::AveragePool3d,
            Box::new(crate::node::avg_pool3d::AvgPool3dProcessor),
        );
        registry.register(
            NodeType::LpPool1d,
            Box::new(crate::node::lp_pool1d::LpPool1dProcessor),
        );
        registry.register(
            NodeType::LpPool2d,
            Box::new(crate::node::lp_pool2d::LpPool2dProcessor),
        );
        registry.register(
            NodeType::MaxPool1d,
            Box::new(crate::node::max_pool1d::MaxPool1dProcessor),
        );
        registry.register(
            NodeType::MaxPool2d,
            Box::new(crate::node::max_pool2d::MaxPool2dProcessor),
        );
        registry.register(
            NodeType::MaxPool3d,
            Box::new(crate::node::max_pool3d::MaxPool3dProcessor),
        );

        // Global pooling operations
        registry.register(
            NodeType::GlobalAveragePool,
            Box::new(crate::node::global_avg_pool::GlobalAveragePoolProcessor),
        );
        registry.register(
            NodeType::GlobalMaxPool,
            Box::new(crate::node::global_max_pool::GlobalMaxPoolProcessor),
        );
        registry.register(
            NodeType::GlobalLpPool,
            Box::new(crate::node::global_lp_pool::GlobalLpPoolProcessor),
        );

        // Identity operation (typically eliminated during post-processing)
        registry.register(
            NodeType::Identity,
            Box::new(crate::node::identity::IdentityProcessor),
        );

        // Custom (non-built-in) operations: hook-free half. Builds the
        // Node::Custom view; type inference is overridden by user hooks when
        // registered (see node/custom.rs).
        registry.register(
            NodeType::Custom,
            Box::new(crate::node::custom::CustomProcessor),
        );

        // Unsupported/placeholder operations
        registry.register(
            NodeType::GatherND,
            Box::new(crate::node::gathernd::GatherNDProcessor),
        );
        registry.register(
            NodeType::ScatterElements,
            Box::new(crate::node::scatter_elements::ScatterElementsProcessor),
        );
        registry.register(
            NodeType::Scatter,
            Box::new(crate::node::scatter_elements::ScatterProcessor),
        );
        registry.register(
            NodeType::ScatterND,
            Box::new(crate::node::scatter_nd::ScatterNDProcessor),
        );
        registry.register(
            NodeType::Unique,
            Box::new(crate::node::unsupported::UnsupportedProcessor),
        );
        registry.register(
            NodeType::OneHotEncoder,
            Box::new(crate::node::one_hot_encoder::OneHotEncoderProcessor),
        );
        registry.register(
            NodeType::CumSum,
            Box::new(crate::node::cumsum::CumSumProcessor),
        );
        registry.register(
            NodeType::CumProd,
            Box::new(crate::node::cumprod::CumProdProcessor),
        );

        // Convolution operations
        registry.register(
            NodeType::Conv1d,
            Box::new(crate::node::conv1d::Conv1dProcessor),
        );
        registry.register(
            NodeType::Conv2d,
            Box::new(crate::node::conv2d::Conv2dProcessor),
        );
        registry.register(
            NodeType::Conv3d,
            Box::new(crate::node::conv3d::Conv3dProcessor),
        );
        registry.register(
            NodeType::ConvTranspose1d,
            Box::new(crate::node::conv_transpose1d::Convtranspose1dProcessor),
        );
        registry.register(
            NodeType::ConvTranspose2d,
            Box::new(crate::node::conv_transpose2d::Convtranspose2dProcessor),
        );
        registry.register(
            NodeType::ConvTranspose3d,
            Box::new(crate::node::conv_transpose3d::Convtranspose3dProcessor),
        );
        registry.register(
            NodeType::DeformConv,
            Box::new(crate::node::deform_conv::DeformConvProcessor),
        );

        // Normalization operations
        registry.register(
            NodeType::BatchNormalization,
            Box::new(crate::node::batch_norm::BatchNormProcessor),
        );
        registry.register(
            NodeType::InstanceNormalization,
            Box::new(crate::node::instance_norm::InstanceNormProcessor),
        );
        registry.register(
            NodeType::LayerNormalization,
            Box::new(crate::node::layer_norm::LayerNormProcessor),
        );
        registry.register(
            NodeType::RMSNormalization,
            Box::new(crate::node::rms_norm::RmsNormProcessor),
        );
        registry.register(
            NodeType::GroupNormalization,
            Box::new(crate::node::group_norm::GroupNormProcessor),
        );
        registry.register(
            NodeType::MeanVarianceNormalization,
            Box::new(crate::node::mean_variance_normalization::MeanVarianceNormalizationProcessor),
        );
        registry.register(
            NodeType::LpNormalization,
            Box::new(crate::node::lp_normalization::LpNormalizationProcessor),
        );

        // Shape operations
        registry.register(
            NodeType::Reshape,
            Box::new(crate::node::reshape::ReshapeProcessor),
        );
        registry.register(
            NodeType::Transpose,
            Box::new(crate::node::transpose::TransposeProcessor),
        );
        registry.register(
            NodeType::Flatten,
            Box::new(crate::node::flatten::FlattenProcessor),
        );
        registry.register(
            NodeType::Squeeze,
            Box::new(crate::node::squeeze::SqueezeProcessor),
        );
        registry.register(
            NodeType::Unsqueeze,
            Box::new(crate::node::unsqueeze::UnsqueezeProcessor),
        );

        // Utility operations
        registry.register(NodeType::Clip, Box::new(crate::node::clip::ClipProcessor));
        registry.register(
            NodeType::Col2Im,
            Box::new(crate::node::col2im::Col2ImProcessor),
        );
        registry.register(
            NodeType::Dropout,
            Box::new(crate::node::dropout::DropoutProcessor),
        );
        registry.register(NodeType::Det, Box::new(crate::node::det::DetProcessor));
        registry.register(NodeType::Dft, Box::new(crate::node::dft::DftProcessor));
        registry.register(NodeType::Stft, Box::new(crate::node::stft::StftProcessor));
        registry.register(NodeType::Pad, Box::new(crate::node::pad::PadProcessor));

        // Reduction operations
        registry.register(
            NodeType::ReduceMax,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceMin,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceMean,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceProd,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceSum,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceSumSquare,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceL1,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceL2,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceLogSum,
            Box::new(crate::node::reduce::ReduceProcessor),
        );
        registry.register(
            NodeType::ReduceLogSumExp,
            Box::new(crate::node::reduce::ReduceProcessor),
        );

        // Matrix operations
        registry.register(
            NodeType::MatMul,
            Box::new(crate::node::matmul::MatMulProcessor),
        );
        registry.register(
            NodeType::Linear,
            Box::new(crate::node::linear::LinearProcessor),
        );
        registry.register(NodeType::Gemm, Box::new(crate::node::gemm::GemmProcessor));
        registry.register(
            NodeType::Einsum,
            Box::new(crate::node::einsum::EinsumProcessor),
        );
        registry.register(
            NodeType::MatMulInteger,
            Box::new(crate::node::matmulinteger::MatMulIntegerProcessor),
        );
        registry.register(
            NodeType::DequantizeLinear,
            Box::new(crate::node::dequantize_linear::DequantizeLinearProcessor),
        );
        registry.register(
            NodeType::DynamicQuantizeLinear,
            Box::new(crate::node::dynamic_quantize_linear::DynamicQuantizeLinearProcessor),
        );
        registry.register(
            NodeType::ConvInteger,
            Box::new(crate::node::quantized_conv::ConvIntegerProcessor),
        );
        registry.register(
            NodeType::QLinearConv,
            Box::new(crate::node::quantized_conv::QLinearConvProcessor),
        );
        registry.register(
            NodeType::QuantizeLinear,
            Box::new(crate::node::quantize_linear::QuantizeLinearProcessor),
        );
        registry.register(
            NodeType::QLinearMatMul,
            Box::new(crate::node::qlinear_matmul::QLinearMatMulProcessor),
        );

        // Array operations
        registry.register(
            NodeType::Concat,
            Box::new(crate::node::concat::ConcatProcessor),
        );
        registry.register(
            NodeType::Split,
            Box::new(crate::node::split::SplitProcessor),
        );
        registry.register(
            NodeType::Gather,
            Box::new(crate::node::gather::GatherProcessor),
        );
        registry.register(
            NodeType::GatherElements,
            Box::new(crate::node::gather_elements::GatherElementsProcessor),
        );
        registry.register(
            NodeType::Slice,
            Box::new(crate::node::slice::SliceProcessor),
        );
        registry.register(NodeType::Tile, Box::new(crate::node::tile::TileProcessor));
        registry.register(
            NodeType::Expand,
            Box::new(crate::node::expand::ExpandProcessor),
        );

        // Comparison operations
        registry.register(
            NodeType::Equal,
            Box::new(crate::node::comparison::ComparisonProcessor),
        );
        registry.register(
            NodeType::Greater,
            Box::new(crate::node::comparison::ComparisonProcessor),
        );
        registry.register(
            NodeType::Less,
            Box::new(crate::node::comparison::ComparisonProcessor),
        );
        registry.register(
            NodeType::GreaterOrEqual,
            Box::new(crate::node::comparison::ComparisonProcessor),
        );
        registry.register(
            NodeType::LessOrEqual,
            Box::new(crate::node::comparison::ComparisonProcessor),
        );
        registry.register(
            NodeType::IsInf,
            Box::new(crate::node::is_inf::IsInfProcessor),
        );
        registry.register(
            NodeType::IsNaN,
            Box::new(crate::node::is_nan::IsNaNProcessor),
        );
        registry.register(
            NodeType::Imputer,
            Box::new(crate::node::imputer::ImputerProcessor),
        );
        registry.register(
            NodeType::Scaler,
            Box::new(crate::node::scaler::ScalerProcessor),
        );
        registry.register(
            NodeType::SVMRegressor,
            Box::new(crate::node::svmregressor::SVMRegressorProcessor),
        );

        // Special operations
        registry.register(NodeType::Cast, Box::new(crate::node::cast::CastProcessor));
        registry.register(
            NodeType::CastLike,
            Box::new(crate::node::cast_like::CastLikeProcessor),
        );
        registry.register(
            NodeType::Shape,
            Box::new(crate::node::shape::ShapeProcessor),
        );
        registry.register(NodeType::Size, Box::new(crate::node::size::SizeProcessor));
        registry.register(
            NodeType::Constant,
            Box::new(crate::node::constant::ConstantProcessor),
        );
        registry.register(
            NodeType::ConstantOfShape,
            Box::new(crate::node::constant_of_shape::ConstantOfShapeProcessor),
        );
        registry.register(
            NodeType::OneHot,
            Box::new(crate::node::one_hot::OneHotProcessor),
        );
        registry.register(
            NodeType::Where,
            Box::new(crate::node::where_op::WhereProcessor),
        );
        registry.register(
            NodeType::NonZero,
            Box::new(crate::node::nonzero::NonZeroProcessor),
        );
        registry.register(
            NodeType::CenterCropPad,
            Box::new(crate::node::center_crop_pad::CenterCropPadProcessor),
        );
        registry.register(
            NodeType::Compress,
            Box::new(crate::node::compress::CompressProcessor),
        );

        // ArgMax/ArgMin/TopK
        registry.register(
            NodeType::ArgMax,
            Box::new(crate::node::argmax::ArgMaxProcessor),
        );
        registry.register(
            NodeType::ArgMin,
            Box::new(crate::node::argmin::ArgMinProcessor),
        );
        registry.register(NodeType::TopK, Box::new(crate::node::topk::TopKProcessor));

        // Spatial operations
        registry.register(
            NodeType::Resize,
            Box::new(crate::node::resize::ResizeProcessor),
        );
        registry.register(
            NodeType::Upsample,
            Box::new(crate::node::upsample::UpsampleProcessor),
        );
        registry.register(
            NodeType::GridSample,
            Box::new(crate::node::grid_sample::GridSampleProcessor),
        );
        registry.register(
            NodeType::DepthToSpace,
            Box::new(crate::node::depth_to_space::DepthToSpaceProcessor),
        );
        registry.register(
            NodeType::SpaceToDepth,
            Box::new(crate::node::space_to_depth::SpaceToDepthProcessor),
        );

        // Random operations
        registry.register(
            NodeType::RandomNormal,
            Box::new(crate::node::random::RandomProcessor),
        );
        registry.register(
            NodeType::RandomUniform,
            Box::new(crate::node::random::RandomProcessor),
        );
        registry.register(
            NodeType::RandomNormalLike,
            Box::new(crate::node::random_like::RandomLikeProcessor),
        );
        registry.register(
            NodeType::RandomUniformLike,
            Box::new(crate::node::random_like::RandomLikeProcessor),
        );
        registry.register(
            NodeType::Bernoulli,
            Box::new(crate::node::bernoulli::BernoulliProcessor),
        );
        registry.register(
            NodeType::Multinomial,
            Box::new(crate::node::multinomial::MultinomialProcessor),
        );

        // Signal processing operations
        registry.register(
            NodeType::BlackmanWindow,
            Box::new(crate::node::blackman_window::BlackmanWindowProcessor),
        );
        registry.register(
            NodeType::HammingWindow,
            Box::new(crate::node::hamming_window::HammingWindowProcessor),
        );
        registry.register(
            NodeType::AffineGrid,
            Box::new(crate::node::affine_grid::AffineGridProcessor),
        );
        registry.register(
            NodeType::HannWindow,
            Box::new(crate::node::hann_window::HannWindowProcessor),
        );
        registry.register(
            NodeType::MelWeightMatrix,
            Box::new(crate::node::mel_weight_matrix::MelWeightMatrixProcessor),
        );

        // Misc operations
        registry.register(
            NodeType::EyeLike,
            Box::new(crate::node::eye_like::EyeLikeProcessor),
        );
        registry.register(
            NodeType::Range,
            Box::new(crate::node::range::RangeProcessor),
        );
        registry.register(
            NodeType::Attention,
            Box::new(crate::node::attention::AttentionProcessor),
        );
        registry.register(
            NodeType::BitShift,
            Box::new(crate::node::bitshift::BitShiftProcessor),
        );
        registry.register(
            NodeType::BitwiseAnd,
            Box::new(crate::node::bitwiseand::BitwiseAndProcessor),
        );
        registry.register(
            NodeType::BitwiseOr,
            Box::new(crate::node::bitwiseor::BitwiseOrProcessor),
        );
        registry.register(
            NodeType::BitwiseXor,
            Box::new(crate::node::bitwisexor::BitwiseXorProcessor),
        );
        registry.register(
            NodeType::BitwiseNot,
            Box::new(crate::node::bitwisenot::BitwiseNotProcessor),
        );
        registry.register(
            NodeType::Mod,
            Box::new(crate::node::modulo::ModuloProcessor),
        );
        registry.register(
            NodeType::ReverseSequence,
            Box::new(crate::node::reverse_sequence::ReverseSequenceProcessor),
        );
        registry.register(
            NodeType::Trilu,
            Box::new(crate::node::trilu::TriluProcessor),
        );
        registry.register(
            NodeType::LeakyRelu,
            Box::new(crate::node::leaky_relu::LeakyReluProcessor),
        );
        registry.register(
            NodeType::HardSigmoid,
            Box::new(crate::node::hard_sigmoid::HardSigmoidProcessor),
        );
        registry.register(
            NodeType::HardSwish,
            Box::new(crate::node::hard_swish::HardSwishProcessor),
        );
        registry.register(
            NodeType::Hardmax,
            Box::new(crate::node::hardmax::HardmaxProcessor),
        );
        registry.register(
            NodeType::Softmax,
            Box::new(crate::node::softmax::SoftmaxProcessor),
        );
        registry.register(
            NodeType::LogSoftmax,
            Box::new(crate::node::log_softmax::LogSoftmaxProcessor),
        );
        registry.register(
            NodeType::PRelu,
            Box::new(crate::node::prelu::PReluProcessor),
        );
        registry.register(
            NodeType::ThresholdedRelu,
            Box::new(crate::node::thresholded_relu::ThresholdedReluProcessor),
        );
        registry.register(
            NodeType::NonMaxSuppression,
            Box::new(crate::node::non_max_suppression::NonMaxSuppressionProcessor),
        );

        // Control flow operations
        registry.register(NodeType::If, Box::new(crate::node::if_node::IfProcessor));
        registry.register(
            NodeType::Loop,
            Box::new(crate::node::loop_node::LoopProcessor),
        );
        registry.register(
            NodeType::Scan,
            Box::new(crate::node::scan_node::ScanProcessor),
        );

        registry.register(NodeType::Lrn, Box::new(crate::node::lrn::LrnProcessor));

        // Recurrent neural network operations
        registry.register(NodeType::Lstm, Box::new(crate::node::lstm::LstmProcessor));
        registry.register(NodeType::Rnn, Box::new(crate::node::rnn::RnnProcessor));
        registry.register(NodeType::Gru, Box::new(crate::node::gru::GruProcessor));

        registry
    }
}

// Processor registry singleton
use std::sync::OnceLock;

static PROCESSOR_REGISTRY: OnceLock<ProcessorRegistry> = OnceLock::new();

/// Get the processor registry singleton
pub fn get_processor_registry() -> &'static ProcessorRegistry {
    PROCESSOR_REGISTRY.get_or_init(ProcessorRegistry::with_standard_processors)
}
