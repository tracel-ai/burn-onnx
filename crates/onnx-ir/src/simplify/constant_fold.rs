use std::cell::RefCell;
use std::rc::Rc;

use crate::TensorDataExt;
use crate::graph_state::GraphState;
use crate::ir::{ArgType, Argument, Attributes, DType, NodeType, RawNode, TensorData, ValueSource};
use crate::tensor_store::TensorDataRef;

/// Fold shape conditions and weight rearrangements before type inference.
///
/// Size can use constant data or a shape-domain length; export-time tensor
/// dimensions are not runtime invariants. Constant int64 Equal conditions can
/// then let If specialize its reachable branch.
///
/// This is a targeted pass designed to run before type inference to resolve weight
/// rearrangement patterns (e.g., PyTorch's GRU/LSTM export inserts Slice+Concat+Unsqueeze
/// chains on initializer weights). Unlike the full `fold_constants`, this avoids folding
/// arithmetic ops (Add, Mul, Div, Sqrt, etc.) that may be needed by pattern matchers like
/// the attention coalescer.
pub(crate) fn fold_weight_rearrangements(
    nodes: Vec<RawNode>,
    state: &Rc<RefCell<GraphState>>,
) -> Vec<RawNode> {
    let filter = |nt: &NodeType| {
        matches!(
            nt,
            NodeType::Size
                | NodeType::Equal
                | NodeType::Slice
                | NodeType::Concat
                | NodeType::Unsqueeze
                | NodeType::Squeeze
                | NodeType::Reshape
        )
    };
    fold_matching(
        nodes,
        &mut [],
        state,
        Some(&filter),
        "Early constant folding",
    )
}

/// Fold nodes where all non-optional inputs are constants.
///
/// Evaluates the operation at compile time and replaces the node with a Constant.
/// Runs after `simplify_constant_shape` so that Shape->Gather results are available
/// as constants for cascading folds (e.g., `Mul(const_3, const_4) -> const_12`).
pub(crate) fn fold_constants(
    nodes: Vec<RawNode>,
    graph_outputs: &mut [Argument],
    state: &Rc<RefCell<GraphState>>,
) -> Vec<RawNode> {
    fold_matching(nodes, graph_outputs, state, None, "Constant folding")
}

/// Shared implementation for constant folding passes.
///
/// When `node_filter` is `Some`, only nodes whose type passes the filter are considered.
/// When `None`, all node types are eligible.
fn fold_matching(
    mut nodes: Vec<RawNode>,
    graph_outputs: &mut [Argument],
    state: &Rc<RefCell<GraphState>>,
    node_filter: Option<&dyn Fn(&NodeType) -> bool>,
    log_prefix: &str,
) -> Vec<RawNode> {
    let mut constant_outputs: Vec<String> = Vec::new();

    for node in nodes.iter_mut() {
        if node.node_type == NodeType::Constant {
            continue;
        }

        if let Some(filter) = node_filter
            && !filter(&node.node_type)
        {
            continue;
        }

        let all_const = node
            .inputs
            .iter()
            .filter(|arg| !arg.is_optional())
            .all(|arg| arg.value().is_some());

        if (!all_const && node.node_type != NodeType::Size)
            || node.inputs.iter().all(|arg| arg.is_optional())
        {
            continue;
        }

        let (data, output_ty) = match try_evaluate(node) {
            Some(r) => r,
            None => continue,
        };

        // Consumers were typed against the inferred output, so a folded Shape
        // (e.g. a Concat of shapes) or scalar (e.g. a Squeeze of a Shape(1))
        // keeps that type instead of becoming a Tensor.
        let output_ty = match &node.outputs[0].ty {
            ArgType::Tensor(_) => output_ty,
            inferred => inferred.clone(),
        };

        let output_name = node.outputs[0].name.clone();

        log::info!(
            "{log_prefix}: replacing {:?} '{}' with constant",
            node.node_type,
            node.name,
        );

        *node = make_constant_node(&node.name.clone(), &output_name, data, output_ty, state);
        constant_outputs.push(output_name);
    }

    if !constant_outputs.is_empty() {
        super::update_constant_references(&mut nodes, graph_outputs, &constant_outputs);
    }

    nodes
}

/// Create a Constant RawNode from evaluated TensorData.
fn make_constant_node(
    node_name: &str,
    output_name: &str,
    data: TensorData,
    ty: ArgType,
    state: &Rc<RefCell<GraphState>>,
) -> RawNode {
    let data_ref = TensorDataRef::from(data);

    let mut gs = state.borrow_mut();
    let data_id = gs.register_constant(output_name.to_string(), data_ref);
    let value_store = gs.build_value_store();

    let input_name = format!("{}_const", output_name);

    RawNode {
        custom_identity: None,
        node_type: NodeType::Constant,
        name: node_name.to_string(),
        inputs: vec![Argument {
            name: input_name,
            ty: ty.clone(),
            value_source: ValueSource::Static(data_id),
            value_store: Some(value_store.clone()),
        }],
        outputs: vec![Argument {
            name: output_name.to_string(),
            ty,
            value_source: ValueSource::Constant,
            value_store: Some(value_store),
        }],
        attrs: Attributes::new(),
    }
}

/// Try to evaluate a node with all-constant inputs.
/// Returns the result TensorData and output ArgType, or None if unsupported.
fn try_evaluate(node: &RawNode) -> Option<(TensorData, ArgType)> {
    match node.node_type {
        NodeType::Size => {
            let shape = match &node.inputs.first()?.ty {
                ArgType::Tensor(_) => node.inputs.first()?.value()?.shape().to_vec(),
                ArgType::Shape(len) => vec![*len],
                _ => vec![],
            };
            let size = shape.into_iter().try_fold(1usize, usize::checked_mul)?;
            Some((
                TensorData::new(vec![i64::try_from(size).ok()?], Vec::<usize>::new()),
                ArgType::ScalarNative(DType::I64),
            ))
        }
        NodeType::Equal => eval_equal(node),
        NodeType::Where => eval_where(node),
        NodeType::Add => eval_binary(node, BinaryOp::Add),
        NodeType::Sub => eval_binary(node, BinaryOp::Sub),
        NodeType::Mul => eval_binary(node, BinaryOp::Mul),
        NodeType::Div => eval_binary(node, BinaryOp::Div),
        NodeType::Neg => eval_neg(node),
        NodeType::Sqrt => eval_sqrt(node),
        NodeType::Cast => eval_cast(node),
        NodeType::Slice => eval_slice(node),
        NodeType::Concat => eval_concat(node),
        NodeType::Unsqueeze | NodeType::Squeeze | NodeType::Reshape => eval_reshape(node),
        NodeType::ConstantOfShape => eval_constant_of_shape(node),
        NodeType::Transpose => eval_transpose(node),
        _ => None,
    }
}

/// Result shape of an elementwise op on constants that each hold either one element or
/// the whole result (ranks right-aligned). Any other broadcast returns `None`.
fn elementwise_shape(inputs: &[&TensorData]) -> Option<Vec<usize>> {
    let rank = inputs.iter().map(|data| data.shape().len()).max()?;
    let mut result: Option<Vec<usize>> = None;
    for data in inputs.iter().filter(|data| data.num_elements() != 1) {
        let mut dims = vec![1; rank - data.shape().len()];
        dims.extend(data.shape().iter().copied());
        if result.as_ref().is_some_and(|shape| *shape != dims) {
            return None;
        }
        result = Some(dims);
    }
    // One element is not necessarily a scalar. Preserve the broadcast
    // rank so consumers inferred before folding still receive tensors.
    Some(result.unwrap_or_else(|| vec![1; rank]))
}

/// Type of a folded constant with the given shape.
fn constant_type(dtype: DType, shape: &[usize]) -> ArgType {
    if shape.is_empty() {
        ArgType::ScalarNative(dtype)
    } else {
        ArgType::Tensor(crate::ir::TensorType {
            dtype,
            rank: shape.len(),
            static_shape: Some(shape.iter().map(|&d| Some(d)).collect()),
        })
    }
}

/// Evaluate Equal on int64 constants.
fn eval_equal(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let lhs_data = node.inputs.first()?.value()?;
    let rhs_data = node.inputs.get(1)?.value()?;
    if lhs_data.dtype() != DType::I64 || rhs_data.dtype() != DType::I64 {
        return None;
    }
    let shape = elementwise_shape(&[&lhs_data, &rhs_data])?;
    let lhs = lhs_data.to_i64_vec().ok()?;
    let rhs = rhs_data.to_i64_vec().ok()?;
    let equal =
        (0..shape.iter().product()).map(|i| broadcast_get(&lhs, i) == broadcast_get(&rhs, i));

    // A comparison of shapes stores its booleans as int64
    if let ArgType::Shape(len) = node.outputs.first()?.ty {
        if shape != [len] {
            return None;
        }
        let data = TensorData::new(equal.map(i64::from).collect::<Vec<_>>(), shape);
        return Some((data, ArgType::Shape(len)));
    }
    let ty = constant_type(DType::Bool(crate::ir::BoolStore::Native), &shape);
    Some((TensorData::new(equal.collect::<Vec<_>>(), shape), ty))
}

/// Evaluate Where on an all-constant condition and int64 branches.
///
/// `torch.onnx.export` emits `Where(Equal(sizes, -1), 1, sizes)` for `expand(-1, ...)`.
/// Folding it gives Expand a static shape instead of one read back from the device.
fn eval_where(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let [condition, x, y] = node.inputs.as_slice() else {
        return None;
    };
    let (cond_data, x_data, y_data) = (condition.value()?, x.value()?, y.value()?);
    if x_data.dtype() != DType::I64 || y_data.dtype() != DType::I64 {
        return None;
    }
    let shape = elementwise_shape(&[&cond_data, &x_data, &y_data])?;
    // Consumers were typed against the inferred output, so the folded value must match it
    let matches_inferred = match &node.outputs.first()?.ty {
        ArgType::Shape(len) => shape == [*len],
        inferred => shape.len() == inferred.rank(),
    };
    if !matches_inferred {
        return None;
    }

    let cond: Vec<bool> = if condition.ty.is_shape() {
        let flags = cond_data.to_i64_vec().ok()?;
        flags.into_iter().map(|flag| flag != 0).collect()
    } else {
        cond_data.as_slice::<bool>().ok()?.to_vec()
    };
    let x = x_data.to_i64_vec().ok()?;
    let y = y_data.to_i64_vec().ok()?;
    let result: Vec<i64> = (0..shape.iter().product())
        .map(|i| broadcast_get(if broadcast_get(&cond, i) { &x } else { &y }, i))
        .collect();
    let ty = match &node.outputs.first()?.ty {
        ArgType::Shape(len) => ArgType::Shape(*len),
        _ => constant_type(DType::I64, &shape),
    };
    Some((TensorData::new(result, shape), ty))
}

enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

/// Evaluate a binary arithmetic operation on constant inputs.
///
/// Supports scalar<->tensor broadcasting (scalar is broadcast to match tensor length)
/// and same-shape element-wise operations. No general multidimensional broadcasting.
fn eval_binary(node: &RawNode, op: BinaryOp) -> Option<(TensorData, ArgType)> {
    if node.inputs.len() < 2 {
        return None;
    }
    let lhs_data = node.inputs[0].value()?;
    let rhs_data = node.inputs[1].value()?;
    let output_ty = node.outputs[0].ty.clone();

    let dtype = lhs_data.dtype();

    let shape = output_shape(&output_ty);

    match dtype {
        DType::I64 => {
            let lhs = lhs_data.to_i64_vec().ok()?;
            let rhs = rhs_data.to_i64_vec().ok()?;
            let result = apply_binary_i64(&lhs, &rhs, &op)?;
            Some((TensorData::new(result, shape), output_ty))
        }
        DType::I32 => {
            let lhs = lhs_data.to_i64_vec().ok()?;
            let rhs = rhs_data.to_i64_vec().ok()?;
            let result_i64 = apply_binary_i64(&lhs, &rhs, &op)?;
            let result: Vec<i32> = result_i64.iter().map(|&v| v as i32).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        DType::F32 => {
            let lhs = lhs_data.to_f64_vec().ok()?;
            let rhs = rhs_data.to_f64_vec().ok()?;
            let result_f64 = apply_binary_f64(&lhs, &rhs, &op)?;
            let result: Vec<f32> = result_f64.iter().map(|&v| v as f32).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        DType::F64 => {
            let lhs = lhs_data.to_f64_vec().ok()?;
            let rhs = rhs_data.to_f64_vec().ok()?;
            let result = apply_binary_f64(&lhs, &rhs, &op)?;
            Some((TensorData::new(result, shape), output_ty))
        }
        _ => None,
    }
}

/// Derive the output shape from the already-inferred output type.
fn output_shape(output_ty: &ArgType) -> Vec<usize> {
    match output_ty {
        ArgType::ScalarTensor(_) | ArgType::ScalarNative(_) => vec![],
        ArgType::Shape(len) => vec![*len],
        ArgType::Tensor(t) => t
            .static_shape
            .as_ref()
            .and_then(|ss| ss.iter().copied().collect::<Option<Vec<_>>>())
            .unwrap_or_default(),
    }
}

fn broadcast_get<T: Copy>(slice: &[T], i: usize) -> T {
    if slice.len() == 1 { slice[0] } else { slice[i] }
}

fn apply_binary_i64(lhs: &[i64], rhs: &[i64], op: &BinaryOp) -> Option<Vec<i64>> {
    // Only scalar<->tensor or same-shape
    if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
        return None;
    }
    let len = lhs.len().max(rhs.len());
    let mut result = Vec::with_capacity(len);
    for i in 0..len {
        let a = broadcast_get(lhs, i);
        let b = broadcast_get(rhs, i);
        let val = match op {
            BinaryOp::Add => a.checked_add(b)?,
            BinaryOp::Sub => a.checked_sub(b)?,
            BinaryOp::Mul => a.checked_mul(b)?,
            BinaryOp::Div => {
                if b == 0 {
                    return None;
                }
                a / b
            }
        };
        result.push(val);
    }
    Some(result)
}

fn apply_binary_f64(lhs: &[f64], rhs: &[f64], op: &BinaryOp) -> Option<Vec<f64>> {
    if lhs.len() != rhs.len() && lhs.len() != 1 && rhs.len() != 1 {
        return None;
    }
    let len = lhs.len().max(rhs.len());
    let mut result = Vec::with_capacity(len);
    for i in 0..len {
        let a = broadcast_get(lhs, i);
        let b = broadcast_get(rhs, i);
        let val = match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => {
                if b == 0.0 {
                    return None;
                }
                a / b
            }
        };
        result.push(val);
    }
    Some(result)
}

/// Evaluate unary negation.
fn eval_neg(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let data = node.inputs[0].value()?;
    let output_ty = node.outputs[0].ty.clone();
    let shape = output_shape(&output_ty);

    match data.dtype() {
        DType::I64 => {
            let vals = data.to_i64_vec().ok()?;
            let result: Vec<i64> = vals.iter().map(|v| -v).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        DType::I32 => {
            let vals = data.to_i64_vec().ok()?;
            let result: Vec<i32> = vals.iter().map(|&v| (-v) as i32).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        DType::F32 => {
            let vals = data.to_f64_vec().ok()?;
            let result: Vec<f32> = vals.iter().map(|&v| (-v) as f32).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        DType::F64 => {
            let vals = data.to_f64_vec().ok()?;
            let result: Vec<f64> = vals.iter().map(|v| -v).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        _ => None,
    }
}

/// Evaluate square root on a constant float input.
fn eval_sqrt(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let data = node.inputs[0].value()?;
    let output_ty = node.outputs[0].ty.clone();
    let shape = output_shape(&output_ty);

    match data.dtype() {
        DType::F32 => {
            let vals = data.to_f64_vec().ok()?;
            let result: Vec<f32> = vals.iter().map(|&v| v.sqrt() as f32).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        DType::F64 => {
            let vals = data.to_f64_vec().ok()?;
            let result: Vec<f64> = vals.iter().map(|v| v.sqrt()).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        _ => None,
    }
}

/// Evaluate Cast by converting constant data to the target dtype from the output type.
fn eval_cast(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let data = node.inputs[0].value()?;
    let output_ty = node.outputs[0].ty.clone();
    let shape = output_shape(&output_ty);

    let target_dtype = match &output_ty {
        ArgType::ScalarTensor(d) | ArgType::ScalarNative(d) => *d,
        ArgType::Tensor(t) => t.dtype,
        ArgType::Shape(_) => DType::I64,
    };

    if data.dtype() == target_dtype {
        return Some((data.clone(), output_ty));
    }

    match (data.dtype(), target_dtype) {
        // Integer -> Float
        (DType::I64 | DType::I32, DType::F32) => {
            let vals = data.to_i64_vec().ok()?;
            let result: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        (DType::I64 | DType::I32, DType::F64) => {
            let vals = data.to_i64_vec().ok()?;
            let result: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        // Float -> Float
        (DType::F32 | DType::F64, DType::F32) => {
            let vals = data.to_f64_vec().ok()?;
            let result: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        (DType::F32 | DType::F64, DType::F64) => {
            let vals = data.to_f64_vec().ok()?;
            Some((TensorData::new(vals, shape), output_ty))
        }
        // Float -> Integer
        (DType::F32 | DType::F64, DType::I64) => {
            let vals = data.to_f64_vec().ok()?;
            let result: Vec<i64> = vals.iter().map(|&v| v as i64).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        (DType::F32 | DType::F64, DType::I32) => {
            let vals = data.to_f64_vec().ok()?;
            let result: Vec<i32> = vals.iter().map(|&v| v as i32).collect();
            Some((TensorData::new(result, shape), output_ty))
        }
        _ => None,
    }
}

/// Evaluate Slice on a constant input tensor.
///
/// Supports both attribute-based (opset < 10) and input-based (opset >= 10) parameters.
/// Only handles axis-0 slicing with step=1. This is sufficient for PyTorch RNN weight
/// splitting patterns, which always slice along the gate dimension (axis 0).
fn eval_slice(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let data = node.inputs[0].value()?;
    if data.shape().is_empty() {
        return None;
    }

    // Extract slice parameters from either attributes (opset < 10) or inputs (opset >= 10)
    let (starts, ends, axes) = if node.attrs.contains_key("starts") {
        // Opset < 10: parameters are attributes
        let starts = node.attrs.get("starts")?.clone().into_i64s().ok()?;
        let ends = node.attrs.get("ends")?.clone().into_i64s().ok()?;
        let axes = node
            .attrs
            .get("axes")
            .map(|v| v.clone().into_i64s())
            .transpose()
            .ok()?
            .unwrap_or_else(|| (0..starts.len() as i64).collect());
        (starts, ends, axes)
    } else if node.inputs.len() >= 3 {
        // Opset >= 10: parameters are inputs
        let starts_data = node.inputs.get(1)?.value()?;
        let ends_data = node.inputs.get(2)?.value()?;
        let starts = starts_data.to_i64_vec().ok()?;
        let ends = ends_data.to_i64_vec().ok()?;
        let axes = if let Some(axes_input) = node.inputs.get(3) {
            if let Some(axes_data) = axes_input.value() {
                axes_data.to_i64_vec().ok()?
            } else {
                (0..starts.len() as i64).collect()
            }
        } else {
            (0..starts.len() as i64).collect()
        };
        (starts, ends, axes)
    } else {
        return None;
    };

    // Only support single-axis slicing on axis 0
    if axes.len() != 1 || axes[0] != 0 || starts.is_empty() || ends.is_empty() {
        return None;
    }

    let step = match node.get_input(4) {
        Some(steps) => *steps.value()?.to_i64_vec().ok()?.first()?,
        None => 1,
    };
    if step == 0 {
        return None;
    }

    // ONNX clamps start and end to [0, dim] for a positive step and to [0, dim - 1] and
    // [-1, dim - 1] for a negative one
    let dim0 = data.shape()[0] as i64;
    if dim0 == 0 {
        return None;
    }
    let resolve = |idx: i64| if idx < 0 { idx + dim0 } else { idx };
    let rows: Vec<usize> = if step > 0 {
        let start = resolve(starts[0]).clamp(0, dim0);
        let end = resolve(ends[0]).clamp(0, dim0);
        (start..end)
            .step_by(step as usize)
            .map(|i| i as usize)
            .collect()
    } else {
        let start = resolve(starts[0]).clamp(0, dim0 - 1);
        let end = resolve(ends[0]).clamp(-1, dim0 - 1);
        (end + 1..=start)
            .rev()
            .step_by(step.unsigned_abs() as usize)
            .map(|i| i as usize)
            .collect()
    };
    if rows.is_empty() {
        return None;
    }

    // Rows along axis 0 are contiguous in row-major layout
    let row_bytes = data.shape()[1..].iter().product::<usize>() * data.dtype().size();
    if data.bytes().len() != data.shape()[0] * row_bytes {
        return None;
    }
    let sliced_bytes: Vec<u8> = rows
        .iter()
        .flat_map(|&row| &data.bytes()[row * row_bytes..(row + 1) * row_bytes])
        .copied()
        .collect();

    let mut output_shape = data.shape().to_vec();
    output_shape[0] = rows.len();

    let output_ty = ArgType::Tensor(crate::ir::TensorType {
        dtype: data.dtype(),
        rank: data.shape().len(),
        static_shape: Some(output_shape.iter().map(|&d| Some(d)).collect()),
    });

    let result = TensorData::from_bytes_vec(sliced_bytes, output_shape, data.dtype());
    Some((result, output_ty))
}

/// Evaluate Concat on constant inputs along the axis attribute.
///
/// Supports axis=0 concatenation on tensors of any rank. For axis=0 in row-major
/// layout, concatenation is equivalent to appending the flat byte arrays.
fn eval_concat(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let axis = node
        .attrs
        .get("axis")
        .map(|v| v.clone().into_i64())
        .transpose()
        .ok()?
        .unwrap_or(0);
    if axis != 0 {
        return None;
    }

    let non_optional = || node.inputs.iter().filter(|arg| !arg.is_optional());

    // Collect all input data and compute output shape from inputs
    let all_data: Vec<TensorData> = non_optional()
        .map(|input| input.value())
        .collect::<Option<Vec<_>>>()?;

    if all_data.is_empty() {
        return None;
    }

    let dtype = all_data[0].dtype();
    let rank = all_data[0].shape().len();
    if rank == 0 {
        return None;
    }

    // Validate all inputs have matching dtype, rank, and non-axis dimensions
    for d in &all_data[1..] {
        if d.dtype() != dtype
            || d.shape().len() != rank
            || d.shape()[1..] != all_data[0].shape()[1..]
        {
            return None;
        }
    }

    // Compute output shape: sum of axis-0 sizes, rest from first input
    let mut output_shape = all_data[0].shape().to_vec();
    let total_axis0: usize = all_data.iter().map(|d| d.shape()[0]).sum();
    output_shape[0] = total_axis0;

    // Concatenate raw bytes (axis=0 in row-major = byte append)
    let total_bytes: usize = all_data.iter().map(|d| d.bytes().len()).sum();
    let mut result_bytes = Vec::with_capacity(total_bytes);
    for d in &all_data {
        result_bytes.extend_from_slice(d.bytes());
    }

    let output_ty = ArgType::Tensor(crate::ir::TensorType {
        dtype,
        rank,
        static_shape: Some(output_shape.iter().map(|&d| Some(d)).collect()),
    });

    let result = TensorData::from_bytes_vec(result_bytes, output_shape, dtype);
    Some((result, output_ty))
}

/// Largest ConstantOfShape fill that is folded. A Shape fill is a vector of dims, so a
/// longer one is not shape bookkeeping and its length comes straight from the model.
const MAX_FOLDED_FILL_ELEMENTS: usize = 4096;

/// Evaluate ConstantOfShape: a tensor of the constant input's shape, filled with the
/// one-element `value` attribute (an f32 zero when absent).
///
/// Only a fill typed as a Shape (an int64 vector of known length) is folded. A tensor fill
/// stays a runtime op, so a large one is not stored in the weights.
fn eval_constant_of_shape(node: &RawNode) -> Option<(TensorData, ArgType)> {
    if !node.outputs[0].ty.is_shape() {
        return None;
    }
    let shape = node.inputs[0]
        .value()?
        .to_i64_vec()
        .ok()?
        .into_iter()
        .map(|d| usize::try_from(d).ok())
        .collect::<Option<Vec<_>>>()?;
    let value = match node.attrs.get("value") {
        Some(value) => value.clone().into_tensor().ok()?,
        None => TensorData::new(vec![0f32], vec![1]),
    };
    if value.bytes().len() != value.dtype().size() {
        return None;
    }
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .filter(|&n| n <= MAX_FOLDED_FILL_ELEMENTS)?;

    let bytes = value.bytes().repeat(numel);
    let output_ty = ArgType::Tensor(crate::ir::TensorType {
        dtype: value.dtype(),
        rank: shape.len(),
        static_shape: Some(shape.iter().map(|&d| Some(d)).collect()),
    });
    Some((
        TensorData::from_bytes_vec(bytes, shape, value.dtype()),
        output_ty,
    ))
}

/// Evaluate Transpose by permuting the constant data (default: reverse the axes).
fn eval_transpose(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let data = node.inputs[0].value()?;
    let in_shape = data.shape().to_vec();
    let rank = in_shape.len();
    let perm = match node.attrs.get("perm") {
        Some(perm) => perm
            .clone()
            .into_i64s()
            .ok()?
            .into_iter()
            .map(|p| usize::try_from(p).ok().filter(|&p| p < rank))
            .collect::<Option<Vec<_>>>()?,
        None => (0..rank).rev().collect(),
    };
    let mut sorted = perm.clone();
    sorted.sort_unstable();
    if sorted != (0..rank).collect::<Vec<_>>() {
        return None;
    }

    let elem_size = data.dtype().size();
    let numel: usize = in_shape.iter().product();
    if data.bytes().len() != numel * elem_size {
        return None;
    }
    let mut in_strides = vec![1; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        in_strides[d] = in_strides[d + 1] * in_shape[d + 1];
    }
    let out_shape: Vec<usize> = perm.iter().map(|&p| in_shape[p]).collect();

    // Walk the output in row-major order, reading each element from its input position
    let mut bytes = Vec::with_capacity(data.bytes().len());
    let mut index = vec![0; rank];
    for _ in 0..numel {
        let src: usize = index
            .iter()
            .zip(&perm)
            .map(|(&i, &p)| i * in_strides[p])
            .sum();
        bytes.extend_from_slice(&data.bytes()[src * elem_size..(src + 1) * elem_size]);
        for d in (0..rank).rev() {
            index[d] += 1;
            if index[d] < out_shape[d] {
                break;
            }
            index[d] = 0;
        }
    }

    let output_ty = ArgType::Tensor(crate::ir::TensorType {
        dtype: data.dtype(),
        rank,
        static_shape: Some(out_shape.iter().map(|&d| Some(d)).collect()),
    });
    Some((
        TensorData::from_bytes_vec(bytes, out_shape, data.dtype()),
        output_ty,
    ))
}

/// Evaluate Unsqueeze/Squeeze/Reshape by reshaping the constant data.
///
/// First tries the already-inferred output type. If that's not available (e.g., running
/// before type inference), computes the target shape from operation parameters directly.
fn eval_reshape(node: &RawNode) -> Option<(TensorData, ArgType)> {
    let data = node.inputs[0].value()?;

    // Try to get target shape from already-inferred output type
    let target_shape = match &node.outputs[0].ty {
        ArgType::Tensor(t) if t.static_shape.is_some() => {
            let static_shape = t.static_shape.as_ref()?;
            static_shape.iter().copied().collect::<Option<Vec<_>>>()
        }
        ArgType::ScalarTensor(_) | ArgType::ScalarNative(_) => Some(vec![]),
        ArgType::Shape(len) => Some(vec![*len]),
        _ => None,
    };

    // If output type doesn't have shape, compute from operation parameters
    let target_shape = target_shape.or_else(|| compute_reshape_target(node, &data))?;

    // Verify element count matches
    let src_elems: usize = if data.shape().is_empty() {
        1
    } else {
        data.shape().iter().product()
    };
    let dst_elems: usize = if target_shape.is_empty() {
        1
    } else {
        target_shape.iter().product()
    };
    if src_elems != dst_elems {
        return None;
    }

    let output_ty = ArgType::Tensor(crate::ir::TensorType {
        dtype: data.dtype(),
        rank: target_shape.len(),
        static_shape: Some(target_shape.iter().map(|&d| Some(d)).collect()),
    });

    let result = TensorData::from_bytes_vec(data.bytes().to_vec(), target_shape, data.dtype());
    Some((result, output_ty))
}

/// Compute target shape for Unsqueeze/Squeeze/Reshape from operation parameters.
///
/// This is the fallback path used when output types haven't been inferred yet
/// (e.g., during early constant folding before type inference).
fn compute_reshape_target(node: &RawNode, data: &TensorData) -> Option<Vec<usize>> {
    match node.node_type {
        NodeType::Unsqueeze => {
            // Get axes from attributes (opset < 13) or from input (opset >= 13)
            let axes = if let Some(attr) = node.attrs.get("axes") {
                attr.clone().into_i64s().ok()?
            } else {
                node.inputs.get(1)?.value()?.to_i64_vec().ok()?
            };

            let output_rank = data.shape().len() + axes.len();
            let output_rank_i64 = output_rank as i64;
            let mut result = data.shape().to_vec();
            let mut sorted_axes: Vec<usize> = axes
                .iter()
                .map(|&a| {
                    let normalized = if a < 0 { output_rank_i64 + a } else { a };
                    if normalized < 0 || normalized >= output_rank_i64 {
                        None
                    } else {
                        Some(normalized as usize)
                    }
                })
                .collect::<Option<Vec<_>>>()?;
            sorted_axes.sort();
            for &ax in &sorted_axes {
                if ax > result.len() {
                    return None;
                }
                result.insert(ax, 1);
            }
            Some(result)
        }
        NodeType::Squeeze => {
            // Get axes from attributes (opset < 13) or from input (opset >= 13)
            let axes = if let Some(attr) = node.attrs.get("axes") {
                attr.clone().into_i64s().ok()?
            } else if let Some(axes_input) = node.inputs.get(1) {
                axes_input.value()?.to_i64_vec().ok()?
            } else {
                // Default: squeeze all dims with size 1
                let squeezed: Vec<usize> =
                    data.shape().iter().copied().filter(|&d| d != 1).collect();
                return Some(squeezed);
            };

            let rank = data.shape().len() as i64;
            let mut axes_set: Vec<usize> = axes
                .iter()
                .map(|&a| {
                    if a < 0 {
                        (rank + a) as usize
                    } else {
                        a as usize
                    }
                })
                .collect();
            axes_set.sort();
            Some(
                data.shape()
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !axes_set.contains(i))
                    .map(|(_, &d)| d)
                    .collect(),
            )
        }
        NodeType::Reshape => {
            // Read target shape from the second input (opset >= 5)
            let shape_data = node.inputs.get(1)?.value()?;
            let shape_vals = shape_data.to_i64_vec().ok()?;
            let src_elems: usize = if data.shape().is_empty() {
                1
            } else {
                data.shape().iter().product()
            };
            // Resolve -1 dimension (at most one allowed)
            let mut result = Vec::with_capacity(shape_vals.len());
            let mut neg_idx = None;
            let mut known_product: usize = 1;
            for (i, &v) in shape_vals.iter().enumerate() {
                if v == -1 {
                    if neg_idx.is_some() {
                        return None; // multiple -1s
                    }
                    neg_idx = Some(i);
                    result.push(0); // placeholder
                } else if v == 0 {
                    // 0 means "copy from input" per ONNX spec
                    let dim = *data.shape().get(i)?;
                    known_product *= dim;
                    result.push(dim);
                } else if v > 0 {
                    known_product *= v as usize;
                    result.push(v as usize);
                } else {
                    return None; // invalid negative value
                }
            }
            if let Some(idx) = neg_idx {
                if known_product == 0 {
                    return None;
                }
                result[idx] = src_elems / known_product;
            }
            Some(result)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::AttributeValue;
    use crate::simplify::tests::arg;
    use crate::tensor_store::{TensorDataRef, TensorStore, ValueStore};

    fn test_state() -> Rc<RefCell<GraphState>> {
        Rc::new(RefCell::new(GraphState::new(&[], &[], Vec::new(), &[])))
    }

    fn const_i64_scalar(name: &str, value: i64) -> Argument {
        Argument::from_const_i64(name, value)
    }

    fn const_i64_vec(name: &str, values: &[i64]) -> Argument {
        Argument::from_const_i64_shape(name, values)
    }

    fn const_f32_scalar(name: &str, value: f32) -> Argument {
        let bytes = bytes::Bytes::copy_from_slice(&value.to_ne_bytes());
        let data_ref = TensorDataRef::new(bytes, vec![], DType::F32);
        let mut store = TensorStore::new();
        let id = store.store(data_ref);
        let mut constant_map = std::collections::HashMap::new();
        constant_map.insert(name.to_string(), id);
        let value_store = ValueStore::new(
            std::sync::Arc::new(store),
            std::sync::Arc::new(constant_map),
        );
        Argument {
            name: name.to_string(),
            ty: ArgType::ScalarNative(DType::F32),
            value_source: ValueSource::Constant,
            value_store: Some(value_store),
        }
    }

    fn raw_node(
        name: &str,
        node_type: NodeType,
        inputs: Vec<Argument>,
        outputs: Vec<Argument>,
    ) -> RawNode {
        RawNode {
            custom_identity: None,
            node_type,
            name: name.to_string(),
            inputs,
            outputs,
            attrs: Attributes::new(),
        }
    }

    fn raw_node_with_attrs(
        name: &str,
        node_type: NodeType,
        inputs: Vec<Argument>,
        outputs: Vec<Argument>,
        attrs: Attributes,
    ) -> RawNode {
        RawNode {
            custom_identity: None,
            node_type,
            name: name.to_string(),
            inputs,
            outputs,
            attrs,
        }
    }

    fn scalar_out(name: &str, dtype: DType) -> Argument {
        Argument {
            name: name.to_string(),
            ty: ArgType::ScalarNative(dtype),
            value_source: ValueSource::Dynamic,
            value_store: None,
        }
    }

    fn shape_out(name: &str, len: usize) -> Argument {
        Argument {
            name: name.to_string(),
            ty: ArgType::Shape(len),
            value_source: ValueSource::Dynamic,
            value_store: None,
        }
    }

    #[test]
    fn test_add_i64_constants_folded() {
        let nodes = vec![raw_node(
            "add",
            NodeType::Add,
            vec![const_i64_scalar("a", 3), const_i64_scalar("b", 4)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        let n = &result[0];
        assert_eq!(n.node_type, NodeType::Constant);
        let val = n.inputs[0].value().unwrap().scalar_i64().unwrap();
        assert_eq!(val, 7);
    }

    #[test]
    fn test_mul_i64_constants_folded() {
        let nodes = vec![raw_node(
            "mul",
            NodeType::Mul,
            vec![const_i64_scalar("a", 3), const_i64_scalar("b", 4)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        let n = &result[0];
        assert_eq!(n.node_type, NodeType::Constant);
        let val = n.inputs[0].value().unwrap().scalar_i64().unwrap();
        assert_eq!(val, 12);
    }

    #[test]
    fn test_div_by_zero_not_folded() {
        let nodes = vec![raw_node(
            "div",
            NodeType::Div,
            vec![const_i64_scalar("a", 10), const_i64_scalar("b", 0)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Div);
    }

    #[test]
    fn test_binary_f32_folded() {
        let nodes = vec![raw_node(
            "add",
            NodeType::Add,
            vec![const_f32_scalar("a", 1.5), const_f32_scalar("b", 2.5)],
            vec![scalar_out("out", DType::F32)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        let n = &result[0];
        assert_eq!(n.node_type, NodeType::Constant);
        let val = n.inputs[0].value().unwrap().scalar_f32().unwrap();
        assert!((val - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_scalar_broadcast_folded() {
        // scalar(2) * [3, 4, 5] -> [6, 8, 10]
        let nodes = vec![raw_node(
            "mul",
            NodeType::Mul,
            vec![const_i64_scalar("a", 2), const_i64_vec("b", &[3, 4, 5])],
            vec![shape_out("out", 3)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        let n = &result[0];
        assert_eq!(n.node_type, NodeType::Constant);
        let vals = n.inputs[0].value().unwrap().to_i64_vec().unwrap();
        assert_eq!(vals, vec![6, 8, 10]);
    }

    #[test]
    fn test_neg_folded() {
        let nodes = vec![raw_node(
            "neg",
            NodeType::Neg,
            vec![const_i64_scalar("a", 5)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        let n = &result[0];
        assert_eq!(n.node_type, NodeType::Constant);
        let val = n.inputs[0].value().unwrap().scalar_i64().unwrap();
        assert_eq!(val, -5);
    }

    #[test]
    fn test_concat_folded() {
        let nodes = vec![raw_node_with_attrs(
            "concat",
            NodeType::Concat,
            vec![const_i64_vec("a", &[1, 2]), const_i64_vec("b", &[3, 4, 5])],
            vec![shape_out("out", 5)],
            [("axis".to_string(), AttributeValue::Int64(0))]
                .into_iter()
                .collect(),
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        let n = &result[0];
        assert_eq!(n.node_type, NodeType::Constant);
        let vals = n.inputs[0].value().unwrap().to_i64_vec().unwrap();
        assert_eq!(vals, vec![1, 2, 3, 4, 5]);
        // The inferred output is Shape(5), so the folded constant keeps it
        assert_eq!(n.outputs[0].ty, ArgType::Shape(5));
    }

    #[test]
    fn test_squeeze_to_scalar_keeps_scalar_type() {
        let nodes = vec![raw_node(
            "squeeze",
            NodeType::Squeeze,
            vec![const_i64_vec("dim", &[3])],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        let n = &result[0];
        assert_eq!(n.node_type, NodeType::Constant);
        assert_eq!(n.inputs[0].value().unwrap().to_i64_vec().unwrap(), vec![3]);
        assert_eq!(n.outputs[0].ty, ArgType::ScalarNative(DType::I64));
    }

    #[test]
    fn test_dynamic_input_not_folded() {
        let nodes = vec![raw_node(
            "add",
            NodeType::Add,
            vec![arg("dynamic_x"), const_i64_scalar("b", 4)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Add);
    }

    #[test]
    fn test_downstream_refs_updated() {
        // Mul(const_3, const_4) -> const_12, then a downstream Add uses it
        let nodes = vec![
            raw_node(
                "mul",
                NodeType::Mul,
                vec![const_i64_scalar("a", 3), const_i64_scalar("b", 4)],
                vec![scalar_out("mul_out", DType::I64)],
            ),
            raw_node(
                "add",
                NodeType::Add,
                vec![scalar_out("mul_out", DType::I64), arg("x")],
                vec![arg("add_out")],
            ),
        ];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);

        // The mul should be folded
        assert_eq!(result[0].node_type, NodeType::Constant);

        // The add's first input should now be Constant with value_store
        let add_node = &result[1];
        assert_eq!(add_node.inputs[0].value_source, ValueSource::Constant);
        let val = add_node.inputs[0].value().unwrap().scalar_i64().unwrap();
        assert_eq!(val, 12);
    }

    #[test]
    fn test_cast_i64_to_f32() {
        let nodes = vec![raw_node(
            "cast",
            NodeType::Cast,
            vec![const_i64_scalar("a", 3)],
            vec![scalar_out("out", DType::F32)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Constant);
        let val = result[0].inputs[0].value().unwrap().scalar_f32().unwrap();
        assert!((val - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_cast_f32_to_i64() {
        let nodes = vec![raw_node(
            "cast",
            NodeType::Cast,
            vec![const_f32_scalar("a", 7.9)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Constant);
        let val = result[0].inputs[0].value().unwrap().scalar_i64().unwrap();
        assert_eq!(val, 7); // truncation
    }

    #[test]
    fn test_cast_same_dtype_noop() {
        let nodes = vec![raw_node(
            "cast",
            NodeType::Cast,
            vec![const_i64_scalar("a", 42)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Constant);
        let val = result[0].inputs[0].value().unwrap().scalar_i64().unwrap();
        assert_eq!(val, 42);
    }

    #[test]
    fn test_sqrt_f32() {
        let nodes = vec![raw_node(
            "sqrt",
            NodeType::Sqrt,
            vec![const_f32_scalar("a", 9.0)],
            vec![scalar_out("out", DType::F32)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Constant);
        let val = result[0].inputs[0].value().unwrap().scalar_f32().unwrap();
        assert!((val - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_sqrt_i64_not_folded() {
        // Sqrt on integer is not supported
        let nodes = vec![raw_node(
            "sqrt",
            NodeType::Sqrt,
            vec![const_i64_scalar("a", 9)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Sqrt);
    }

    /// Helper to create a constant f32 tensor argument with a given shape.
    fn const_f32_tensor(name: &str, values: &[f32], shape: Vec<usize>) -> Argument {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let data_ref = TensorDataRef::new(
            bytes::Bytes::copy_from_slice(&bytes),
            shape.clone(),
            DType::F32,
        );
        let mut store = TensorStore::new();
        let id = store.store(data_ref);
        let mut constant_map = std::collections::HashMap::new();
        constant_map.insert(name.to_string(), id);
        let value_store = ValueStore::new(
            std::sync::Arc::new(store),
            std::sync::Arc::new(constant_map),
        );
        Argument {
            name: name.to_string(),
            ty: ArgType::Tensor(crate::ir::TensorType {
                dtype: DType::F32,
                rank: shape.len(),
                static_shape: Some(shape.iter().map(|&d| Some(d)).collect()),
            }),
            value_source: ValueSource::Constant,
            value_store: Some(value_store),
        }
    }

    /// Helper to create a dynamic tensor output argument.
    fn dynamic_tensor_out(name: &str, dtype: DType, rank: usize) -> Argument {
        Argument {
            name: name.to_string(),
            ty: ArgType::Tensor(crate::ir::TensorType {
                dtype,
                rank,
                static_shape: None,
            }),
            value_source: ValueSource::Dynamic,
            value_store: None,
        }
    }

    #[test]
    fn test_slice_axis0_2d_attr() {
        // Slice a [4, 2] f32 tensor along axis 0 from index 1 to 3
        // Input: [[1,2], [3,4], [5,6], [7,8]]
        // Expected output: [[3,4], [5,6]]
        let input = const_f32_tensor("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![4, 2]);

        let nodes = vec![raw_node_with_attrs(
            "slice",
            NodeType::Slice,
            vec![input],
            vec![dynamic_tensor_out("out", DType::F32, 2)],
            [
                ("starts".to_string(), AttributeValue::Int64s(vec![1])),
                ("ends".to_string(), AttributeValue::Int64s(vec![3])),
                ("axes".to_string(), AttributeValue::Int64s(vec![0])),
            ]
            .into_iter()
            .collect(),
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Constant);

        let data = result[0].inputs[0].value().unwrap();
        assert_eq!(data.shape().to_vec(), vec![2, 2]);
        let vals = data.to_f64_vec().unwrap();
        assert_eq!(vals, vec![3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_slice_then_concat_then_unsqueeze_cascade() {
        // Simulates PyTorch GRU weight rearrangement pattern:
        // Slice constant -> Concat sliced results -> Unsqueeze
        let input = const_f32_tensor("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![6, 1]);
        let state = test_state();

        let nodes = vec![
            raw_node_with_attrs(
                "slice1",
                NodeType::Slice,
                vec![input.clone()],
                vec![dynamic_tensor_out("slice_out", DType::F32, 2)],
                [
                    ("starts".to_string(), AttributeValue::Int64s(vec![3])),
                    ("ends".to_string(), AttributeValue::Int64s(vec![6])),
                    ("axes".to_string(), AttributeValue::Int64s(vec![0])),
                ]
                .into_iter()
                .collect(),
            ),
            raw_node_with_attrs(
                "slice2",
                NodeType::Slice,
                vec![input],
                vec![dynamic_tensor_out("slice2_out", DType::F32, 2)],
                [
                    ("starts".to_string(), AttributeValue::Int64s(vec![0])),
                    ("ends".to_string(), AttributeValue::Int64s(vec![3])),
                    ("axes".to_string(), AttributeValue::Int64s(vec![0])),
                ]
                .into_iter()
                .collect(),
            ),
            raw_node_with_attrs(
                "concat1",
                NodeType::Concat,
                vec![
                    dynamic_tensor_out("slice_out", DType::F32, 2),
                    dynamic_tensor_out("slice2_out", DType::F32, 2),
                ],
                vec![dynamic_tensor_out("concat_out", DType::F32, 2)],
                [("axis".to_string(), AttributeValue::Int64(0))]
                    .into_iter()
                    .collect(),
            ),
            raw_node_with_attrs(
                "unsqueeze1",
                NodeType::Unsqueeze,
                vec![dynamic_tensor_out("concat_out", DType::F32, 2)],
                vec![dynamic_tensor_out("unsqueeze_out", DType::F32, 3)],
                [("axes".to_string(), AttributeValue::Int64s(vec![0]))]
                    .into_iter()
                    .collect(),
            ),
        ];

        // Run targeted early folding with cascade
        let mut folded = nodes;
        for _ in 0..5 {
            let before = folded
                .iter()
                .filter(|n| n.node_type == NodeType::Constant)
                .count();
            folded = fold_weight_rearrangements(folded, &state);
            if folded
                .iter()
                .filter(|n| n.node_type == NodeType::Constant)
                .count()
                == before
            {
                break;
            }
        }

        // All 4 nodes should be folded to constants
        assert_eq!(folded[0].node_type, NodeType::Constant);
        assert_eq!(folded[1].node_type, NodeType::Constant);
        assert_eq!(folded[2].node_type, NodeType::Constant);
        assert_eq!(folded[3].node_type, NodeType::Constant);

        // Verify the final unsqueeze result: [4,5,6,1,2,3] unsqueezed to [1,6,1]
        let data = folded[3].inputs[0].value().unwrap();
        assert_eq!(data.shape().to_vec(), vec![1, 6, 1]);
        let vals = data.to_f64_vec().unwrap();
        assert_eq!(vals, vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_slice_negative_index() {
        // Slice [4, 2] from starts=[-2] ends=[i64::MAX] => rows [2:4]
        let input = const_f32_tensor("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![4, 2]);
        let nodes = vec![raw_node_with_attrs(
            "slice",
            NodeType::Slice,
            vec![input],
            vec![dynamic_tensor_out("out", DType::F32, 2)],
            [
                ("starts".to_string(), AttributeValue::Int64s(vec![-2])),
                ("ends".to_string(), AttributeValue::Int64s(vec![i64::MAX])),
                ("axes".to_string(), AttributeValue::Int64s(vec![0])),
            ]
            .into_iter()
            .collect(),
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Constant);

        let data = result[0].inputs[0].value().unwrap();
        assert_eq!(data.shape().to_vec(), vec![2, 2]);
        let vals = data.to_f64_vec().unwrap();
        assert_eq!(vals, vec![5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn test_slice_opset10_input_based() {
        // Opset >= 10: starts/ends/axes come from input tensors, not attributes
        let input = const_f32_tensor("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        let starts = const_i64_vec("starts", &[1]);
        let ends = const_i64_vec("ends", &[3]);
        let axes = const_i64_vec("axes", &[0]);

        let nodes = vec![raw_node(
            "slice",
            NodeType::Slice,
            vec![input, starts, ends, axes],
            vec![dynamic_tensor_out("out", DType::F32, 2)],
        )];

        let state = test_state();
        let result = fold_constants(nodes, &mut [], &state);
        assert_eq!(result[0].node_type, NodeType::Constant);

        let data = result[0].inputs[0].value().unwrap();
        assert_eq!(data.shape().to_vec(), vec![2, 2]);
        let vals = data.to_f64_vec().unwrap();
        assert_eq!(vals, vec![3.0, 4.0, 5.0, 6.0]);
    }

    /// Fold a single Slice of a [3, 2] f32 constant along axis 0 with the given step.
    fn fold_stepped_slice(start: i64, end: i64, step: i64) -> Vec<f64> {
        let input = const_f32_tensor("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]);
        let nodes = vec![raw_node(
            "slice",
            NodeType::Slice,
            vec![
                input,
                const_i64_vec("starts", &[start]),
                const_i64_vec("ends", &[end]),
                const_i64_vec("axes", &[0]),
                const_i64_vec("steps", &[step]),
            ],
            vec![dynamic_tensor_out("out", DType::F32, 2)],
        )];

        let result = fold_constants(nodes, &mut [], &test_state());
        assert_eq!(result[0].node_type, NodeType::Constant);
        result[0].inputs[0].value().unwrap().to_f64_vec().unwrap()
    }

    #[test]
    fn test_slice_negative_step_reverses_rows() {
        // x[::-1] as exported by PyTorch: start -1, end -2^62
        assert_eq!(
            fold_stepped_slice(-1, -(1 << 62), -1),
            vec![5.0, 6.0, 3.0, 4.0, 1.0, 2.0]
        );
        assert_eq!(fold_stepped_slice(2, 0, -2), vec![5.0, 6.0]);
    }

    #[test]
    fn test_slice_step_two() {
        assert_eq!(fold_stepped_slice(0, i64::MAX, 2), vec![1.0, 2.0, 5.0, 6.0]);
    }

    #[test]
    fn test_slice_negative_step_on_empty_axis_not_folded() {
        let input = const_f32_tensor("w", &[], vec![0, 2]);
        let nodes = vec![raw_node(
            "slice",
            NodeType::Slice,
            vec![
                input,
                const_i64_vec("starts", &[-1]),
                const_i64_vec("ends", &[-(1 << 62)]),
                const_i64_vec("axes", &[0]),
                const_i64_vec("steps", &[-1]),
            ],
            vec![dynamic_tensor_out("out", DType::F32, 2)],
        )];

        let result = fold_constants(nodes, &mut [], &test_state());
        assert_eq!(result[0].node_type, NodeType::Slice);
    }

    #[test]
    fn test_transpose_constant() {
        let input = const_f32_tensor("w", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        let nodes = vec![raw_node_with_attrs(
            "transpose",
            NodeType::Transpose,
            vec![input],
            vec![dynamic_tensor_out("out", DType::F32, 2)],
            [("perm".to_string(), AttributeValue::Int64s(vec![1, 0]))]
                .into_iter()
                .collect(),
        )];

        let result = fold_constants(nodes, &mut [], &test_state());
        assert_eq!(result[0].node_type, NodeType::Constant);
        let data = result[0].inputs[0].value().unwrap();
        assert_eq!(data.shape().to_vec(), vec![3, 2]);
        assert_eq!(
            data.to_f64_vec().unwrap(),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn test_transpose_constant_default_perm_reverses_axes() {
        // [1, 2, 3] -> [3, 2, 1]: out[k, j, 0] = in[0, j, k]
        let values: Vec<f32> = (0..6).map(|v| v as f32).collect();
        let input = const_f32_tensor("w", &values, vec![1, 2, 3]);
        let nodes = vec![raw_node(
            "transpose",
            NodeType::Transpose,
            vec![input],
            vec![dynamic_tensor_out("out", DType::F32, 3)],
        )];

        let result = fold_constants(nodes, &mut [], &test_state());
        let data = result[0].inputs[0].value().unwrap();
        assert_eq!(data.shape().to_vec(), vec![3, 2, 1]);
        assert_eq!(
            data.to_f64_vec().unwrap(),
            vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
    }

    fn constant_of_shape_node(shape: &[i64], output: Argument) -> RawNode {
        raw_node_with_attrs(
            "cos",
            NodeType::ConstantOfShape,
            vec![const_i64_vec("shape", shape)],
            vec![output],
            [(
                "value".to_string(),
                AttributeValue::Tensor(TensorData::new(vec![7i64], vec![1])),
            )]
            .into_iter()
            .collect(),
        )
    }

    #[test]
    fn test_constant_of_shape_shape_output() {
        let mut output = dynamic_tensor_out("out", DType::I64, 1);
        output.ty = ArgType::Shape(3);
        let nodes = vec![constant_of_shape_node(&[3], output)];

        let result = fold_constants(nodes, &mut [], &test_state());
        assert_eq!(result[0].node_type, NodeType::Constant);
        assert_eq!(result[0].outputs[0].ty, ArgType::Shape(3));
        let data = result[0].inputs[0].value().unwrap();
        assert_eq!(data.to_i64_vec().unwrap(), vec![7, 7, 7]);
    }

    #[test]
    fn test_constant_of_shape_oversized_fill_not_folded() {
        // A model can claim a Shape output of any length; that must not allocate it
        let mut output = dynamic_tensor_out("out", DType::I64, 1);
        output.ty = ArgType::Shape(1_000_000_000);
        let nodes = vec![constant_of_shape_node(&[1_000_000_000], output)];

        let result = fold_constants(nodes, &mut [], &test_state());
        assert_eq!(result[0].node_type, NodeType::ConstantOfShape);
    }

    #[test]
    fn test_constant_of_shape_tensor_output_not_folded() {
        // A tensor fill stays a runtime op rather than becoming stored data
        let nodes = vec![constant_of_shape_node(
            &[2, 2],
            dynamic_tensor_out("out", DType::I64, 2),
        )];

        let result = fold_constants(nodes, &mut [], &test_state());
        assert_eq!(result[0].node_type, NodeType::ConstantOfShape);
    }

    #[test]
    fn test_weight_rearrangement_skips_arithmetic() {
        // fold_weight_rearrangements should NOT fold Add even with constant inputs
        let nodes = vec![raw_node(
            "add",
            NodeType::Add,
            vec![const_i64_scalar("a", 3), const_i64_scalar("b", 4)],
            vec![scalar_out("out", DType::I64)],
        )];

        let state = test_state();
        let result = fold_weight_rearrangements(nodes, &state);
        assert_eq!(
            result[0].node_type,
            NodeType::Add,
            "arithmetic ops must not be folded"
        );
    }
    #[test]
    fn early_fold_keeps_runtime_size_and_folds_constant_condition() {
        let input = Argument::new(
            "input",
            ArgType::Tensor(crate::ir::TensorType {
                dtype: DType::F32,
                rank: 2,
                static_shape: Some(vec![Some(2), Some(3)]),
            }),
        );
        let size = raw_node(
            "size",
            NodeType::Size,
            vec![input],
            vec![scalar_out("count", DType::I64)],
        );
        let result = fold_weight_rearrangements(vec![size], &test_state());
        assert_eq!(result[0].node_type, NodeType::Size);
        let equal = raw_node(
            "equal",
            NodeType::Equal,
            vec![const_i64_scalar("a", 6), const_i64_scalar("b", 6)],
            vec![scalar_out(
                "condition",
                DType::Bool(crate::ir::BoolStore::Native),
            )],
        );
        let result = fold_weight_rearrangements(vec![equal], &test_state());
        assert_eq!(
            result[0].outputs[0]
                .value()
                .unwrap()
                .as_slice::<bool>()
                .unwrap(),
            &[true]
        );
    }

    #[test]
    fn early_fold_preserves_dynamic_size_and_float_comparison() {
        let input = Argument::new(
            "input",
            ArgType::Tensor(crate::ir::TensorType {
                dtype: DType::F32,
                rank: 2,
                static_shape: Some(vec![None, Some(3)]),
            }),
        );
        let size = raw_node(
            "size",
            NodeType::Size,
            vec![input],
            vec![scalar_out("count", DType::I64)],
        );
        let equal = raw_node(
            "equal",
            NodeType::Equal,
            vec![const_f32_scalar("a", 1.1), const_f32_scalar("b", 1.2)],
            vec![scalar_out(
                "condition",
                DType::Bool(crate::ir::BoolStore::Native),
            )],
        );
        let result = fold_weight_rearrangements(vec![size, equal], &test_state());
        assert_eq!(result[0].node_type, NodeType::Size);
        assert_eq!(result[1].node_type, NodeType::Equal);
    }
    #[test]
    fn equal_single_element_tensor_retains_rank() {
        let node = raw_node(
            "equal",
            NodeType::Equal,
            vec![const_i64_vec("a", &[2]), const_i64_vec("b", &[2])],
            vec![scalar_out("out", DType::Bool(crate::ir::BoolStore::Native))],
        );
        let (data, ty) = try_evaluate(&node).unwrap();
        assert_eq!(data.shape().as_slice(), &[1]);
        assert!(matches!(ty, ArgType::Tensor(t) if t.rank == 1));
    }
    #[test]
    fn size_uses_constant_data_dimensions() {
        let size = raw_node(
            "size",
            NodeType::Size,
            vec![const_i64_vec("input", &[2, 3, 4])],
            vec![scalar_out("count", DType::I64)],
        );
        let (data, _) = try_evaluate(&size).unwrap();
        assert_eq!(data.to_i64_vec().unwrap(), vec![3]);
    }

    #[test]
    fn equal_shape_outputs_use_integer_boolean_storage() {
        for (rhs, expected) in [(2, 1), (3, 0)] {
            let node = raw_node(
                "equal",
                NodeType::Equal,
                vec![const_i64_vec("a", &[2]), const_i64_vec("b", &[rhs])],
                vec![Argument::new("out", ArgType::Shape(1))],
            );
            let (data, ty) = try_evaluate(&node).unwrap();
            assert_eq!(data.to_i64_vec().unwrap(), vec![expected]);
            assert!(matches!(ty, ArgType::Shape(1)));
        }
    }

    fn bool_tensor_out(name: &str, rank: usize) -> Argument {
        dynamic_tensor_out(name, DType::Bool(crate::ir::BoolStore::Native), rank)
    }

    #[test]
    fn equal_constant_vectors_folded() {
        for rhs in [const_i64_vec("b", &[-1, -1, -1]), const_i64_scalar("b", -1)] {
            let node = raw_node(
                "equal",
                NodeType::Equal,
                vec![const_i64_vec("a", &[2, -1, -1]), rhs],
                vec![bool_tensor_out("out", 1)],
            );
            let (data, ty) = try_evaluate(&node).unwrap();
            assert_eq!(data.shape().as_slice(), &[3]);
            assert_eq!(data.as_slice::<bool>().unwrap(), &[false, true, true]);
            assert!(matches!(ty, ArgType::Tensor(t) if t.static_shape == Some(vec![Some(3)])));
        }
    }

    #[test]
    fn equal_general_broadcast_not_folded() {
        let node = raw_node(
            "equal",
            NodeType::Equal,
            vec![const_i64_vec("a", &[1, 2]), const_i64_vec("b", &[1, 2, 3])],
            vec![bool_tensor_out("out", 1)],
        );
        assert!(try_evaluate(&node).is_none());
    }

    /// `Where(Equal(sizes, -1), 1, sizes)`, the -1 fixup torch.onnx.export emits for expand.
    fn minus_one_fixup(sizes: Argument) -> Vec<RawNode> {
        vec![
            raw_node(
                "equal",
                NodeType::Equal,
                vec![sizes.clone(), const_i64_vec("negs", &[-1, -1, -1])],
                vec![bool_tensor_out("is_neg", 1)],
            ),
            raw_node(
                "where",
                NodeType::Where,
                vec![
                    bool_tensor_out("is_neg", 1),
                    const_i64_vec("ones", &[1, 1, 1]),
                    sizes,
                ],
                vec![dynamic_tensor_out("shape", DType::I64, 1)],
            ),
        ]
    }

    #[test]
    fn where_on_constant_equal_folded() {
        let state = test_state();
        let nodes = minus_one_fixup(const_i64_vec("sizes", &[2, -1, -1]));
        // Equal folds first; Where sees its constant mask on the next iteration
        let nodes = fold_constants(nodes, &mut [], &state);
        let nodes = fold_constants(nodes, &mut [], &state);
        assert_eq!(nodes[1].node_type, NodeType::Constant);
        let shape = nodes[1].outputs[0].value().unwrap();
        assert_eq!(shape.to_i64_vec().unwrap(), vec![2, 1, 1]);
    }

    #[test]
    fn where_on_runtime_sizes_not_folded() {
        let state = test_state();
        let nodes = minus_one_fixup(dynamic_tensor_out("sizes", DType::I64, 1));
        let nodes = fold_constants(nodes, &mut [], &state);
        let nodes = fold_constants(nodes, &mut [], &state);
        assert_eq!(nodes[0].node_type, NodeType::Equal);
        assert_eq!(nodes[1].node_type, NodeType::Where);
    }

    #[test]
    fn where_reads_shape_typed_condition() {
        // Shape comparisons store their booleans as int64
        let node = raw_node(
            "where",
            NodeType::Where,
            vec![
                const_i64_vec("cond", &[0, 1]),
                const_i64_vec("x", &[1, 1]),
                const_i64_vec("y", &[4, -1]),
            ],
            vec![shape_out("out", 2)],
        );
        let (data, ty) = try_evaluate(&node).unwrap();
        assert_eq!(data.to_i64_vec().unwrap(), vec![4, 1]);
        assert!(matches!(ty, ArgType::Shape(2)));
    }
}
