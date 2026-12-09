//! Phase 1: Initialization
//!
//! Creates GraphState from ONNX proto structures and processes initializers into Constant nodes.

use std::{cell::RefCell, path::Path, rc::Rc};

use crate::{graph_state::GraphState, ir::NodeType, ir::OuterScopeTypes, protos::GraphProto};

/// Initialize GraphState with optional shared name registry, outer scope types, and base path
///
/// The `outer_scope` map provides types for values that the graph references
/// from parent graphs (for subgraphs in If/Loop/Scan nodes).
///
/// The `base_path` is the directory containing the ONNX file, used for resolving
/// external tensor data paths (for models >2GB).
///
/// Fails when an initializer's data does not match its declared shape and dtype.
pub(crate) fn initialize_from_graph_with_registry_and_outer_scope(
    graph: &GraphProto,
    name_registry: Option<crate::graph_state::NameRegistry>,
    outer_scope: OuterScopeTypes,
    base_path: Option<&Path>,
) -> Result<Rc<RefCell<GraphState>>, String> {
    let initializers = crate::graph_state::convert_initializers(&graph.initializer, base_path)?;
    check_input_dtypes(graph)?;
    let state = GraphState::new_with_registry_and_outer_scope(
        &graph.input,
        &graph.output,
        initializers,
        &graph.value_info,
        name_registry,
        outer_scope,
        base_path,
    );

    let state_rc = Rc::new(RefCell::new(state));

    // Attach value_store to initializer constant nodes
    {
        let mut state = state_rc.borrow_mut();
        let value_store = state.build_value_store();
        for node in &mut state.processed_nodes {
            if node.node_type == NodeType::Constant {
                for arg in &mut node.inputs {
                    arg.set_value_store(value_store.clone());
                }
                for arg in &mut node.outputs {
                    arg.set_value_store(value_store.clone());
                }
            }
        }
    }

    Ok(state_rc)
}

/// Fails when a graph input declares an element type that has no Burn equivalent
/// (e.g. INT4 or FLOAT8E4M3FN).
///
/// Untyped inputs take their type from the outer scope or later inference, but an
/// input whose declared type cannot be converted must not be treated as untyped:
/// it would silently become a native f32 scalar.
fn check_input_dtypes(graph: &GraphProto) -> Result<(), String> {
    let initializers: std::collections::HashSet<&str> =
        graph.initializer.iter().map(|t| t.name.as_str()).collect();
    for input in &graph.input {
        if initializers.contains(input.name.as_str()) {
            continue;
        }
        let Some(ty) = input.type_.as_ref() else {
            continue;
        };
        if !ty.has_tensor_type() || ty.tensor_type().elem_type == 0 {
            continue;
        }
        crate::proto_conversion::element_type_from_proto(ty.tensor_type().elem_type)
            .map_err(|e| format!("Graph input '{}': {e}", input.name))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protos::{
        TensorShapeProto, TypeProto, ValueInfoProto,
        tensor_proto::DataType,
        tensor_shape_proto::{Dimension, dimension::Value as DimValue},
        type_proto::{Tensor, Value},
    };

    fn graph_with_input(elem_type: DataType) -> GraphProto {
        let shape = TensorShapeProto {
            dim: vec![Dimension {
                value: Some(DimValue::DimValue(5)),
                ..Default::default()
            }],
            ..Default::default()
        };
        let input = ValueInfoProto {
            name: "x".into(),
            type_: protobuf::MessageField::some(TypeProto {
                value: Some(Value::TensorType(Tensor {
                    elem_type: elem_type as i32,
                    shape: protobuf::MessageField::some(shape),
                    ..Default::default()
                })),
                ..Default::default()
            }),
            ..Default::default()
        };
        GraphProto {
            input: vec![input],
            ..Default::default()
        }
    }

    #[test]
    fn unsupported_input_dtype_is_rejected() {
        let Err(err) = initialize_from_graph_with_registry_and_outer_scope(
            &graph_with_input(DataType::INT4),
            None,
            OuterScopeTypes::default(),
            None,
        ) else {
            panic!("an INT4 input must not be accepted");
        };
        assert!(err.contains("Graph input 'x'"), "{err}");
        assert!(err.contains("INT4"), "{err}");
    }

    #[test]
    fn supported_input_dtype_is_accepted() {
        let state = initialize_from_graph_with_registry_and_outer_scope(
            &graph_with_input(DataType::INT8),
            None,
            OuterScopeTypes::default(),
            None,
        )
        .unwrap();
        assert!(state.borrow().processed_nodes.is_empty());
    }
}
