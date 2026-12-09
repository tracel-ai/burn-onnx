"""ONNX backend wrapper for burn-onnx (Rust codegen inference engine)."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import warnings

import ml_dtypes
import numpy as np
from onnx.backend.base import Backend, BackendRep
from onnx.backend.test.runner import BackendIsNotSupposedToImplementIt

# Path to the runner template project (pre-compiled burn deps).
# In Docker, this is /root/runner. Locally, relative to this file.
RUNNER_DIR = os.environ.get(
    "BURN_RUNNER_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "runner"),
)

# Path to onnx2burn binary.
ONNX2BURN = os.environ.get("ONNX2BURN", "onnx2burn")

# Cargo build timeout (seconds). First build compiles burn deps (~5 min).
# Incremental builds are much faster (~10-30s).
CARGO_TIMEOUT = int(os.environ.get("CARGO_TIMEOUT", "120"))

# Inference timeout per model (seconds).
INFERENCE_TIMEOUT = int(os.environ.get("INFERENCE_TIMEOUT", "60"))


# -- ONNX elem_type constants --
ONNX_FLOAT = 1
ONNX_DOUBLE = 11
ONNX_FLOAT16 = 10
ONNX_INT8 = 3
ONNX_INT16 = 5
ONNX_INT32 = 6
ONNX_INT64 = 7
ONNX_UINT8 = 2
ONNX_BOOL = 9

ONNX_DTYPE_TO_NUMPY = {
    ONNX_FLOAT: np.float32,
    ONNX_DOUBLE: np.float64,
    ONNX_FLOAT16: np.float16,
    ONNX_INT8: np.int8,
    ONNX_INT16: np.int16,
    ONNX_INT32: np.int32,
    ONNX_INT64: np.int64,
    ONNX_UINT8: np.uint8,
    ONNX_BOOL: np.bool_,
}

# Numpy dtype names of tensor inputs the runner's `load_input` understands.
INPUT_TENSOR_DTYPES = {
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool",
}

# Rust DType string from TensorData.dtype debug output -> numpy dtype.
#
# bf16 and f16 are both 2 bytes wide but have different bit layouts, so bf16
# bytes are read with ml_dtypes' bfloat16 (an onnx dependency), never as
# float16.
RUST_DTYPE_TO_NUMPY = {
    "f32": np.float32,
    "f64": np.float64,
    "f16": np.float16,
    "bf16": ml_dtypes.bfloat16,
    "flex32": np.float32,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
    "u64": np.uint64,
    "bool": np.bool_,
}


def _split_top_level(s):
    """Split on commas outside angle brackets and parentheses, dropping blanks."""
    items = []
    depth = 0
    current = []
    for ch in s:
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        if ch == "," and depth == 0:
            items.append("".join(current))
            current = []
        else:
            current.append(ch)
    items.append("".join(current))
    return [item.strip() for item in items if item.strip()]


def _parse_forward_signature(rs_source):
    """Parse the forward() method signature from generated Rust source.

    Returns (params, return_type) where:
      params: list of (name, rust_type_str) excluding &self
      return_type: rust_type_str (may be a tuple like "(Tensor<2>, Tensor<1, Int>)")
    """
    # Large models are partitioned into SubmoduleN structs, each with its own
    # forward(); they come before the Model struct, so search from its impl.
    model_impl = re.search(r"^impl Model \{", rs_source, re.MULTILINE)
    if model_impl:
        rs_source = rs_source[model_impl.start() :]
    # Match across potential line breaks in the signature
    pattern = re.compile(
        r"pub\s+fn\s+forward\s*\(\s*&self\s*,?\s*(.*?)\)\s*->\s*(.+?)\s*\{",
        re.DOTALL,
    )
    m = pattern.search(rs_source)
    if not m:
        raise BackendIsNotSupposedToImplementIt(
            "Could not parse forward() signature from generated code"
        )
    params = []
    for param in _split_top_level(m.group(1)):
        name, ty = param.split(":", 1)
        params.append((name.strip(), ty.strip()))
    return params, m.group(2).strip()


def _parse_return_types(return_str):
    """Parse return type string into a list of individual types.

    "Tensor<4>" -> ["Tensor<4>"]
    "(Tensor<2, Int>, Tensor<1>)" -> ["Tensor<2, Int>", "Tensor<1>"]
    """
    s = return_str.strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1]
    return _split_top_level(s)


def _rust_type_category(ty):
    """Classify a Rust type string.

    Returns one of: "float_tensor", "int_tensor", "bool_tensor",
    "scalar_bool", "scalar" (a numeric native scalar) or "unknown".
    """
    if ty.startswith("Tensor<"):
        if "Bool" in ty:
            return "bool_tensor"
        if "Int" in ty:
            return "int_tensor"
        return "float_tensor"
    if ty == "bool":
        return "scalar_bool"
    if ty in _SCALAR_RUST_TO_NUMPY:
        return "scalar"
    if _SHAPE_ARRAY.fullmatch(ty):
        return "shape"
    return "unknown"


def _tensor_rank(ty):
    """Extract rank N from "Tensor<N>" or "Tensor<N, Int>"."""
    m = re.search(r"Tensor<\s*(\d+)", ty)
    if m:
        return int(m.group(1))
    return None


# Native scalar Rust types the runner can decode with `from_le_bytes`, and the
# numpy dtype the Python side casts each input to before writing it.
_SCALAR_RUST_TO_NUMPY = {
    "f32": np.float32,
    "f64": np.float64,
    "half::f16": np.float16,
    "half::bf16": ml_dtypes.bfloat16,
    "i8": np.int8,
    "i16": np.int16,
    "i32": np.int32,
    "i64": np.int64,
    "u8": np.uint8,
    "u16": np.uint16,
    "u32": np.uint32,
    "u64": np.uint64,
}

# A Shape value (e.g. the output of an ONNX Shape node) is a native `[i64; N]`.
_SHAPE_ARRAY = re.compile(r"\[i64;\s*(\d+)\]")

_TENSOR_KIND_SUFFIX = {
    "float_tensor": "",
    "int_tensor": ", Int",
    "bool_tensor": ", Bool",
}


def _gen_read_input(idx, name, rust_type):
    """Generate Rust code to read one input from the manifest.

    Tensor inputs are loaded from raw bytes in the dtype the test supplied
    (the ONNX input dtype), which is also the dtype the generated forward()
    expects. `load_input` pins that dtype on the device, so nothing depends
    on the device's default float or int dtype.
    """
    cat = _rust_type_category(rust_type)
    if cat in _TENSOR_KIND_SUFFIX:
        rank = _tensor_rank(rust_type)
        kind = _TENSOR_KIND_SUFFIX[cat]
        return (
            f"    let {name} = {{\n"
            f"        let data = load_input(&manifest.inputs[{idx}]);\n"
            f"        let dtype = data.dtype();\n"
            f"        Tensor::<{rank}{kind}>::from_data(data, (&device, dtype))\n"
            f"    }};\n"
        )
    if cat == "scalar_bool":
        return f"    let {name} = read_bytes(&manifest.inputs[{idx}])[0] != 0;\n"
    if rust_type in _SCALAR_RUST_TO_NUMPY:
        return (
            f"    let {name} = {rust_type}::from_le_bytes(\n"
            f"        read_bytes(&manifest.inputs[{idx}]).try_into().unwrap(),\n"
            f"    );\n"
        )
    if cat == "shape":
        # A shape input stays on the host as `[i64; N]`.
        return (
            f"    let {name}: {rust_type} = {{\n"
            f"        let dims: Vec<i64> = read_bytes(&manifest.inputs[{idx}])\n"
            f"            .chunks_exact(8)\n"
            f"            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))\n"
            f"            .collect();\n"
            f'        dims.try_into().expect("shape input length")\n'
            f"    }};\n"
        )
    raise BackendIsNotSupposedToImplementIt(f"Unsupported input type: {rust_type}")


def _gen_write_output(idx, var_expr, rust_type):
    """Generate Rust code to write one output."""
    cat = _rust_type_category(rust_type)
    if cat in _TENSOR_KIND_SUFFIX:
        return (
            f"    write_tensor(output_dir, {idx}, {var_expr}.to_data(), &mut outs);\n"
        )
    shape = "&[]"
    dtype = rust_type.removeprefix("half::")
    if cat == "scalar_bool":
        bytes_expr = f"&[u8::from({var_expr})]"
    elif cat == "scalar":
        bytes_expr = f"&{var_expr}.to_le_bytes()"
    elif cat == "shape":
        # Written as a rank-1 int64 tensor, which is what ONNX Shape returns.
        shape = f"&[{_SHAPE_ARRAY.fullmatch(rust_type).group(1)}]"
        dtype = "i64"
        bytes_expr = (
            f"&{var_expr}.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<u8>>()"
        )
    else:
        raise BackendIsNotSupposedToImplementIt(f"Unsupported output type: {rust_type}")
    return (
        f"    write_output(output_dir, {idx}, {bytes_expr}, {shape}, "
        f'"{dtype}", &mut outs);\n'
    )


# Fixed part of the generated main.rs: manifest types and I/O helpers. The
# input dtype names are the numpy names `_write_input_manifest` writes.
_MAIN_RS_PRELUDE = r"""#[path = "model.rs"]
mod model;

use burn::prelude::*;
use burn::tensor::{BoolStore, DType, Device, TensorData};
use serde::Deserialize;

#[derive(Deserialize)]
struct Manifest {
    inputs: Vec<InputInfo>,
    bpk_path: String,
}

#[derive(Deserialize)]
struct InputInfo {
    file: String,
    shape: Vec<usize>,
    dtype: String,
}

#[allow(dead_code)]
fn read_bytes(info: &InputInfo) -> Vec<u8> {
    std::fs::read(&info.file).expect("read input")
}

#[allow(dead_code)]
fn load_input(info: &InputInfo) -> TensorData {
    let dtype = match info.dtype.as_str() {
        "float16" => DType::F16,
        "bfloat16" => DType::BF16,
        "float32" => DType::F32,
        "float64" => DType::F64,
        "int8" => DType::I8,
        "int16" => DType::I16,
        "int32" => DType::I32,
        "int64" => DType::I64,
        "uint8" => DType::U8,
        "uint16" => DType::U16,
        "uint32" => DType::U32,
        "uint64" => DType::U64,
        "bool" => DType::Bool(BoolStore::Native),
        other => panic!("unsupported input dtype {other}"),
    };
    TensorData::from_bytes_vec(read_bytes(info), info.shape.clone(), dtype)
}

fn write_output(
    dir: &str,
    idx: usize,
    bytes: &[u8],
    shape: &[usize],
    dtype: &str,
    outs: &mut Vec<serde_json::Value>,
) {
    let path = format!("{dir}/output_{idx}.bin");
    std::fs::write(&path, bytes).expect("write output");
    outs.push(serde_json::json!({"file": path, "shape": shape, "dtype": dtype}));
}

#[allow(dead_code)]
fn write_tensor(
    dir: &str,
    idx: usize,
    data: TensorData,
    outs: &mut Vec<serde_json::Value>,
) {
    let shape: Vec<usize> = data.shape().iter().copied().collect();
    let dtype = format!("{:?}", data.dtype()).to_lowercase();
    write_output(dir, idx, data.as_bytes(), &shape, &dtype, outs);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let manifest_path = &args[1];
    let output_dir = args[2].as_str();
    let manifest = std::fs::read_to_string(manifest_path).expect("read manifest");
    let manifest: Manifest = serde_json::from_str(&manifest).expect("parse manifest");
    let device: Device = Default::default();
    let model = model::Model::from_file(&manifest.bpk_path, &device);
"""

_MAIN_RS_EPILOGUE = """    let manifest = serde_json::json!({"outputs": outs});
    std::fs::write(format!("{output_dir}/manifest.json"), manifest.to_string())
        .expect("write manifest");
}
"""


def _generate_main_rs(rs_source):
    """Generate a main.rs harness from the parsed forward() signature."""
    params, return_str = _parse_forward_signature(rs_source)
    return_types = _parse_return_types(return_str)

    parts = [_MAIN_RS_PRELUDE]
    parts.extend(_gen_read_input(i, name, ty) for i, (name, ty) in enumerate(params))
    args = ", ".join(name for name, _ in params)
    outs = ", ".join(f"out_{i}" for i in range(len(return_types)))
    if len(return_types) > 1:
        outs = f"({outs})"
    parts.append(f"    let {outs} = model.forward({args});\n")
    parts.append("    let mut outs: Vec<serde_json::Value> = Vec::new();\n")
    parts.extend(
        _gen_write_output(i, f"out_{i}", ty) for i, ty in enumerate(return_types)
    )
    parts.append(_MAIN_RS_EPILOGUE)
    return "".join(parts)


def _serialize_input(arr, path):
    """Write a numpy array as raw little-endian bytes."""
    arr = np.ascontiguousarray(arr)
    with open(path, "wb") as f:
        f.write(arr.tobytes())


def _input_array(arr, rust_type):
    """Return the array to serialize for one forward() parameter.

    Tensors keep the dtype the test supplied; the runner loads them as-is.
    Native scalars are cast to the parameter's Rust type, and a lossy cast
    (e.g. an out-of-range uint64 into i64) skips the test rather than feed
    the model a different value.
    """
    arr = np.asarray(arr)
    cat = _rust_type_category(rust_type)
    if cat in _TENSOR_KIND_SUFFIX:
        if arr.dtype.name not in INPUT_TENSOR_DTYPES:
            raise BackendIsNotSupposedToImplementIt(
                f"Unsupported input dtype {arr.dtype} for {rust_type}"
            )
        return arr
    if cat == "shape":
        return arr.astype(np.int64)
    target = np.bool_ if cat == "scalar_bool" else _SCALAR_RUST_TO_NUMPY[rust_type]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            return arr.astype(target)
        except RuntimeWarning as w:
            raise BackendIsNotSupposedToImplementIt(
                f"Lossy input cast {arr.dtype} -> {np.dtype(target)}: {w}"
            ) from w


def _write_input_manifest(inputs, input_types, input_dir, bpk_path, manifest_path):
    """Write each input as raw bytes and describe them in a JSON manifest."""
    if len(inputs) != len(input_types):
        raise BackendIsNotSupposedToImplementIt(
            f"Got {len(inputs)} inputs, forward() takes {len(input_types)}"
        )
    input_infos = []
    for i, (arr, rust_type) in enumerate(zip(inputs, input_types, strict=True)):
        arr = _input_array(arr, rust_type)
        file_path = os.path.join(input_dir, f"input_{i}.bin")
        _serialize_input(arr, file_path)
        input_infos.append(
            {"file": file_path, "shape": list(arr.shape), "dtype": arr.dtype.name}
        )

    manifest = {"inputs": input_infos, "bpk_path": bpk_path}
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)


def _resolve_rust_dtype(dtype_str):
    """Map Burn's DType debug string to numpy dtype.

    Burn formats DType as e.g. "F32", "I64", "Bool(native)".
    After .to_lowercase() in the runner: "f32", "i64", "bool(native)".

    Raises `BackendIsNotSupposedToImplementIt` for dtypes the scoreboard
    cannot safely read back — bf16 (byte layout mismatch with fp16) and
    any future dtype name we haven't mapped. A silent fallback to f32
    would cause the scoreboard to submit wrong-answer results upstream
    when a model produces an unmapped dtype.
    """
    # Strip parenthesized qualifiers: "bool(native)" -> "bool"
    base = dtype_str.split("(")[0].strip()
    numpy_dtype = RUST_DTYPE_TO_NUMPY.get(base)
    if numpy_dtype is None:
        raise BackendIsNotSupposedToImplementIt(
            f"Output dtype '{dtype_str}' is not supported by the burn-onnx "
            f"scoreboard runner. Mapped dtypes: {sorted(RUST_DTYPE_TO_NUMPY)}. "
            f"Extend RUST_DTYPE_TO_NUMPY to add support."
        )
    return numpy_dtype


def _read_output_manifest(output_dir):
    """Read output manifest and return list of numpy arrays."""
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)

    outputs = []
    for info in manifest["outputs"]:
        dtype = _resolve_rust_dtype(info["dtype"])
        with open(info["file"], "rb") as f:
            raw = np.frombuffer(f.read(), dtype=dtype)
        # An empty shape is a 0-d scalar, which is what ONNX expects there.
        outputs.append(raw.reshape(info["shape"]))

    return outputs


class BurnOnnxBackendRep(BackendRep):
    """Holds a compiled burn-onnx model binary ready for inference."""

    def __init__(self, binary_path, bpk_path, work_dir, input_types):
        """Store the compiled binary and what run() needs to feed it."""
        self._binary = binary_path
        self._bpk = bpk_path
        self._work_dir = work_dir
        self._input_types = input_types

    def run(self, inputs, **kwargs):
        """Serialize inputs, run the model binary, and read its outputs back."""
        input_dir = os.path.join(self._work_dir, "inputs")
        output_dir = os.path.join(self._work_dir, "outputs")
        os.makedirs(input_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        manifest_path = os.path.join(self._work_dir, "input_manifest.json")
        _write_input_manifest(
            inputs, self._input_types, input_dir, self._bpk, manifest_path
        )

        try:
            result = subprocess.run(
                [self._binary, manifest_path, output_dir],
                capture_output=True,
                timeout=INFERENCE_TIMEOUT,
            )
        except subprocess.TimeoutExpired as e:
            raise BackendIsNotSupposedToImplementIt("Inference timed out") from e

        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace")
            raise BackendIsNotSupposedToImplementIt(
                f"Inference failed (exit {result.returncode}): {stderr[:500]}"
            )

        try:
            return _read_output_manifest(output_dir)
        finally:
            # Clean up per-run input/output files so the work dir can be
            # deleted cleanly by __del__.
            shutil.rmtree(input_dir, ignore_errors=True)
            shutil.rmtree(output_dir, ignore_errors=True)

    def __del__(self):
        """Remove the work dir; the test harness creates thousands of reps."""
        work_dir = getattr(self, "_work_dir", None)
        if work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


class BurnOnnxBackend(Backend):
    """ONNX backend implementation using burn-onnx codegen."""

    @classmethod
    def is_compatible(cls, model, device="CPU", **kwargs):
        """Report every model as compatible; prepare() skips what it cannot run."""
        return True

    @classmethod
    def prepare(cls, model, device="CPU", **kwargs):
        """Generate, compile and return a runnable representation of the model."""
        work_dir = tempfile.mkdtemp(prefix="burn_onnx_")
        try:
            return cls._prepare_impl(model, work_dir)
        except BackendIsNotSupposedToImplementIt:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise
        except Exception as e:  # noqa: BLE001 - any prepare failure is a skip
            shutil.rmtree(work_dir, ignore_errors=True)
            raise BackendIsNotSupposedToImplementIt(
                f"Model preparation failed: {e}"
            ) from e

    @classmethod
    def _prepare_impl(cls, model, work_dir):
        # 1. Save ONNX model
        onnx_path = os.path.join(work_dir, "model.onnx")
        with open(onnx_path, "wb") as f:
            f.write(model.SerializeToString())

        # 2. Run onnx2burn codegen
        gen_dir = os.path.join(work_dir, "generated")
        os.makedirs(gen_dir)
        result = subprocess.run(
            [ONNX2BURN, onnx_path, gen_dir, "--no-development", "--no-simplify"],
            capture_output=True,
            timeout=60,
        )
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace")
            raise BackendIsNotSupposedToImplementIt(f"onnx2burn failed: {stderr[:500]}")

        # 3. Find generated files (sorted for determinism; fail fast on
        # unexpected multiplicity)
        rs_files = sorted(f for f in os.listdir(gen_dir) if f.endswith(".rs"))
        bpk_files = sorted(f for f in os.listdir(gen_dir) if f.endswith(".bpk"))
        if len(rs_files) != 1:
            raise BackendIsNotSupposedToImplementIt(
                f"Expected exactly one .rs file, found {len(rs_files)}: {rs_files}"
            )
        if len(bpk_files) != 1:
            raise BackendIsNotSupposedToImplementIt(
                f"Expected exactly one .bpk file, found {len(bpk_files)}: {bpk_files}"
            )

        rs_path = os.path.join(gen_dir, rs_files[0])
        bpk_path = os.path.join(gen_dir, bpk_files[0])

        # 4. Read generated source, parse input types, and create main.rs
        with open(rs_path) as f:
            rs_source = f.read()

        params, _ = _parse_forward_signature(rs_source)
        input_types = [ty for _, ty in params]

        main_rs = _generate_main_rs(rs_source)

        # 5. Copy to runner project
        runner_src = os.path.join(RUNNER_DIR, "src")
        shutil.copy2(rs_path, os.path.join(runner_src, "model.rs"))
        with open(os.path.join(runner_src, "main.rs"), "w") as f:
            f.write(main_rs)

        # 6. Compile (incremental debug build, only model.rs + main.rs changed)
        result = subprocess.run(
            ["cargo", "build"],
            cwd=RUNNER_DIR,
            capture_output=True,
            timeout=CARGO_TIMEOUT,
        )
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace")
            # Skip cargo's "Compiling ..." preamble so the reason shows the error.
            first_error = max(stderr.find("error"), 0)
            raise BackendIsNotSupposedToImplementIt(
                f"Cargo build failed: {stderr[first_error : first_error + 1000]}"
            )

        binary = os.path.join(RUNNER_DIR, "target", "debug", "burn-onnx-runner")
        if not os.path.exists(binary):
            raise BackendIsNotSupposedToImplementIt("Binary not found after build")

        return BurnOnnxBackendRep(binary, bpk_path, work_dir, input_types)

    @classmethod
    def run_model(cls, model, inputs, device="CPU", **kwargs):
        """Prepare then run a model in one call."""
        rep = cls.prepare(model, device, **kwargs)
        return rep.run(inputs)

    @classmethod
    def supports_device(cls, device):
        """Return whether the backend supports the given device (CPU only)."""
        return device == "CPU"


prepare = BurnOnnxBackend.prepare
run_model = BurnOnnxBackend.run_model
supports_device = BurnOnnxBackend.supports_device
