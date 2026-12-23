//! Host-side `.safetensors` decoding helpers shared by all inference backends.

use std::{collections::HashMap, fs, path::Path};

use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::TensorError;

/// Map from tensor name to `(shape, decoded_f32_values)`.
pub type F32TensorMap = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Decodes a `F32`, `F16`, or `BF16` tensor from `st` into a host `Vec<f32>` along with its shape.
///
/// # Errors
///
/// Returns [`TensorError::Weights`] if the tensor is missing or uses a non-float dtype.
pub fn load_tensor_f32(
    st: &SafeTensors<'_>,
    name: &str,
) -> Result<(Vec<usize>, Vec<f32>), TensorError> {
    let view = st
        .tensor(name)
        .map_err(|_| TensorError::Weights(format!("missing tensor `{name}`")))?;
    let shape = view.shape().to_vec();
    let data = view.data();
    let values = match view.dtype() {
        Dtype::F32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        Dtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect(),
        Dtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_le_bytes(b).to_f32())
            .collect(),
        other => {
            return Err(TensorError::Weights(format!(
                "tensor `{name}` expected float dtype, got {other:?}"
            )));
        }
    };
    Ok((shape, values))
}

/// Loads a requested subset of float tensors (`F32`/`F16`/`BF16`) from a single `.safetensors`
/// file via read-only mmap and decodes each present tensor to `Vec<f32>`. Missing tensors are
/// silently omitted so callers can probe optional heads (e.g. `null_ent_key`, `repair_router.*`)
/// without violating `#![forbid(unsafe_code)]` in higher-level crates.
///
/// # Errors
///
/// Returns [`TensorError`] if the file cannot be opened/mapped/parsed or a requested tensor has
/// a non-float dtype.
pub fn load_optional_tensors_f32(path: &Path, names: &[&str]) -> Result<F32TensorMap, TensorError> {
    let file = fs::File::open(path)?;
    // SAFETY: Read-only immutable `.safetensors` file on local disk.
    #[allow(unsafe_code)]
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)
        .map_err(|e| TensorError::Weights(format!("invalid {}: {e}", path.display())))?;
    let mut out = HashMap::with_capacity(names.len());
    for &name in names {
        if st.tensor(name).is_ok() {
            out.insert(name.to_owned(), load_tensor_f32(&st, name)?);
        }
    }
    Ok(out)
}
