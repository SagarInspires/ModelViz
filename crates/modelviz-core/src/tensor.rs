//! Tensor shapes, dimensions, and element data types.

use std::fmt;

/// Element data type of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit floating point.
    F32,
    /// 16-bit floating point.
    F16,
    /// Brain floating point 16-bit.
    BF16,
    /// 64-bit floating point.
    F64,
    /// 64-bit signed integer.
    I64,
    /// 32-bit signed integer.
    I32,
    /// 8-bit signed integer (quantized).
    I8,
    /// 8-bit unsigned integer.
    U8,
    /// Boolean mask.
    Bool,
}

impl DType {
    /// Size of one element in bytes.
    #[must_use]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }

    /// Short canonical label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::I32 => "i32",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::Bool => "bool",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// A single dimension in a tensor shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Dim {
    /// Statically known positive dimension.
    Static(usize),
    /// Symbolic dimension such as `B`, `T`, or `N`.
    Symbolic(String),
    /// Unknown dynamic dimension (`?`).
    Dynamic,
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Static(v) => write!(f, "{v}"),
            Self::Symbolic(s) => f.write_str(s),
            Self::Dynamic => f.write_str("?"),
        }
    }
}

/// Shape of a tensor (ordered list of dimensions).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorShape {
    /// Dimensions in row-major order.
    pub dims: Vec<Dim>,
}

impl TensorShape {
    /// Creates a shape from static dimensions.
    #[must_use]
    pub fn from_static(dims: &[usize]) -> Self {
        Self {
            dims: dims.iter().copied().map(Dim::Static).collect(),
        }
    }

    /// Creates a shape from arbitrary [`Dim`] values.
    #[must_use]
    pub fn new(dims: Vec<Dim>) -> Self {
        Self { dims }
    }

    /// Returns the number of elements if all dimensions are static.
    #[must_use]
    pub fn element_count(&self) -> Option<u64> {
        let mut total: u64 = 1;
        for d in &self.dims {
            match d {
                Dim::Static(v) => {
                    total = total.checked_mul(*v as u64)?;
                }
                Dim::Symbolic(_) | Dim::Dynamic => return None,
            }
        }
        Some(total)
    }

    /// Formats the shape concisely as `[1, 3, 224, 224]`.
    #[must_use]
    pub fn compact_label(&self) -> String {
        let parts: Vec<String> = self.dims.iter().map(ToString::to_string).collect();
        format!("[{}]", parts.join(", "))
    }

    /// Returns the channel-like size when available (heuristic for visual block depth).
    #[must_use]
    pub fn visual_channels(&self) -> Option<usize> {
        match self.dims.as_slice() {
            [_, Dim::Static(c), _, _] => Some(*c),
            [_, Dim::Static(c), _] => Some(*c),
            [_, Dim::Static(c)] => Some(*c),
            _ => None,
        }
    }

    /// Returns the spatial resolution `(H, W)` if the shape is 4D NCHW static.
    #[must_use]
    pub fn spatial_hw(&self) -> Option<(usize, usize)> {
        match self.dims.as_slice() {
            [_, _, Dim::Static(h), Dim::Static(w)] => Some((*h, *w)),
            _ => None,
        }
    }
}

impl fmt::Display for TensorShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.compact_label())
    }
}

/// Complete specification of a tensor flowing through the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    /// Human-readable tensor name.
    pub name: String,
    /// Shape metadata.
    pub shape: TensorShape,
    /// Element data type.
    pub dtype: DType,
}

impl TensorSpec {
    /// Creates a new tensor specification.
    #[must_use]
    pub fn new(name: impl Into<String>, shape: TensorShape, dtype: DType) -> Self {
        Self {
            name: name.into(),
            shape,
            dtype,
        }
    }

    /// Estimated memory footprint in bytes if shape is fully static.
    #[must_use]
    pub fn memory_bytes(&self) -> Option<u64> {
        self.shape
            .element_count()
            .and_then(|n| n.checked_mul(self.dtype.byte_width() as u64))
    }
}
