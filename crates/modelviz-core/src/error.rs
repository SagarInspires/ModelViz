//! Error types for `modelviz-core`.

use std::fmt;

/// Unified error type for IR construction, validation, and serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelVizError {
    /// A node referenced by an edge or group does not exist.
    MissingNode(String),
    /// Duplicate identifier detected during graph construction.
    DuplicateId {
        /// Kind of entity (`node`, `edge`, or `group`).
        kind: &'static str,
        /// The colliding identifier.
        id: String,
    },
    /// Generic invalid input or configuration error.
    InvalidInput(String),
    /// I/O error message.
    Io(String),
}

impl fmt::Display for ModelVizError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingNode(id) => write!(f, "referenced node '{id}' does not exist"),
            Self::DuplicateId { kind, id } => write!(f, "duplicate {kind} id '{id}'"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Io(msg) => write!(f, "io error: {msg}"),
        }
    }
}

impl std::error::Error for ModelVizError {}

impl From<std::io::Error> for ModelVizError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}
