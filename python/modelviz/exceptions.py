"""Typed exceptions for ModelViz Python API."""


class ModelVizError(Exception):
    """Base exception for all ModelViz errors."""


class ExtractionError(ModelVizError):
    """Raised when extracting an IR graph from a user model fails."""


class ValidationError(ModelVizError):
    """Raised when a model IR graph fails structural validation."""


class BackendError(ModelVizError):
    """Raised when the compiled Rust rendering backend is missing or fails."""
