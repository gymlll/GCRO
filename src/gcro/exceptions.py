"""Package-specific exceptions with actionable messages."""

from __future__ import annotations


class GCROError(RuntimeError):
    """Base class for expected pipeline errors."""


class ConfigurationError(GCROError):
    """Raised when a configuration is missing or internally inconsistent."""


class ArtifactError(GCROError):
    """Raised when a staged artifact is incomplete or incompatible."""


class ModelNotConfiguredError(GCROError):
    """Raised when a model-dependent stage is invoked before deployment is connected."""


class StructuredOutputError(GCROError):
    """Raised when model output cannot be validated as the requested structure."""

