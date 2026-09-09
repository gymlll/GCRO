"""Fail-closed errors for baseline orchestration and method-integrity checks."""

from __future__ import annotations

from ..exceptions import GCROError


class BaselineError(GCROError):
    """Base class for expected baseline-layer failures."""


class BaselineConfigurationError(BaselineError):
    """Raised when a requested baseline has not been wired completely."""


class BaselineProtocolError(BaselineError):
    """Raised when an internal or external adapter violates its declared contract."""


class MethodIntegrityError(BaselineError):
    """Raised instead of silently running a method-breaking approximation."""


class ExternalBaselineError(BaselineError):
    """Raised when an isolated author-released implementation fails."""
