"""Inference Fallback Circuit Breaker: multi-provider LLM circuit breaking and capability routing."""
from .core import (
    CircuitBreakerError,
    CircuitBreakerPolicy,
    CircuitSnapshot,
    InferenceCircuitRouter,
    ProviderEndpoint,
    RequestRequirements,
    RouteOutcome,
    compute_jitter_backoff,
    parse_retry_after,
)

__version__ = "0.1.0"
__all__ = [
    "CircuitBreakerError",
    "CircuitBreakerPolicy",
    "CircuitSnapshot",
    "InferenceCircuitRouter",
    "ProviderEndpoint",
    "RequestRequirements",
    "RouteOutcome",
    "compute_jitter_backoff",
    "parse_retry_after",
]
