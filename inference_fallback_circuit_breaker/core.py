"""Multi-provider LLM circuit breaker with Retry-After parsing, jitter backoff, and capability routing."""
import email.utils
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


class CircuitBreakerError(ValueError):
    """Raised when circuit breaker config or provider registry is invalid."""


@dataclass(frozen=True)
class ProviderEndpoint:
    """LLM provider endpoint metadata and capability profile."""

    provider_id: str
    priority: int = 1
    capabilities: Tuple[str, ...] = ()
    max_context: int = 128000

    def __post_init__(self) -> None:
        if not self.provider_id:
            raise CircuitBreakerError("provider_id must be non-empty")
        if self.max_context <= 0:
            raise CircuitBreakerError("max_context must be positive")


@dataclass(frozen=True)
class RequestRequirements:
    """Minimum capabilities and context size required by an inference request."""

    required_capabilities: Tuple[str, ...] = ()
    min_context: int = 1


@dataclass(frozen=True)
class CircuitBreakerPolicy:
    """Thresholds and backoff configuration for provider circuit breaking."""

    failure_threshold: int = 3
    half_open_success_threshold: int = 2
    cooldown_seconds: float = 30.0
    base_backoff_seconds: float = 0.5
    max_backoff_seconds: float = 60.0
    jitter_ratio: float = 0.25

    def __post_init__(self) -> None:
        if self.failure_threshold <= 0 or self.half_open_success_threshold <= 0:
            raise CircuitBreakerError("Thresholds must be positive")
        if self.cooldown_seconds <= 0 or self.base_backoff_seconds <= 0 or self.max_backoff_seconds < self.base_backoff_seconds:
            raise CircuitBreakerError("Invalid cooldown or backoff parameters")
        if not (0.0 <= self.jitter_ratio <= 1.0):
            raise CircuitBreakerError("jitter_ratio must be in [0.0, 1.0]")


@dataclass(frozen=True)
class CircuitSnapshot:
    """Point-in-time state of a single provider circuit."""

    provider_id: str
    state: str  # "closed" | "open" | "half_open"
    consecutive_failures: int
    half_open_successes: int
    open_until: float
    last_status_code: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "state": self.state,
            "consecutive_failures": self.consecutive_failures,
            "half_open_successes": self.half_open_successes,
            "open_until": round(self.open_until, 3),
            "last_status_code": self.last_status_code,
        }


@dataclass(frozen=True)
class RouteOutcome:
    """Routing decision with selected provider or fail-fast reason."""

    routed: bool
    selected_provider: Optional[str]
    provider_state: Optional[str]
    skipped_providers: Tuple[Tuple[str, str], ...]
    backoff_delay_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "routed": self.routed,
            "selected_provider": self.selected_provider,
            "provider_state": self.provider_state,
            "skipped_providers": [{"provider_id": p, "reason": r} for p, r in self.skipped_providers],
            "backoff_delay_seconds": round(self.backoff_delay_seconds, 4),
        }


def parse_retry_after(headers: Optional[Mapping[str, str]], now: float) -> Optional[float]:
    """Parse HTTP Retry-After header (integer seconds or IMF-fixdate) into delay seconds."""
    if not headers:
        return None
    raw = None
    for k, v in headers.items():
        if k.lower() == "retry-after":
            raw = str(v).strip()
            break
    if not raw:
        return None
    try:
        secs = float(raw)
        return max(0.0, secs)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        return max(0.0, dt.timestamp() - now)
    except (TypeError, ValueError, OverflowError):
        return None


def compute_jitter_backoff(
    attempt: int,
    policy: CircuitBreakerPolicy,
    retry_after_seconds: Optional[float] = None,
    rng: Optional[random.Random] = None,
) -> float:
    """Compute bounded exponential backoff with deterministic/seeded jitter, honoring Retry-After."""
    exp = min(policy.max_backoff_seconds, policy.base_backoff_seconds * (2 ** max(0, attempt - 1)))
    rand = rng.uniform(-policy.jitter_ratio, policy.jitter_ratio) if rng else 0.0
    jittered = max(0.0, min(policy.max_backoff_seconds, exp * (1.0 + rand)))
    if retry_after_seconds is not None:
        return max(jittered, min(policy.max_backoff_seconds * 2.0, retry_after_seconds))
    return jittered


class _ProviderState:
    def __init__(self, spec: ProviderEndpoint) -> None:
        self.spec = spec
        self.state = "closed"
        self.consecutive_failures = 0
        self.half_open_successes = 0
        self.open_until = 0.0
        self.half_open_probe_inflight = False
        self.last_status_code: Optional[int] = None
        self.last_backoff_seconds = 0.0


class InferenceCircuitRouter:
    """Multi-provider LLM router with per-endpoint circuit breakers and capability filtering."""

    def __init__(
        self,
        endpoints: Sequence[ProviderEndpoint],
        policy: Optional[CircuitBreakerPolicy] = None,
        seed: int = 7,
    ) -> None:
        if not endpoints:
            raise CircuitBreakerError("endpoints must be non-empty")
        self.policy = policy or CircuitBreakerPolicy()
        self._rng = random.Random(seed)
        self._providers: Dict[str, _ProviderState] = {}
        for ep in endpoints:
            if ep.provider_id in self._providers:
                raise CircuitBreakerError(f"Duplicate provider_id: {ep.provider_id}")
            self._providers[ep.provider_id] = _ProviderState(ep)

    def _refresh_state(self, st: _ProviderState, now: float) -> None:
        if st.state == "open" and now >= st.open_until:
            st.state = "half_open"
            st.half_open_successes = 0
            st.half_open_probe_inflight = False

    def record_failure(
        self,
        provider_id: str,
        status_code: int = 503,
        headers: Optional[Mapping[str, str]] = None,
        now: float = 0.0,
    ) -> CircuitSnapshot:
        if provider_id not in self._providers:
            raise CircuitBreakerError(f"Unknown provider_id: {provider_id}")
        st = self._providers[provider_id]
        self._refresh_state(st, now)
        st.last_status_code = status_code
        st.consecutive_failures += 1

        ra = parse_retry_after(headers, now)
        backoff = compute_jitter_backoff(st.consecutive_failures, self.policy, retry_after_seconds=ra, rng=self._rng)
        st.last_backoff_seconds = backoff

        if st.state == "half_open" or st.consecutive_failures >= self.policy.failure_threshold:
            st.state = "open"
            cooldown = max(self.policy.cooldown_seconds, ra or 0.0)
            st.open_until = now + cooldown
            st.half_open_successes = 0
            st.half_open_probe_inflight = False

        return self.snapshot(provider_id, now=now)

    def record_success(self, provider_id: str, now: float = 0.0) -> CircuitSnapshot:
        if provider_id not in self._providers:
            raise CircuitBreakerError(f"Unknown provider_id: {provider_id}")
        st = self._providers[provider_id]
        self._refresh_state(st, now)
        st.half_open_probe_inflight = False

        if st.state == "half_open":
            st.half_open_successes += 1
            if st.half_open_successes >= self.policy.half_open_success_threshold:
                st.state = "closed"
                st.consecutive_failures = 0
                st.half_open_successes = 0
                st.open_until = 0.0
        else:
            st.state = "closed"
            st.consecutive_failures = 0
            st.last_backoff_seconds = 0.0
        return self.snapshot(provider_id, now=now)

    def select_endpoint(self, req: Optional[RequestRequirements] = None, now: float = 0.0) -> RouteOutcome:
        reqs = req or RequestRequirements()
        needed_caps = set(reqs.required_capabilities)
        skipped: List[Tuple[str, str]] = []
        ordered = sorted(self._providers.values(), key=lambda s: (s.spec.priority, s.spec.provider_id))

        for st in ordered:
            self._refresh_state(st, now)
            if not needed_caps.issubset(set(st.spec.capabilities)):
                skipped.append((st.spec.provider_id, "MISSING_CAPABILITY"))
                continue
            if st.spec.max_context < reqs.min_context:
                skipped.append((st.spec.provider_id, "CONTEXT_TOO_SMALL"))
                continue
            if st.state == "open":
                skipped.append((st.spec.provider_id, "CIRCUIT_OPEN"))
                continue
            if st.state == "half_open":
                if st.half_open_probe_inflight:
                    skipped.append((st.spec.provider_id, "HALF_OPEN_PROBE_BUSY"))
                    continue
                st.half_open_probe_inflight = True
            return RouteOutcome(
                routed=True,
                selected_provider=st.spec.provider_id,
                provider_state=st.state,
                skipped_providers=tuple(skipped),
                backoff_delay_seconds=st.last_backoff_seconds,
            )

        max_wait = max((s.last_backoff_seconds for s in ordered), default=0.0)
        return RouteOutcome(
            routed=False,
            selected_provider=None,
            provider_state=None,
            skipped_providers=tuple(skipped),
            backoff_delay_seconds=max_wait,
        )

    def snapshot(self, provider_id: str, now: float = 0.0) -> CircuitSnapshot:
        st = self._providers[provider_id]
        self._refresh_state(st, now)
        return CircuitSnapshot(
            provider_id=st.spec.provider_id,
            state=st.state,
            consecutive_failures=st.consecutive_failures,
            half_open_successes=st.half_open_successes,
            open_until=st.open_until,
            last_status_code=st.last_status_code,
        )


def simulate_circuit_events(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Replay endpoint registry + timed failure/success/route events."""
    eps = [
        ProviderEndpoint(
            provider_id=str(e["provider_id"]),
            priority=int(e.get("priority", 1)),
            capabilities=tuple(str(c) for c in e.get("capabilities", ())),
            max_context=int(e.get("max_context", 128000)),
        )
        for e in payload["endpoints"]
    ]
    pol_raw = payload.get("policy", {})
    pol = CircuitBreakerPolicy(**pol_raw) if pol_raw else CircuitBreakerPolicy()
    router = InferenceCircuitRouter(eps, policy=pol)

    trace: List[Dict[str, Any]] = []
    for ev in payload["events"]:
        op = ev["op"]
        now = float(ev.get("now", 0.0))
        if op == "failure":
            snap = router.record_failure(
                str(ev["provider_id"]),
                status_code=int(ev.get("status_code", 503)),
                headers=ev.get("headers"),
                now=now,
            )
            trace.append({"op": op, "now": now, "snapshot": snap.to_dict()})
        elif op == "success":
            snap = router.record_success(str(ev["provider_id"]), now=now)
            trace.append({"op": op, "now": now, "snapshot": snap.to_dict()})
        elif op == "route":
            req = RequestRequirements(
                required_capabilities=tuple(str(c) for c in ev.get("required_capabilities", ())),
                min_context=int(ev.get("min_context", 1)),
            )
            out = router.select_endpoint(req, now=now)
            trace.append({"op": op, "now": now, "outcome": out.to_dict()})
        else:
            raise CircuitBreakerError(f"Unknown event op: {op}")

    return {"trace": trace}
