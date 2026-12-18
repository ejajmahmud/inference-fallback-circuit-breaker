"""Unit tests for inference-fallback-circuit-breaker."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from inference_fallback_circuit_breaker import (
    CircuitBreakerError,
    CircuitBreakerPolicy,
    InferenceCircuitRouter,
    ProviderEndpoint,
    RequestRequirements,
    compute_jitter_backoff,
    parse_retry_after,
)
from inference_fallback_circuit_breaker.cli import main as cli_main


class TestInferenceFallbackCircuitBreaker(unittest.TestCase):
    def _endpoints(self) -> list:
        return [
            ProviderEndpoint("primary", priority=1, capabilities=("tools", "vision"), max_context=128000),
            ProviderEndpoint("no-tools", priority=2, capabilities=(), max_context=128000),
            ProviderEndpoint("backup-tools", priority=3, capabilities=("tools",), max_context=64000),
        ]

    def test_trips_open_and_routes_preserving_capabilities(self) -> None:
        pol = CircuitBreakerPolicy(failure_threshold=2, cooldown_seconds=30.0)
        router = InferenceCircuitRouter(self._endpoints(), pol)
        router.record_failure("primary", status_code=429, headers={"Retry-After": "45"}, now=100.0)
        router.record_failure("primary", status_code=429, headers={"Retry-After": "45"}, now=101.0)
        out = router.select_endpoint(RequestRequirements(required_capabilities=("tools",), min_context=8000), now=105.0)
        self.assertTrue(out.routed)
        self.assertEqual(out.selected_provider, "backup-tools")
        self.assertEqual(dict(out.skipped_providers)["primary"], "CIRCUIT_OPEN")
        self.assertEqual(dict(out.skipped_providers)["no-tools"], "MISSING_CAPABILITY")

    def test_half_open_probe_and_recovery_to_closed(self) -> None:
        pol = CircuitBreakerPolicy(failure_threshold=1, half_open_success_threshold=2, cooldown_seconds=20.0)
        router = InferenceCircuitRouter(self._endpoints(), pol)
        router.record_failure("primary", status_code=503, now=10.0)
        self.assertEqual(router.snapshot("primary", now=15.0).state, "open")
        # After cooldown -> half_open, first route claims probe slot
        probe1 = router.select_endpoint(RequestRequirements(("tools",)), now=31.0)
        self.assertEqual(probe1.selected_provider, "primary")
        self.assertEqual(probe1.provider_state, "half_open")
        # Second concurrent route skips busy probe and uses backup
        probe2 = router.select_endpoint(RequestRequirements(("tools",)), now=31.5)
        self.assertEqual(probe2.selected_provider, "backup-tools")
        # Two successes restore primary to closed
        router.record_success("primary", now=32.0)
        snap = router.record_success("primary", now=33.0)
        self.assertEqual(snap.state, "closed")

    def test_parse_retry_after_seconds_and_http_date(self) -> None:
        self.assertEqual(parse_retry_after({"retry-after": "12"}, now=1000.0), 12.0)
        dt_secs = parse_retry_after({"Retry-After": "Wed, 21 Oct 2015 07:28:10 GMT"}, now=1445412480.0)
        self.assertAlmostEqual(dt_secs, 10.0, places=2)

    def test_jitter_backoff_honors_retry_after_floor(self) -> None:
        pol = CircuitBreakerPolicy(base_backoff_seconds=1.0, max_backoff_seconds=20.0, jitter_ratio=0.0)
        self.assertEqual(compute_jitter_backoff(3, pol), 4.0)
        self.assertEqual(compute_jitter_backoff(1, pol, retry_after_seconds=15.0), 15.0)

    def test_fail_fast_when_no_endpoint_satisfies_requirements(self) -> None:
        router = InferenceCircuitRouter(self._endpoints())
        out = router.select_endpoint(RequestRequirements(required_capabilities=("tools", "vision"), min_context=200000), now=1.0)
        self.assertFalse(out.routed)
        self.assertIsNone(out.selected_provider)

    def test_rejects_invalid_registry_and_unknown_provider(self) -> None:
        with self.assertRaises(CircuitBreakerError):
            InferenceCircuitRouter([])
        router = InferenceCircuitRouter(self._endpoints())
        with self.assertRaises(CircuitBreakerError):
            router.record_failure("missing", now=0.0)

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["demo"])
        self.assertEqual(len(parsed["trace"]), 5)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cb.json"
            p.write_text(
                json.dumps(
                    {
                        "endpoints": [{"provider_id": "p1", "capabilities": ["tools"]}],
                        "events": [{"op": "route", "required_capabilities": ["tools"], "now": 1.0}],
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out.getvalue())["trace"][0]["outcome"]["selected_provider"], "p1")
