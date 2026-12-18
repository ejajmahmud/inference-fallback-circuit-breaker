"""CLI entrypoint for inference-fallback-circuit-breaker."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import CircuitBreakerError, simulate_circuit_events


def _demo_payload() -> Dict[str, Any]:
    return {
        "policy": {"failure_threshold": 2, "half_open_success_threshold": 1, "cooldown_seconds": 30.0},
        "endpoints": [
            {"provider_id": "primary-east", "priority": 1, "capabilities": ["tools", "json_schema"], "max_context": 128000},
            {"provider_id": "fast-text-only", "priority": 2, "capabilities": [], "max_context": 32000},
            {"provider_id": "backup-west", "priority": 3, "capabilities": ["tools", "json_schema"], "max_context": 128000},
        ],
        "events": [
            {"op": "failure", "provider_id": "primary-east", "status_code": 429, "headers": {"Retry-After": "40"}, "now": 100.0},
            {"op": "failure", "provider_id": "primary-east", "status_code": 429, "headers": {"Retry-After": "40"}, "now": 101.0},
            {"op": "route", "required_capabilities": ["tools"], "min_context": 16000, "now": 102.0},
            {"op": "route", "required_capabilities": ["tools"], "min_context": 16000, "now": 145.0},
            {"op": "success", "provider_id": "primary-east", "now": 146.0},
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="inference-fallback-circuit-breaker",
        description="Simulate LLM multi-provider circuit breaking, Retry-After backoff, and fallback routing.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in circuit breaker failover demo")
    parser.add_argument("--input", type=str, help="Path to JSON file {policy?, endpoints, events}")
    args = parser.parse_args(argv)

    if args.demo:
        res = simulate_circuit_events(_demo_payload())
        print(json.dumps({"demo": True, **res}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <file.json> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        res = simulate_circuit_events(raw)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, CircuitBreakerError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
