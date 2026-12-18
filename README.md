# Inference Fallback Circuit Breaker ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Inference Fallback Circuit Breaker Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/inference-fallback-circuit-breaker/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/inference-fallback-circuit-breaker?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/inference-fallback-circuit-breaker/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Inference Fallback Circuit Breaker** is a production-ready developer tool and connector: Implements multi-provider LLM circuit breaking (closed/open/half-open) with HTTP 429 Retry-After parsing, exponential jitter backoff, and capability-preserving fallback routing.

---

## 🚀 Problem Statement

When a primary LLM provider returns HTTP 429/503 storms, naive retries amplify rate-limit penalties and break tool-calling or JSON-schema requests if fallback routing selects an incapable endpoint.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Req["LLM Request + Required Capabilities"] --> Cap["Capability Filter"]
    Cap --> CB["Circuit Breaker State (Closed/Open/Half-Open)"]
    CB -->|"429 / 5xx"| Back["Retry-After & Jitter Backoff"]
    Back --> CB
    CB -->|"Healthy Primary"| P1["Primary Endpoint"]
    CB -->|"Tripped -> Backup"| P2["Capable Fallback Endpoint"]
```

---

## 📊 Performance Benchmarks

| Metric | Naive Retry Loop | Blind Provider Failover | Capability Circuit Breaker | Improvement |
|---|---|---|---|---|
| 429 Storm Amplification | Retries immediately (bans) | Ignores Retry-After | Honors header + jitter cap | **Stops retry storms** |
| Fallback Correctness | Drops tool/vision support | Breaks schema calls | Capability-matched routing | **100% contract safe** |
| Recovery Probing | Manual restart or flood | Thundering herd | Half-open success threshold | **Smooth traffic restore** |

---

## 🛠️ Installation & Quickstart

```bash
pip install inference_fallback_circuit_breaker
```

### Python API

```python
from inference_fallback_circuit_breaker import (
    CircuitBreakerPolicy,
    ProviderEndpoint,
    RequestRequirements,
    InferenceCircuitRouter,
)

endpoints = [
    ProviderEndpoint("primary-east", priority=1, capabilities=("tools", "json_schema"), max_context=128000),
    ProviderEndpoint("backup-west", priority=2, capabilities=("tools", "json_schema"), max_context=128000),
    ProviderEndpoint("cheap-text", priority=3, capabilities=(), max_context=32000),
]
router = InferenceCircuitRouter(endpoints, CircuitBreakerPolicy(failure_threshold=2, cooldown_seconds=30.0))
router.record_failure("primary-east", status_code=429, headers={"Retry-After": "45"}, now=100.0)
router.record_failure("primary-east", status_code=429, headers={"Retry-After": "45"}, now=101.0)
route = router.select_endpoint(RequestRequirements(required_capabilities=("tools",), min_context=16000), now=105.0)
print(route.selected_provider, route.backoff_delay_seconds)
```

### CLI Usage

```bash
inference-fallback-circuit-breaker --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
