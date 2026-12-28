from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

# Dedicated registry so Streamlit hot-reloads never cause Duplicated timeseries errors
RETURNGUARD_REGISTRY = CollectorRegistry(auto_describe=True)

DECISIONS_TOTAL = Counter(
    "returnguard_decisions_total",
    "Total return requests processed by final governed decision",
    ["decision", "behavior_class"],
    registry=RETURNGUARD_REGISTRY,
)

AGENT_NODE_LATENCY = Histogram(
    "returnguard_agent_node_latency_seconds",
    "Execution latency per LangGraph agent node in seconds",
    ["node_name"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
    registry=RETURNGUARD_REGISTRY,
)

OPA_POLICY_BLOCKS = Counter(
    "returnguard_opa_policy_blocks_total",
    "Total autonomous payouts prevented by OPA and Governance Guardrails",
    ["violation_type"],
    registry=RETURNGUARD_REGISTRY,
)

FEATURE_PSI_GAUGE = Gauge(
    "returnguard_feature_psi_score",
    "Latest Population Stability Index (PSI) drift score by feature",
    ["feature_name"],
    registry=RETURNGUARD_REGISTRY,
)

HITL_QUEUE_DEPTH = Gauge(
    "returnguard_hitl_queue_depth",
    "Current number of claims awaiting Human-in-the-Loop review",
    registry=RETURNGUARD_REGISTRY,
)


def record_decision_metric(decision: str, behavior_class: str) -> None:
    DECISIONS_TOTAL.labels(decision=decision, behavior_class=behavior_class).inc()


def record_node_latency(node_name: str, seconds: float) -> None:
    AGENT_NODE_LATENCY.labels(node_name=node_name).observe(seconds)


def record_opa_block(violation_type: str) -> None:
    OPA_POLICY_BLOCKS.labels(violation_type=violation_type).inc()


def export_prometheus_metrics() -> bytes:
    return generate_latest(RETURNGUARD_REGISTRY)
