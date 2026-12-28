import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class LangfuseTracer:
    """Langfuse v3-compatible Agent Trace & Prompt Versioning Collector."""

    PROMPT_VERSIONS = {
        "intake_parser_prompt": "v3.2-governed",
        "policy_rag_prompt": "v2.4-rego-aligned",
        "critic_reflection_prompt": "v1.8-zero-hallucination",
        "explanation_generator_prompt": "v2.1-shap-grounded",
    }

    def __init__(self, trace_file: Path | str = "artifacts/observability/langfuse_traces.jsonl") -> None:
        self.trace_file = Path(trace_file)
        self.trace_file.parent.mkdir(parents=True, exist_ok=True)

    def record_pipeline_trace(
        self,
        claim_id: str,
        order_id: str,
        decision: str,
        total_latency_ms: float,
        node_traces: List[Dict[str, Any]],
    ) -> None:
        record = {
            "trace_id": f"lf-{claim_id.lower()}",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "claim_id": claim_id,
            "order_id": order_id,
            "decision": decision,
            "total_latency_ms": round(total_latency_ms, 2),
            "prompt_versions": self.PROMPT_VERSIONS,
            "spans": node_traces,
        }
        with self.trace_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
