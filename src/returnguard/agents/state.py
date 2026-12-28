from dataclasses import dataclass, field
from typing import Any, Dict, List

from returnguard.entity.return_schema import (
    AgentNodeTrace,
    CustomerReturnRequest,
    PolicyCitation,
    ReturnBehaviorClass,
    ReturnDecisionStatus,
)


@dataclass
class ReturnPipelineState:
    """State object carried through the 10-node ReturnGuard LangGraph pipeline."""

    claim_id: str
    request: CustomerReturnRequest
    data_quality_passed: bool = True
    data_quality_issues: List[str] = field(default_factory=list)
    prompt_injection_detected: bool = False
    security_severity: str = "NONE"
    security_flags: List[str] = field(default_factory=list)
    security_evidence: List[str] = field(default_factory=list)
    execution_plan: List[str] = field(default_factory=list)

    # Node 3: Intake outputs
    extracted_order_id: str | None = None
    order_id_mismatch: bool = False
    refund_requested: bool = True
    extracted_return_reason: str = "changed_mind"
    customer_sentiment: str = "NEUTRAL"
    urgency: str = "NORMAL"

    # Node 4: Policy (RAG) outputs
    policy_citations: List[PolicyCitation] = field(default_factory=list)

    # Node 5: Image Forensics outputs
    image_forensics_passed: bool = True
    forensic_flags: List[str] = field(default_factory=list)

    # Node 6: Behavior ML/DL outputs
    risk_score_ml: float = 0.0
    risk_score_dl: float = 0.0
    combined_risk_score: float = 0.0
    behavior_prediction: ReturnBehaviorClass = ReturnBehaviorClass.LEGITIMATE_RETURN
    shap_top_features: List[Dict[str, Any]] = field(default_factory=list)

    # Node 7: Preliminary Decision outputs
    candidate_decision: str = "ESCALATED_HITL"
    within_policy: bool = True
    policy_violations: List[str] = field(default_factory=list)
    guardrail_notes: List[str] = field(default_factory=list)

    # Node 8: Critic Agent outputs
    critic_approved: bool = True
    critic_notes: str = ""

    # Node 9: Explanation Agent outputs
    customer_message: str = ""
    supervisor_summary: str = ""

    # Node 10: Governance Gate (OPA + HITL + Hash-Chained Audit)
    final_decision: ReturnDecisionStatus = ReturnDecisionStatus.ESCALATED_HITL
    opa_allow_auto: bool = False
    requires_human_confirmation: bool = True
    audit_hash: str = ""
    agent_traces: List[AgentNodeTrace] = field(default_factory=list)
    total_latency_ms: float = 0.0
