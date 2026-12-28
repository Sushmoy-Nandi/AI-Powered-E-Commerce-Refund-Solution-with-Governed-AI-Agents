from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ReturnDecisionStatus(str, Enum):
    AUTO_APPROVED = "AUTO_APPROVED"
    NO_REFUND_NEEDED = "NO_REFUND_NEEDED"
    ESCALATED_HITL = "ESCALATED_HITL"
    PENDING_DENY_CONFIRMATION = "PENDING_DENY_CONFIRMATION"
    SUPERVISOR_APPROVED = "SUPERVISOR_APPROVED"
    SUPERVISOR_DENIED = "SUPERVISOR_DENIED"
    REJECTED_DATA_QUALITY = "REJECTED_DATA_QUALITY"


class ReturnBehaviorClass(str, Enum):
    LEGITIMATE_RETURN = "Legitimate Return"
    POLICY_ABUSER = "Policy Abuser"
    FRAUDULENT_RETURN = "Fraudulent Return"


class CustomerReturnRequest(BaseModel):
    claim_id: Optional[str] = Field(default=None, description="Unique refund claim identifier")
    order_id: str = Field(..., min_length=3, description="Olist Order ID")
    customer_id: str = Field(..., min_length=3, description="Unique Customer Identifier")
    customer_inquiry_text: str = Field(
        ...,
        min_length=5,
        description="Natural language refund inquiry submitted by customer",
    )
    product_category: str = Field(default="electronics", description="English product category")
    item_price: float = Field(..., gt=0.0, description="Product price in USD")
    freight_value: float = Field(default=5.50, ge=0.0, description="Shipping freight cost")
    payment_type: str = Field(default="credit_card", description="Payment method used")
    days_since_delivery: int = Field(..., ge=0, description="Days elapsed since delivery")
    delivery_delay_days: int = Field(default=0, description="Days delivered after estimate")
    customer_account_age_days: int = Field(default=365, ge=1)
    total_orders_count: int = Field(default=8, ge=1)
    historical_returns_count: int = Field(default=1, ge=0)
    return_velocity_30d: int = Field(default=1, ge=0)
    prior_disputes_count: int = Field(default=0, ge=0)
    review_score: int = Field(default=3, ge=1, le=5)
    has_original_tags: bool = Field(default=True)
    receipt_provided: bool = Field(default=True)
    return_reason: Optional[str] = Field(default=None)
    image_match_score: float = Field(default=0.88, ge=0.0, le=1.0)
    ai_generated_image_prob: float = Field(default=0.06, ge=0.0, le=1.0)


class AgentNodeTrace(BaseModel):
    node_index: int
    node_name: str
    status: str
    latency_ms: float
    summary: str
    outputs: Dict[str, Any] = Field(default_factory=dict)


class PolicyCitation(BaseModel):
    clause_id: str
    title: str
    relevance_score: float
    excerpt: str


class GovernedReturnResponse(BaseModel):
    claim_id: str
    order_id: str
    customer_id: str
    decision: ReturnDecisionStatus
    behavior_prediction: ReturnBehaviorClass
    risk_score_ml: float
    risk_score_dl: float
    combined_risk_score: float
    within_policy: bool
    policy_violations: List[str]
    policy_citations: List[PolicyCitation]
    image_forensics_passed: bool
    critic_approved: bool
    critic_notes: str
    opa_allow_auto: bool
    requires_human_confirmation: bool
    prompt_injection_detected: bool = False
    security_flags: List[str] = Field(default_factory=list)
    customer_message: str
    supervisor_summary: str
    shap_top_features: List[Dict[str, Any]]
    agent_traces: List[AgentNodeTrace]
    audit_hash: str
    total_latency_ms: float


class SupervisorReviewAction(BaseModel):
    claim_id: str
    supervisor_id: str = Field(..., min_length=2)
    action: str = Field(..., pattern="^(APPROVE|DENY)$")
    override_notes: str = Field(..., min_length=5)
