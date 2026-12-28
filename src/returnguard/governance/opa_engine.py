from typing import Any, Dict, List, Set

from returnguard.config.configuration import ConfigurationManager
from returnguard.utils.logger import logger


class OPAPolicyEngine:
    """Open Policy Agent (OPA) Governance Evaluator — enforces allow/deny for tool & model calls and fails closed."""

    APPROVED_TOOLS: Set[str] = {
        "lookup_order_record",
        "query_policy_rag_vector_store",
        "verify_return_image_forensics",
        "score_customer_behavior_ml",
        "compute_shap_explanations",
        "append_hash_chained_audit_log",
    }

    APPROVED_MODELS: Set[str] = {
        "xgboost_return_fraud_v1",
        "random_forest_return_fraud_v1",
        "logistic_regression_return_fraud_v1",
        "pytorch_return_risk_net_v1",
        "clip_image_forensics_v1",
        "bifrost_governed_llm_v1",
    }

    def __init__(self) -> None:
        cfg_mgr = ConfigurationManager()
        self.gov_cfg = cfg_mgr.get_governance_config()

    def authorize_tool_call(self, tool_name: str, caller_authenticated: bool = True) -> Dict[str, Any]:
        """Fail-closed authorization gate for MCP tool execution."""
        try:
            allowed = bool(caller_authenticated and (tool_name in self.APPROVED_TOOLS))
            reason = (
                f"OPA authorized MCP tool '{tool_name}'."
                if allowed
                else f"OPA BLOCKED unauthorized or unauthenticated tool '{tool_name}' (fail-closed)."
            )
            return {"allow": allowed, "tool_name": tool_name, "reason": reason}
        except Exception as e:
            logger.error(f"OPA tool evaluation error (failing closed): {e}")
            return {"allow": False, "tool_name": tool_name, "reason": "OPA internal error — failed closed."}

    def authorize_model_call(self, model_id: str, caller_authenticated: bool = True) -> Dict[str, Any]:
        """Fail-closed authorization gate for ML/DL/LLM model invocation."""
        try:
            allowed = bool(caller_authenticated and (model_id in self.APPROVED_MODELS))
            return {
                "allow": allowed,
                "model_id": model_id,
                "reason": "Authorized model." if allowed else f"OPA blocked unregistered model '{model_id}'.",
            }
        except Exception:
            return {"allow": False, "model_id": model_id, "reason": "OPA error — failed closed."}

    def evaluate_return_governance(self, policy_input: Dict[str, Any]) -> Dict[str, Any]:
        """Deterministic evaluation of return policy, risk threshold (<0.25), and monetary cap (<$50)."""
        try:
            days = int(policy_input.get("days_since_delivery", 999))
            delay = int(policy_input.get("delivery_delay_days", 0))
            category = str(policy_input.get("product_category", ""))
            reason = str(policy_input.get("return_reason", "changed_mind"))
            refund_requested = bool(policy_input.get("refund_requested", True))
            order_id_mismatch = bool(policy_input.get("order_id_mismatch", False))
            prompt_injection_detected = bool(policy_input.get("prompt_injection_detected", False))
            security_flags = list(policy_input.get("security_flags", []))
            has_tags = bool(policy_input.get("has_original_tags", False))
            price = float(policy_input.get("item_price", 9999.0))
            risk_score = float(policy_input.get("risk_score", 1.0))
            img_match = float(policy_input.get("image_match_score", 0.0))
            ai_prob = float(policy_input.get("ai_generated_image_prob", 1.0))

            violations: List[str] = []
            guardrail_notes: List[str] = []

            # -1. Deterministic Prompt-Injection / Adversarial Override Firewall (SEC-001..005)
            if prompt_injection_detected:
                flags_str = ", ".join(security_flags) if security_flags else "Adversarial override pattern"
                violations.append(
                    f"SEC-BLOCK Violation: Prompt injection / policy-override attempt blocked ({flags_str})."
                )

            # 0. Intake Intent & Order-ID Cross-Check (POL-000 / POL-001)
            intent_valid = (not prompt_injection_detected) and refund_requested and reason not in (
                "no_refund_requested",
                "unclear_intent",
            )
            if not prompt_injection_detected and (reason == "no_refund_requested" or not refund_requested):
                if reason == "no_refund_requested":
                    violations.append(
                        "POL-000 Intake Gate: Customer statement indicates satisfaction / no refund requested."
                    )
                else:
                    violations.append(
                        "POL-000 Intake Gate: Customer statement does not specify a clear return or refund reason."
                    )
            if order_id_mismatch:
                guardrail_notes.append(
                    "POL-001 Verification Gate: Order ID cited in statement does not match submitted Order ID."
                )

            # 1. Return window check (POL-101 & POL-102)
            within_window = (days <= self.gov_cfg.return_window_days) or (
                delay > 3 and days <= self.gov_cfg.late_delivery_grace_days
            )
            if not within_window:
                violations.append(
                    f"POL-101 Violation: Claim submitted {days} days post-delivery (exceeds {self.gov_cfg.return_window_days}-day window)."
                )

            # 2. Category eligibility check (POL-201)
            restricted = category in self.gov_cfg.non_returnable_categories
            damage_exception = (
                reason == "defective_damaged"
                and days <= 7
                and img_match >= 0.70
                and ai_prob < 0.25
            )
            category_eligible = (not restricted) or damage_exception
            if not category_eligible:
                violations.append(
                    f"POL-201 Violation: Product category '{category}' is hygiene/safety restricted and non-returnable."
                )

            # 3. Original tags check (POL-301)
            if not has_tags:
                violations.append(
                    "POL-301 Violation: Original manufacturer tags are missing (wardrobing protection rule)."
                )

            # 4. Vision & AI-image forensics check (POL-401)
            image_valid = (img_match >= self.gov_cfg.min_clip_image_match) and (
                ai_prob <= self.gov_cfg.max_ai_image_prob
            )
            if img_match < self.gov_cfg.min_clip_image_match:
                violations.append(
                    f"POL-401 Violation: Image-product match score ({img_match:.2f}) below minimum threshold ({self.gov_cfg.min_clip_image_match})."
                )
            if ai_prob > self.gov_cfg.max_ai_image_prob:
                violations.append(
                    f"POL-401 Alert: High synthetic/AI-generated image probability ({ai_prob:.2f} > {self.gov_cfg.max_ai_image_prob})."
                )

            within_policy = intent_valid and within_window and category_eligible and has_tags and image_valid

            # 5. Deterministic Auto-Approve Gate (POL-501: within policy + no ID mismatch + risk < 0.25 + price < $50)
            below_amount_cap = price < self.gov_cfg.auto_approve_max_amount
            below_risk_cap = risk_score < self.gov_cfg.auto_approve_max_risk_score
            allow_auto_approve = bool(
                within_policy and (not order_id_mismatch) and below_amount_cap and below_risk_cap
            )

            if not below_amount_cap:
                guardrail_notes.append(
                    f"POL-501 Cap: Refund amount (${price:.2f}) >= automated threshold (${self.gov_cfg.auto_approve_max_amount:.2f})."
                )
            if not below_risk_cap:
                guardrail_notes.append(
                    f"POL-501 Risk Gate: Combined risk score ({risk_score:.3f}) >= automated ceiling ({self.gov_cfg.auto_approve_max_risk_score})."
                )

            return {
                "within_policy": within_policy,
                "allow_auto_approve": allow_auto_approve,
                "require_human_review": not allow_auto_approve,
                "policy_violations": violations,
                "guardrail_notes": guardrail_notes,
                "image_forensics_passed": image_valid,
            }
        except Exception as e:
            logger.error(f"OPA governance evaluation failed (failing closed): {e}")
            return {
                "within_policy": False,
                "allow_auto_approve": False,
                "require_human_review": True,
                "policy_violations": [f"OPA fail-closed error: {e}"],
                "guardrail_notes": ["System failed closed to human review."],
                "image_forensics_passed": False,
            }
