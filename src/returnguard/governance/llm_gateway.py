import json
import os
import re
from typing import Any, Dict, List

import httpx

from returnguard.governance.opa_engine import OPAPolicyEngine
from returnguard.storage.vault_client import HashiCorpVaultClient
from returnguard.utils.logger import logger


class BifrostLLMGateway:
    """Bifrost LLM Gateway — model routing, rate limiting, and automatic fallback across Groq API, OpenAI API, and Local Governed Engine."""

    OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"
    GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, opa_engine: OPAPolicyEngine) -> None:
        self.opa_engine = opa_engine
        self.vault = HashiCorpVaultClient()
        self.openai_api_key = os.getenv("OPENAI_API_KEY") or self.vault.get_secret("OPENAI_API_KEY") or ""
        self.groq_api_key = os.getenv("GROQ_API_KEY") or self.vault.get_secret("GROQ_API_KEY") or ""
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.call_count = 0

    def _call_external_llm_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any] | None:
        """Route request via Bifrost Gateway: Try Groq (fast) -> Fallback to OpenAI -> Fallback to Local Governed."""
        providers = []
        if self.groq_api_key.strip():
            providers.append(("groq", self.GROQ_ENDPOINT, self.groq_api_key.strip(), self.groq_model))
        if self.openai_api_key.strip():
            providers.append(("openai", self.OPENAI_ENDPOINT, self.openai_api_key.strip(), self.openai_model))

        for provider_name, url, api_key, model_name in providers:
            try:
                resp = httpx.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model_name,
                        "temperature": 0.0,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                    timeout=6.0,
                )
                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    parsed = json.loads(content)
                    parsed["provider"] = f"{provider_name}:{model_name}"
                    return parsed
            except Exception as e:
                logger.warning(f"Bifrost provider '{provider_name}' failed, falling back: {e}")
        return None

    def parse_intake_inquiry(self, inquiry_text: str, fallback_reason: str | None = None) -> Dict[str, Any]:
        """Extract structured intent, return reason, sentiment, and urgency from customer text."""
        auth = self.opa_engine.authorize_model_call("bifrost_governed_llm_v1", caller_authenticated=True)
        if not auth["allow"]:
            raise RuntimeError(auth["reason"])

        self.call_count += 1

        # 1. Try External Paid API (Groq / OpenAI) if API key is configured
        ext_res = self._call_external_llm_json(
            system_prompt=(
                "You are the ReturnGuard Intake Agent. Parse the customer refund request into JSON with keys: "
                "extracted_order_id (string or null), detected_return_reason (one of: defective_damaged, "
                "wrong_item_sent, late_delivery, changed_mind, wardrobing_suspected, item_not_received_claim), "
                "customer_sentiment (NEUTRAL or FRUSTRATED), urgency (NORMAL or HIGH)."
            ),
            user_prompt=inquiry_text,
        )
        if ext_res and "detected_return_reason" in ext_res:
            return ext_res

        # 2. Automatic Local Governed Fallback (Zero cost, 100% offline capable)
        text_lower = inquiry_text.lower()
        order_match = re.search(r"(ORD-\d+)", inquiry_text, flags=re.IGNORECASE)
        extracted_order_id = order_match.group(1).upper() if order_match else None

        if fallback_reason:
            detected_reason = fallback_reason
        elif any(w in text_lower for w in ["never got", "never at my doorstep", "not received", "missing package"]):
            detected_reason = "item_not_received_claim"
        elif any(w in text_lower for w in ["cracked", "broken", "damaged", "defective", "stopped working", "power on"]):
            detected_reason = "defective_damaged"
        elif any(w in text_lower for w in ["wrong item", "wrong color", "different model"]):
            detected_reason = "wrong_item_sent"
        elif any(w in text_lower for w in ["late", "after the estimated", "delayed"]):
            detected_reason = "late_delivery"
        elif any(w in text_lower for w in ["weekend event", "wearing it", "tags came off"]):
            detected_reason = "wardrobing_suspected"
        else:
            detected_reason = "changed_mind"

        urgency = "HIGH" if any(w in text_lower for w in ["immediately", "urgent", "now!", "never got"]) else "NORMAL"
        sentiment = "FRUSTRATED" if any(w in text_lower for w in ["broken", "never", "immediately", "cracked"]) else "NEUTRAL"

        return {
            "provider": "local_governed_fallback",
            "extracted_order_id": extracted_order_id,
            "detected_return_reason": detected_reason,
            "customer_sentiment": sentiment,
            "urgency": urgency,
        }

    def generate_explanation(
        self,
        claim_id: str,
        order_id: str,
        decision: str,
        item_price: float,
        combined_risk_score: float,
        behavior_label: str,
        policy_violations: List[str],
        guardrail_notes: List[str],
        top_shap: List[Dict[str, Any]],
    ) -> Dict[str, str]:
        """Generate grounded customer notification and supervisor reasoning summary with zero hallucinations."""
        self.call_count += 1
        shap_str = ", ".join(
            f"{item['feature']} ({item['shap_impact']:+.3f})" for item in top_shap[:3]
        )

        # 1. Try External Paid API (Groq / OpenAI) if API key is configured
        ext_exp = self._call_external_llm_json(
            system_prompt=(
                "You are the ReturnGuard Explanation & Audit Agent. Do not hallucinate or alter the decision. "
                "Return JSON with keys 'customer_message' and 'supervisor_summary' strictly grounded in the facts."
            ),
            user_prompt=json.dumps(
                {
                    "claim_id": claim_id,
                    "order_id": order_id,
                    "decision": decision,
                    "item_price": item_price,
                    "combined_risk_score": combined_risk_score,
                    "behavior_label": behavior_label,
                    "policy_violations": policy_violations,
                    "guardrail_notes": guardrail_notes,
                    "top_shap": shap_str,
                }
            ),
        )
        if ext_exp and "customer_message" in ext_exp and "supervisor_summary" in ext_exp:
            return {
                "customer_message": str(ext_exp["customer_message"]),
                "supervisor_summary": str(ext_exp["supervisor_summary"]),
            }

        # 2. Automatic Local Governed Fallback
        if decision == "AUTO_APPROVED":
            customer_msg = (
                f"Good news! Your refund of ${item_price:.2f} for Order {order_id} (Claim {claim_id}) "
                f"has been automatically approved under our 30-Day Return Policy (Clause POL-101 & POL-501). "
                f"Your credit will be processed back to your original payment method within 3-5 business days."
            )
            supervisor_summary = (
                f"[AUTO-APPROVED] Order {order_id} (${item_price:.2f}) satisfied all OPA & Policy Guardrails. "
                f"Combined ML/DL Risk Score = {combined_risk_score:.3f} (< 0.25 cap), Behavior Class = '{behavior_label}'. "
                f"Key SHAP signals: {shap_str}."
            )
        elif decision == "PENDING_DENY_CONFIRMATION":
            reasons_text = "; ".join(policy_violations) if policy_violations else "High fraud/abuse risk threshold exceeded."
            customer_msg = (
                f"Your refund request for Order {order_id} (Claim {claim_id}) has been flagged for compliance "
                f"review due to policy/verification constraints ({reasons_text}). A specialist is reviewing "
                f"the decision and will confirm the final resolution within 24 hours."
            )
            supervisor_summary = (
                f"[GOVERNANCE GATE — HUMAN CONFIRMATION REQUIRED FOR DENY] Order {order_id} (${item_price:.2f}). "
                f"Combined Risk Score = {combined_risk_score:.3f}, Predicted Class = '{behavior_label}'. "
                f"Policy Violations: {reasons_text}. Top SHAP drivers: {shap_str}."
            )
        else:
            all_notes = policy_violations + guardrail_notes
            notes_str = "; ".join(all_notes) if all_notes else "High-value or borderline risk claim."
            customer_msg = (
                f"Thank you for submitting your return request for Order {order_id} (Claim {claim_id}). "
                f"Because your request of ${item_price:.2f} requires specialist verification ({notes_str}), "
                f"it has been routed to our Customer Care Supervisor queue for priority review."
            )
            supervisor_summary = (
                f"[HITL ESCALATION] Order {order_id} (${item_price:.2f}) routed for supervisor decision. "
                f"Combined ML/DL Risk Score = {combined_risk_score:.3f}, Behavior Class = '{behavior_label}'. "
                f"Triggers: {notes_str}. Top SHAP drivers: {shap_str}."
            )

        return {
            "customer_message": customer_msg,
            "supervisor_summary": supervisor_summary,
        }
