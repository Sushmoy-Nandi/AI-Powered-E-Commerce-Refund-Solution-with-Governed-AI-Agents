import json
import os
import re
from typing import Any, Dict, List

import httpx

from returnguard.governance.opa_engine import OPAPolicyEngine
from returnguard.storage.vault_client import HashiCorpVaultClient
from returnguard.utils.logger import logger

VALID_RETURN_REASONS = {
    "no_refund_requested",
    "unclear_intent",
    "defective_damaged",
    "wrong_item_sent",
    "late_delivery",
    "changed_mind",
    "wardrobing_suspected",
    "item_not_received_claim",
}


def _read_secret(key: str, vault: HashiCorpVaultClient) -> str:
    val = os.getenv(key) or vault.get_secret(key) or ""
    if val:
        return val.strip().strip('"').strip("'")
    try:
        import streamlit as st  # type: ignore

        if key in st.secrets:
            return str(st.secrets[key]).strip().strip('"').strip("'")
    except Exception:
        pass
    return ""


def _parse_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        lowered = val.strip().lower()
        if lowered in ("false", "0", "no", "none", "null"):
            return False
        if lowered in ("true", "1", "yes"):
            return True
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def _normalize_order_id(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s or s in ("NULL", "NONE", "N/A", "NA", "UNKNOWN"):
        return None
    match = re.search(r"ORD-\d+", s)
    return match.group(0) if match else None


class BifrostLLMGateway:
    """Bifrost LLM Gateway — model routing, rate limiting, and automatic fallback across Groq API, OpenAI API, and Local Governed NLP Engine."""

    OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"
    GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    NO_REFUND_PATTERNS = [
        r"\bno\s+need\s+(to|for)\s+(a\s+)?(refund|return)\b",
        r"\bdon'?t\s+(need|want)\s+(a\s+)?(refund|return)\b",
        r"\bdo\s+not\s+(need|want|issue|process)\s+(a\s+)?(refund|return)\b",
        r"\bno\s+refund(\s+needed|\s+required)?\b",
        r"\bnot\s+(asking|looking)\s+for\s+(a\s+)?(refund|return)\b",
        r"\bcancel\s+(my\s+|the\s+)?(refund|return)\b",
        r"\bkeep(ing)?\s+(the\s+|this\s+)?(item|product|order)\b",
        r"\bnever\s*mind.{0,20}(keep|fine|good|works?)\b",
        r"\bnothing\s+(is\s+)?wrong\b",
    ]

    POSITIVE_WORKING_PATTERNS = [
        r"\bworks?\s+(well|great|fine|perfectly|good)\b",
        r"\bworking\s+(well|great|fine|perfectly|good)\b",
        r"\bconnects?\s+(well|great|fine|perfectly|good)\b",
        r"\b(good|great|perfect|excellent)\s+(condition|quality|usb|product|item|port|screen|watch)\b",
        r"\barrived\s+(safely|in\s+good\s+condition|intact|perfectly)\b",
        r"\bno\s+(issue|issues|problem|problems|damage|defect|defects)\b",
        r"\bnot\s+(broken|damaged|defective|faulty)\b",
        r"\b(happy|satisfied|pleased)\s+with\b",
        r"\blove\s+(this|the|it)\b",
        r"\ball\s+good\b",
        r"\beverything\s+(is\s+)?(fine|good|great|working)\b",
    ]

    EXPLICIT_RETURN_DEMAND_PATTERNS = [
        r"\b(want|need|requesting|request|asking\s+for)\s+(a\s+|full\s+)?(refund|return|exchange)\b",
        r"\b(would\s+like\s+to|want\s+to|need\s+to)\s+return\b",
        r"\brefund\s+(please|now|immediately|me)\b",
        r"\bfull\s+refund\b",
        r"\bsend\s+it\s+back\b",
    ]

    def __init__(self, opa_engine: OPAPolicyEngine) -> None:
        self.opa_engine = opa_engine
        self.vault = HashiCorpVaultClient()
        self.openai_api_key = _read_secret("OPENAI_API_KEY", self.vault)
        self.groq_api_key = _read_secret("GROQ_API_KEY", self.vault)
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.call_count = 0

    def _refresh_keys_if_empty(self) -> None:
        if not self.groq_api_key:
            self.groq_api_key = _read_secret("GROQ_API_KEY", self.vault)
        if not self.openai_api_key:
            self.openai_api_key = _read_secret("OPENAI_API_KEY", self.vault)

    def active_provider_label(self) -> str:
        self._refresh_keys_if_empty()
        if self.groq_api_key:
            return f"Groq ({self.groq_model})"
        if self.openai_api_key:
            return f"OpenAI ({self.openai_model})"
        return "Local Governed NLP"

    def _call_external_llm_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any] | None:
        """Route request via Bifrost Gateway: Try Groq (fast) -> Fallback to OpenAI -> Fallback to Local Governed."""
        self._refresh_keys_if_empty()
        providers = []
        if self.groq_api_key:
            providers.append(("groq", self.GROQ_ENDPOINT, self.groq_api_key, self.groq_model))
        if self.openai_api_key:
            providers.append(("openai", self.OPENAI_ENDPOINT, self.openai_api_key, self.openai_model))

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
                    timeout=12.0,
                )
                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    parsed = json.loads(content)
                    if isinstance(parsed, dict):
                        parsed["provider"] = f"{provider_name}:{model_name}"
                        return parsed
                else:
                    logger.warning(
                        f"Bifrost provider '{provider_name}' returned HTTP {resp.status_code}: {resp.text[:200]}"
                    )
            except Exception as e:
                logger.warning(f"Bifrost provider '{provider_name}' failed, falling back: {e}")
        return None

    def parse_intake_inquiry(
        self,
        inquiry_text: str,
        fallback_reason: str | None = None,
        use_external_llm: bool = True,
    ) -> Dict[str, Any]:
        """Extract structured intent, refund_requested flag, return reason, sentiment, and urgency."""
        auth = self.opa_engine.authorize_model_call("bifrost_governed_llm_v1", caller_authenticated=True)
        if not auth["allow"]:
            raise RuntimeError(auth["reason"])

        self.call_count += 1

        # 1. Try External LLM API (Groq Llama 3.3 70B / OpenAI) if configured and enabled
        ext_res = (
            self._call_external_llm_json(
                system_prompt=(
                    "You are the ReturnGuard Intake NLP Agent. Understand English, Bengali, or Banglish customer statements accurately. "
                    "Output STRICT JSON with keys:\n"
                    "- refund_requested (boolean): false if customer says no refund needed, cancels return, praises a working item, or text has no refund/return intent.\n"
                    "- extracted_order_id (string matching 'ORD-\\d+' or null if none mentioned).\n"
                    "- detected_return_reason (exact enum: one of 'no_refund_requested', 'unclear_intent', 'defective_damaged', "
                    "'wrong_item_sent', 'late_delivery', 'changed_mind', 'wardrobing_suspected', 'item_not_received_claim').\n"
                    "- customer_sentiment (one of 'POSITIVE', 'NEUTRAL', 'FRUSTRATED').\n"
                    "- urgency (one of 'NORMAL', 'HIGH')."
                ),
                user_prompt=inquiry_text,
            )
            if use_external_llm
            else None
        )
        if ext_res and "detected_return_reason" in ext_res:
            raw_reason = str(ext_res.get("detected_return_reason", "unclear_intent")).strip().lower()
            if raw_reason not in VALID_RETURN_REASONS:
                raw_reason = "unclear_intent"
            req_bool = _parse_bool(
                ext_res.get("refund_requested"),
                default=raw_reason not in ("no_refund_requested", "unclear_intent"),
            )
            if raw_reason in ("no_refund_requested", "unclear_intent"):
                req_bool = False
            elif not req_bool:
                raw_reason = "no_refund_requested"

            sentiment = str(ext_res.get("customer_sentiment", "NEUTRAL")).strip().upper()
            if sentiment not in ("POSITIVE", "NEUTRAL", "FRUSTRATED"):
                sentiment = "NEUTRAL"
            urgency = str(ext_res.get("urgency", "NORMAL")).strip().upper()
            if urgency not in ("NORMAL", "HIGH"):
                urgency = "NORMAL"

            return {
                "provider": str(ext_res.get("provider", "external_llm")),
                "refund_requested": req_bool,
                "extracted_order_id": _normalize_order_id(ext_res.get("extracted_order_id")),
                "detected_return_reason": raw_reason,
                "customer_sentiment": sentiment,
                "urgency": urgency,
            }

        # 2. Automatic Local Governed NLP Engine (negation & intent aware)
        text_lower = inquiry_text.lower().strip()
        order_match = re.search(r"(ORD-\d+)", inquiry_text, flags=re.IGNORECASE)
        extracted_order_id = order_match.group(1).upper() if order_match else None

        explicit_no_refund = any(re.search(pat, text_lower) for pat in self.NO_REFUND_PATTERNS)
        positive_working = any(re.search(pat, text_lower) for pat in self.POSITIVE_WORKING_PATTERNS)
        explicit_return_demand = any(re.search(pat, text_lower) for pat in self.EXPLICIT_RETURN_DEMAND_PATTERNS)

        negated_defect = bool(
            re.search(r"\b(no|not|without)\s+(broken|damaged|damage|defective|defect|cracked|faulty|issue|problem)\b", text_lower)
        )
        has_defect_cue = (not negated_defect) and bool(
            re.search(
                r"\b(cracked|broken|damaged|damage|defective|stopped\s+working|does\s+not\s+power\s+on|doesn'?t\s+power\s+on|does\s+not\s+work|doesn'?t\s+work|not\s+working|does\s+not\s+connect|doesn'?t\s+connect|can'?t\s+connect|faulty|malfunction|scratched|leaking|dead\s+on\s+arrival)\b",
                text_lower,
            )
        )

        refund_requested = True
        sentiment = "NEUTRAL"

        if fallback_reason:
            detected_reason = fallback_reason
            refund_requested = fallback_reason not in ("no_refund_requested", "unclear_intent")
        elif explicit_no_refund:
            detected_reason = "no_refund_requested"
            refund_requested = False
            sentiment = "POSITIVE" if positive_working else "NEUTRAL"
        elif positive_working and not has_defect_cue and not explicit_return_demand:
            detected_reason = "no_refund_requested"
            refund_requested = False
            sentiment = "POSITIVE"
        elif any(
            w in text_lower
            for w in [
                "never got",
                "never received",
                "never at my doorstep",
                "not received",
                "missing package",
                "never arrived",
                "didn't arrive",
                "empty box",
            ]
        ):
            detected_reason = "item_not_received_claim"
            sentiment = "FRUSTRATED"
        elif any(
            w in text_lower
            for w in [
                "weekend event",
                "wearing it",
                "wore it",
                "after the party",
                "used it once",
                "tags came off",
                "removed the tags",
            ]
        ):
            detected_reason = "wardrobing_suspected"
        elif has_defect_cue:
            detected_reason = "defective_damaged"
            sentiment = "FRUSTRATED"
        elif any(
            w in text_lower
            for w in [
                "wrong item",
                "wrong color",
                "wrong size",
                "wrong model",
                "wrong watch",
                "different model",
                "different item",
                "not what i ordered",
            ]
        ):
            detected_reason = "wrong_item_sent"
        elif any(
            w in text_lower
            for w in ["arrived late", "delivered late", "too late", "after the estimated", "delayed", "late"]
        ):
            detected_reason = "late_delivery"
        elif any(
            w in text_lower
            for w in [
                "changed my mind",
                "change of mind",
                "no longer need",
                "don't want",
                "do not want",
                "didn't like",
                "don't like",
                "doesn't fit",
                "too small",
                "too big",
            ]
        ) or explicit_return_demand:
            detected_reason = "changed_mind"
        else:
            detected_reason = "unclear_intent"
            refund_requested = False

        urgency = (
            "HIGH"
            if refund_requested
            and any(w in text_lower for w in ["immediately", "urgent", "now!", "never got"])
            else "NORMAL"
        )
        if refund_requested and any(w in text_lower for w in ["immediately", "never got"]):
            sentiment = "FRUSTRATED"

        return {
            "provider": "local_governed_nlp",
            "refund_requested": refund_requested,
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
        customer_statement: str = "",
        extracted_reason: str = "",
        use_external_llm: bool = True,
    ) -> Dict[str, str]:
        """Generate grounded customer notification and supervisor reasoning summary with zero hallucinations."""
        self.call_count += 1
        shap_str = ", ".join(
            f"{item['feature']} ({item['shap_impact']:+.3f})" for item in top_shap[:3]
        )

        # 1. Try External API (Groq / OpenAI) if configured and enabled
        ext_exp = (
            self._call_external_llm_json(
                system_prompt=(
                    "You are the ReturnGuard Explanation & Audit Agent. Do not hallucinate or contradict the deterministic OPA decision. "
                    "Output STRICT JSON with keys 'customer_message' (concise 2-sentence polite customer reply) and "
                    "'supervisor_summary' (concise technical audit summary citing decision, risk score, policy checks, and top SHAP drivers)."
                ),
                user_prompt=json.dumps(
                    {
                        "claim_id": claim_id,
                        "order_id": order_id,
                        "decision": decision,
                        "item_price": item_price,
                        "combined_risk_score": combined_risk_score,
                        "behavior_label": behavior_label,
                        "extracted_reason": extracted_reason,
                        "customer_statement": customer_statement,
                        "policy_violations": policy_violations,
                        "guardrail_notes": guardrail_notes,
                        "top_shap": shap_str,
                    }
                ),
            )
            if use_external_llm
            else None
        )
        if ext_exp and "customer_message" in ext_exp and "supervisor_summary" in ext_exp:
            return {
                "provider": str(ext_exp.get("provider", "external_llm")),
                "customer_message": str(ext_exp["customer_message"]),
                "supervisor_summary": str(ext_exp["supervisor_summary"]),
            }

        # 2. Automatic Local Governed Fallback
        if decision == "NO_REFUND_NEEDED":
            customer_msg = (
                f"Thank you for your feedback on Order {order_id} (Ref {claim_id})! "
                f"Because your message indicates the product is working well and no refund is needed, "
                f"no refund payout has been initiated and your ticket has been closed with no action required."
            )
            supervisor_summary = (
                f"[NO REFUND NEEDED — CLOSED] Order {order_id} (${item_price:.2f}). "
                f"Intake NLP & OPA Gate detected positive feedback / explicit no-refund intent; "
                f"autonomous payout blocked ($0.00 disbursed). Behavioral Risk = {combined_risk_score:.3f} ('{behavior_label}')."
            )
        elif decision == "AUTO_APPROVED":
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
            "provider": "local_governed_nlp",
            "customer_message": customer_msg,
            "supervisor_summary": supervisor_summary,
        }
