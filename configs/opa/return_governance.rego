package returnguard.governance

default allow_auto_approve := false
default require_human_review := true
default allow_tool_call := false

# Approved MCP Tools Registry (IBM ContextForge / OPA Gate)
approved_tools := {
    "lookup_order_record",
    "query_policy_rag_vector_store",
    "verify_return_image_forensics",
    "score_customer_behavior_ml",
    "compute_shap_explanations",
    "append_hash_chained_audit_log"
}

allow_tool_call if {
    input.tool_name in approved_tools
    input.caller_authenticated == true
}

# Non-returnable product categories unless item arrived damaged/wrong and courier delivered late
non_returnable_categories := {
    "health_beauty",
    "underwear_beachwear",
    "food_drink",
    "diapers_and_hygiene",
    "gift_cards_vouchers"
}

within_return_window if {
    input.days_since_delivery <= 30
}

within_return_window if {
    input.delivery_delay_days > 3
    input.days_since_delivery <= 45
}

category_eligible if {
    not input.product_category in non_returnable_categories
}

category_eligible if {
    input.return_reason == "defective_damaged"
    input.days_since_delivery <= 7
    input.image_match_score >= 0.70
    input.ai_generated_image_prob < 0.25
}

image_evidence_valid if {
    input.image_match_score >= 0.55
    input.ai_generated_image_prob <= 0.40
}

# Deterministic Auto-Approve Rule (Proposal Section 4: no prompt injection, valid refund intent, within policy, risk < 0.25, amount < $50)
allow_auto_approve if {
    not input.prompt_injection_detected
    input.refund_requested == true
    not input.order_id_mismatch
    within_return_window
    category_eligible
    input.has_original_tags == true
    input.item_price < 50.0
    input.risk_score < 0.25
    image_evidence_valid
}

# Human Confirmation Required for Deny or High-Risk/High-Value Escalation
require_human_review if {
    not allow_auto_approve
}
