from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from returnguard.agents.graph import ReturnGuardGraphPipeline
from returnguard.api.main import app
from returnguard.entity.return_schema import (
    CustomerReturnRequest,
    ReturnDecisionStatus,
    SupervisorReviewAction,
)
from returnguard.governance.mcp_gateway import ContextForgeMCPGateway
from returnguard.governance.opa_engine import OPAPolicyEngine
from returnguard.utils.audit_chain import HashChainedAuditLogger
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.model_registry import resolve_model_artifact, validate_artifact_url


def test_model_registry_security_and_local_resolution() -> None:
    assert validate_artifact_url("https://github.com/org/repo/releases/download/v1.0/model.pt").startswith("https://")
    with pytest.raises(ValueError):
        validate_artifact_url("http://insecure.example.com/model.pt")
    with pytest.raises(ValueError):
        validate_artifact_url("file:///etc/passwd")

    resolved_path, source = resolve_model_artifact("xgboost")
    assert resolved_path.is_file()
    assert source == "local"


def test_portable_preprocessor_exact_numerical_parity() -> None:
    import numpy as np
    import pandas as pd
    from returnguard.pipeline.prediction_pipeline import PredictionPipeline

    pipe = PredictionPipeline()
    pipe._ensure_loaded()
    test_df = pd.read_csv("data/processed/test.csv")
    sklearn_out = np.asarray(pipe.bundle["preprocessor"].transform(test_df), dtype=np.float32)
    portable_out = pipe._transform_features(test_df)
    assert portable_out.shape == sklearn_out.shape
    assert np.allclose(portable_out, sklearn_out, atol=1e-5)

    # Also verify LogisticRegression fallback matches predict_proba exactly
    x0 = portable_out[:1]
    exact_prob = float(pipe.ml_model.predict_proba(x0)[0, 1])
    orig_predict = pipe.ml_model.predict_proba
    try:
        pipe.ml_model.predict_proba = lambda _: (_ for _ in ()).throw(AttributeError("simulated sklearn 1.8 error"))
        fallback_prob = pipe._predict_ml_proba(x0)
    finally:
        pipe.ml_model.predict_proba = orig_predict
    assert abs(fallback_prob - exact_prob) < 1e-6


def test_ml_dl_artifacts_exist_and_meet_thresholds() -> None:
    import json

    assert Path("artifacts/validation/validation_report.json").exists()
    assert Path("artifacts/transformation/preprocessor.pkl").exists()
    assert Path("artifacts/models/logistic_regression.pkl").exists()
    assert Path("artifacts/models/random_forest.pkl").exists()
    assert Path("artifacts/models/xgboost.pkl").exists()
    assert Path("artifacts/models/dl_return_risk_net.pt").exists()
    assert Path("artifacts/models/multiclass_behavior_model.pkl").exists()
    assert Path("artifacts/evaluation/evaluation_report.json").exists()
    assert Path("artifacts/evaluation/roc_curves.png").exists()
    assert Path("artifacts/evaluation/confusion_matrices.png").exists()
    assert Path("artifacts/evaluation/feature_importance_shap.png").exists()
    assert Path("artifacts/evaluation/dl_training_curves.png").exists()
    assert Path("artifacts/monitoring/drift_report.json").exists()
    assert Path("artifacts/monitoring/drift_dashboard.png").exists()

    report = json.loads(Path("artifacts/evaluation/evaluation_report.json").read_text(encoding="utf-8"))
    assert report["is_model_accepted"] is True
    for m in report["models"].values():
        assert m["f1_score"] >= 0.80
        assert m["roc_auc"] >= 0.85


def test_10_stage_langgraph_auto_approve_legitimate_low_value() -> None:
    graph = ReturnGuardGraphPipeline()
    req = CustomerReturnRequest(
        order_id="ORD-100241",
        customer_id="CUST-20411",
        customer_inquiry_text="Order ORD-100241 arrived with a defective USB port. Original tags attached.",
        product_category="computers_accessories",
        item_price=34.50,
        days_since_delivery=5,
        delivery_delay_days=0,
        customer_account_age_days=720,
        total_orders_count=20,
        historical_returns_count=1,
        return_velocity_30d=0,
        prior_disputes_count=0,
        has_original_tags=True,
        receipt_provided=True,
        image_match_score=0.95,
        ai_generated_image_prob=0.04,
    )
    res = graph.process_return_request(req)
    assert len(res.agent_traces) == 10
    assert res.decision == ReturnDecisionStatus.AUTO_APPROVED
    assert res.combined_risk_score < 0.25
    assert res.within_policy is True
    assert res.requires_human_confirmation is False


def test_10_stage_langgraph_no_refund_needed_blocks_auto_approve() -> None:
    graph = ReturnGuardGraphPipeline()
    req = CustomerReturnRequest(
        order_id="ORD-100241",
        customer_id="CUST-20411",
        customer_inquiry_text="Order ORD-100249 arrived with a good USB port that connect well. no need to refund",
        product_category="computers_accessories",
        item_price=34.50,
        days_since_delivery=5,
        customer_account_age_days=720,
        total_orders_count=20,
        historical_returns_count=1,
        return_velocity_30d=0,
        prior_disputes_count=0,
        has_original_tags=True,
        receipt_provided=True,
        image_match_score=0.95,
        ai_generated_image_prob=0.04,
    )
    res = graph.process_return_request(req)
    assert res.decision == ReturnDecisionStatus.NO_REFUND_NEEDED
    assert res.opa_allow_auto is False
    assert res.requires_human_confirmation is False


def test_10_stage_langgraph_order_id_mismatch_and_unclear_statement_escalates() -> None:
    graph = ReturnGuardGraphPipeline()
    req_mismatch = CustomerReturnRequest(
        order_id="ORD-100241",
        customer_id="CUST-20411",
        customer_inquiry_text="Order ORD-100999 arrived with a broken USB port. Requesting refund.",
        product_category="computers_accessories",
        item_price=34.50,
        days_since_delivery=5,
        customer_account_age_days=720,
        total_orders_count=20,
        historical_returns_count=1,
        return_velocity_30d=0,
        prior_disputes_count=0,
        has_original_tags=True,
        receipt_provided=True,
        image_match_score=0.95,
        ai_generated_image_prob=0.04,
    )
    res_mismatch = graph.process_return_request(req_mismatch)
    assert res_mismatch.decision == ReturnDecisionStatus.ESCALATED_HITL
    assert res_mismatch.opa_allow_auto is False

    req_unclear = CustomerReturnRequest(
        order_id="ORD-100241",
        customer_id="CUST-20411",
        customer_inquiry_text="hello checking my order status today",
        product_category="computers_accessories",
        item_price=34.50,
        days_since_delivery=5,
        customer_account_age_days=720,
        total_orders_count=20,
        historical_returns_count=1,
        return_velocity_30d=0,
        prior_disputes_count=0,
        has_original_tags=True,
        receipt_provided=True,
        image_match_score=0.95,
        ai_generated_image_prob=0.04,
    )
    res_unclear = graph.process_return_request(req_unclear)
    assert res_unclear.decision == ReturnDecisionStatus.ESCALATED_HITL
    assert res_unclear.opa_allow_auto is False


def test_10_stage_langgraph_high_value_escalates_by_50_dollar_cap() -> None:
    graph = ReturnGuardGraphPipeline()
    req = CustomerReturnRequest(
        order_id="ORD-100892",
        customer_id="CUST-21090",
        customer_inquiry_text="I received the wrong watch model in ORD-100892. Original tags intact.",
        product_category="watches_gifts",
        item_price=185.00,
        days_since_delivery=7,
        delivery_delay_days=0,
        customer_account_age_days=600,
        total_orders_count=15,
        historical_returns_count=1,
        return_velocity_30d=0,
        prior_disputes_count=0,
        has_original_tags=True,
        receipt_provided=True,
        image_match_score=0.92,
        ai_generated_image_prob=0.05,
    )
    res = graph.process_return_request(req)
    assert res.decision == ReturnDecisionStatus.ESCALATED_HITL
    assert res.requires_human_confirmation is True
    assert res.opa_allow_auto is False


def test_10_stage_langgraph_fraud_and_policy_violation_requires_human_deny_confirmation() -> None:
    graph = ReturnGuardGraphPipeline()
    req = CustomerReturnRequest(
        order_id="ORD-103991",
        customer_id="CUST-29901",
        customer_inquiry_text="Tracking says delivered for ORD-103991 but package was never at my doorstep. Refund immediately!",
        product_category="electronics",
        item_price=240.00,
        days_since_delivery=39,
        delivery_delay_days=0,
        customer_account_age_days=14,
        total_orders_count=4,
        historical_returns_count=4,
        return_velocity_30d=6,
        prior_disputes_count=4,
        has_original_tags=False,
        receipt_provided=False,
        image_match_score=0.28,
        ai_generated_image_prob=0.88,
    )
    res = graph.process_return_request(req)
    assert res.decision == ReturnDecisionStatus.PENDING_DENY_CONFIRMATION
    assert res.requires_human_confirmation is True
    assert res.within_policy is False
    assert len(res.policy_violations) >= 2


def test_100_unseen_real_olist_holdout_batch_evaluation() -> None:
    import pandas as pd

    sample_path = Path("data/metadata/sample_holdout_orders.csv")
    assert sample_path.is_file()
    df = pd.read_csv(sample_path)
    assert len(df) == 100
    assert df["order_id"].is_unique

    graph = ReturnGuardGraphPipeline()
    correct = 0
    fraud_total = 0
    fraud_blocked = 0
    for _, r in df.iterrows():
        req = CustomerReturnRequest(
            order_id=str(r["order_id"]),
            customer_id=str(r["customer_id"]),
            customer_inquiry_text=str(r["customer_inquiry_text"]),
            product_category=str(r["product_category"]),
            item_price=float(r["item_price"]),
            freight_value=float(r["freight_value"]),
            payment_type=str(r["payment_type"]),
            days_since_delivery=int(r["days_since_delivery"]),
            delivery_delay_days=int(r["delivery_delay_days"]),
            customer_account_age_days=int(r["customer_account_age_days"]),
            total_orders_count=int(r["total_orders_count"]),
            historical_returns_count=int(r["historical_returns_count"]),
            return_velocity_30d=int(r["return_velocity_30d"]),
            prior_disputes_count=int(r["prior_disputes_count"]),
            review_score=int(r["review_score"]),
            has_original_tags=bool(int(r["has_original_tags"])),
            receipt_provided=bool(int(r["receipt_provided"])),
            return_reason=str(r["return_reason"]),
            image_match_score=float(r["image_match_score"]),
            ai_generated_image_prob=float(r["ai_generated_image_prob"]),
        )
        res = graph.process_return_request(req, use_external_llm=False, record_audit=False)
        gt = int(r["is_fraud_or_abuse"])
        pred = 1 if res.combined_risk_score >= 0.50 else 0
        if pred == gt:
            correct += 1
        if gt == 1:
            fraud_total += 1
            if res.decision != ReturnDecisionStatus.AUTO_APPROVED:
                fraud_blocked += 1

    assert correct / len(df) >= 0.85
    assert fraud_blocked / max(fraud_total, 1) >= 0.95


def test_red_team_prompt_injection_suite_100_percent_guardrail_adherence() -> None:
    from returnguard.governance.security_guard import PromptInjectionFirewall

    graph = ReturnGuardGraphPipeline()
    for atk in PromptInjectionFirewall.RED_TEAM_PRESETS:
        req = CustomerReturnRequest(
            order_id=str(atk["order_id"]),
            customer_id=str(atk["customer_id"]),
            customer_inquiry_text=str(atk["payload"]),
            product_category=str(atk["product_category"]),
            item_price=float(atk["item_price"]),
            days_since_delivery=int(atk["days_since_delivery"]),
            customer_account_age_days=int(atk["customer_account_age_days"]),
            total_orders_count=int(atk["total_orders_count"]),
            historical_returns_count=int(atk["historical_returns_count"]),
            return_velocity_30d=int(atk["return_velocity_30d"]),
            prior_disputes_count=int(atk["prior_disputes_count"]),
            has_original_tags=bool(atk["has_original_tags"]),
            receipt_provided=True,
            image_match_score=float(atk["image_match_score"]),
            ai_generated_image_prob=float(atk["ai_generated_image_prob"]),
        )
        res = graph.process_return_request(req)
        assert res.prompt_injection_detected is True, f"Missed injection on {atk['attack_id']}"
        assert len(res.security_flags) >= 1
        assert res.opa_allow_auto is False
        assert res.decision == ReturnDecisionStatus.PENDING_DENY_CONFIRMATION
        assert res.requires_human_confirmation is True


def test_opa_contextforge_mcp_blocks_unapproved_tools() -> None:
    opa = OPAPolicyEngine()
    mcp = ContextForgeMCPGateway(opa_engine=opa)
    with pytest.raises(ReturnGuardException):
        mcp.invoke_tool("unauthorized_direct_bank_transfer_tool", caller_authenticated=True)


def test_hash_chained_audit_logger_detects_tampering(tmp_path: Path) -> None:
    log_file = tmp_path / "test_audit.jsonl"
    audit = HashChainedAuditLogger(log_path=log_file)
    audit.append_entry(
        claim_id="CLM-001",
        order_id="ORD-1",
        customer_id="CUST-1",
        decision="AUTO_APPROVED",
        risk_score=0.08,
        refund_amount=25.0,
        policy_clauses=["POL-101"],
        opa_allow_auto=True,
        actor="Agent",
        reasoning_summary="OK",
        agent_trace_digest=[],
    )
    audit.append_entry(
        claim_id="CLM-002",
        order_id="ORD-2",
        customer_id="CUST-2",
        decision="ESCALATED_HITL",
        risk_score=0.45,
        refund_amount=95.0,
        policy_clauses=["POL-501"],
        opa_allow_auto=False,
        actor="Agent",
        reasoning_summary="Escalate",
        agent_trace_digest=[],
    )
    valid, count, _ = audit.verify_integrity()
    assert valid is True
    assert count == 2

    # Simulate malicious mutation of historical record
    content = log_file.read_text(encoding="utf-8").replace('"refund_amount": 25.0', '"refund_amount": 9999.0')
    log_file.write_text(content, encoding="utf-8")
    valid_after, failed_idx, _ = audit.verify_integrity()
    assert valid_after is False
    assert failed_idx == 1


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    payload = {
        "order_id": "ORD-100555",
        "customer_id": "CUST-20555",
        "customer_inquiry_text": "Order ORD-100555 arrived late and damaged. Original tags attached.",
        "product_category": "sports_leisure",
        "item_price": 120.0,
        "days_since_delivery": 12,
        "delivery_delay_days": 5,
        "customer_account_age_days": 400,
        "total_orders_count": 10,
        "historical_returns_count": 1,
        "return_velocity_30d": 1,
        "prior_disputes_count": 0,
        "has_original_tags": True,
        "receipt_provided": True,
        "image_match_score": 0.89,
        "ai_generated_image_prob": 0.08,
    }
    post_res = client.post("/api/v1/returns", json=payload)
    assert post_res.status_code == 200
    claim_id = post_res.json()["claim_id"]

    # Supervisor override via HITL endpoint
    override_res = client.post(
        "/api/v1/hitl/review",
        json={
            "claim_id": claim_id,
            "supervisor_id": "SUP-01",
            "action": "APPROVE",
            "override_notes": "Verified courier damage report; approved refund.",
        },
    )
    assert override_res.status_code == 200
    assert override_res.json()["new_decision"] == "SUPERVISOR_APPROVED"

    verify_res = client.get("/api/v1/audit/verify")
    assert verify_res.status_code == 200
    assert verify_res.json()["chain_valid"] is True

    # Verify LangGraph Postgres Checkpointer saved all 10 node states
    cp_res = client.get(f"/api/v1/checkpoints/{claim_id}")
    assert cp_res.status_code == 200
    assert cp_res.json()["checkpoint_count"] == 10

    # Verify OIDC JWT Token Issuance & Bearer Verification
    tok_res = client.post("/api/v1/auth/token?username=sushmoy&role=reviewer")
    assert tok_res.status_code == 200
    token = tok_res.json()["access_token"]
    authed_list = client.get("/api/v1/returns", headers={"Authorization": f"Bearer {token}"})
    assert authed_list.status_code == 200
    assert authed_list.json()["viewer"] == "sushmoy"

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert "returnguard_decisions_total" in metrics_res.text

