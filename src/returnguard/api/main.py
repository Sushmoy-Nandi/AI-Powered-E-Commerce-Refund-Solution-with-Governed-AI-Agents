from pathlib import Path
from typing import Any, Dict, List

from fastapi import Depends, FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from returnguard.agents.graph import ReturnGuardGraphPipeline
from returnguard.api.auth import get_current_principal, oidc_verifier
from returnguard.api.db import DatabaseManager
from returnguard.entity.return_schema import (
    CustomerReturnRequest,
    GovernedReturnResponse,
    SupervisorReviewAction,
)
from returnguard.observability.prometheus_metrics import export_prometheus_metrics
from returnguard.storage.mailhog_client import MailHogEmailService
from returnguard.storage.minio_client import MinIOEvidenceStorage
from returnguard.storage.vault_client import HashiCorpVaultClient
from returnguard.utils.common import load_json
from returnguard.worker.arq_worker import PostgresLangGraphCheckpointer, RedisArqWorkerQueue

app = FastAPI(
    title="ReturnGuard Governed AI Refund API",
    description="10-Stage Governed Multi-Agent LangGraph Pipeline + OPA + ML/DL Risk Scoring + Hash-Chained Audit Log",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db_manager = DatabaseManager()
pipeline = ReturnGuardGraphPipeline()
arq_queue = RedisArqWorkerQueue()
checkpointer = PostgresLangGraphCheckpointer()
minio_storage = MinIOEvidenceStorage()
mailhog_service = MailHogEmailService()
vault_client = HashiCorpVaultClient()
ws_connections: List[WebSocket] = []


@app.get("/health")
def health_check() -> Dict[str, Any]:
    is_valid, count, msg = pipeline.audit_logger.verify_integrity()
    return {
        "status": "healthy",
        "service": "ReturnGuard-FastAPI",
        "audit_chain_valid": is_valid,
        "audit_records_count": count,
        "audit_message": msg,
        "vault_connected": vault_client.get_secret("DEV_JWT_SECRET") is not None,
    }


@app.post("/api/v1/auth/token")
def issue_dev_oidc_token(username: str = "sushmoy", role: str = "reviewer") -> Dict[str, str]:
    token = oidc_verifier.create_local_oidc_token(sub=username, role=role)
    return {"access_token": token, "token_type": "Bearer"}


@app.post("/api/v1/returns", response_model=GovernedReturnResponse)
async def submit_return_claim(
    request: CustomerReturnRequest,
    principal: Dict[str, Any] = Depends(get_current_principal),
) -> GovernedReturnResponse:
    # 1. Enqueue return onto Redis arq Worker queue
    arq_queue.enqueue_return_job(request)

    # 2. Process via 10-Stage LangGraph Pipeline & save node checkpoints
    response = pipeline.process_return_request(request)
    for trace in response.agent_traces:
        checkpointer.save_checkpoint(
            thread_id=response.claim_id,
            node_name=trace.node_name,
            state_payload=trace.model_dump(),
        )
    db_manager.save_claim_result(response.model_dump(), request.model_dump())

    # 3. Store evidence metadata in MinIO & dispatch customer email via MailHog
    minio_storage.store_evidence_file(
        claim_id=response.claim_id,
        filename=f"{request.order_id}_evidence.json",
        content_bytes=response.model_dump_json().encode("utf-8"),
    )
    mailhog_service.send_resolution_email(
        recipient_email=f"{request.customer_id.lower()}@customer.local",
        claim_id=response.claim_id,
        order_id=response.order_id,
        decision=response.decision.value,
        body_text=response.customer_message,
    )

    # 4. Broadcast realtime update to WebSocket /ws/returns clients
    payload = {
        "event": "RETURN_PROCESSED",
        "claim_id": response.claim_id,
        "order_id": response.order_id,
        "decision": response.decision.value,
        "combined_risk_score": response.combined_risk_score,
        "actor": principal.get("sub", "customer"),
    }
    for ws in list(ws_connections):
        try:
            await ws.send_json(payload)
        except Exception:
            ws_connections.remove(ws)

    return response


@app.get("/api/v1/returns")
def list_return_claims(
    limit: int = 50,
    principal: Dict[str, Any] = Depends(get_current_principal),
) -> Dict[str, Any]:
    claims = db_manager.list_claims(limit=limit)
    return {"count": len(claims), "claims": claims, "viewer": principal.get("sub")}


@app.get("/api/v1/checkpoints/{claim_id}")
def get_langgraph_checkpoints(
    claim_id: str,
    principal: Dict[str, Any] = Depends(get_current_principal),
) -> Dict[str, Any]:
    cps = checkpointer.get_checkpoints(thread_id=claim_id)
    return {"claim_id": claim_id, "checkpoint_count": len(cps), "checkpoints": cps}


@app.post("/api/v1/hitl/review")
def review_escalated_claim(
    action_req: SupervisorReviewAction,
    principal: Dict[str, Any] = Depends(get_current_principal),
) -> Dict[str, Any]:
    claims = db_manager.list_claims(limit=500)
    matching = next((c for c in claims if c["claim_id"] == action_req.claim_id), None)
    if not matching:
        raise HTTPException(status_code=404, detail=f"Claim {action_req.claim_id} not found.")

    audit_entry = pipeline.submit_supervisor_override(
        action_req=action_req,
        order_id=matching["order_id"],
        customer_id=matching["customer_id"],
        risk_score=matching["combined_risk_score"],
        refund_amount=matching["item_price"],
    )
    db_manager.update_supervisor_decision(
        claim_id=action_req.claim_id,
        new_decision=audit_entry["decision"],
        new_hash=audit_entry["entry_hash"],
        notes=action_req.override_notes,
    )
    mailhog_service.send_resolution_email(
        recipient_email=f"{matching['customer_id'].lower()}@customer.local",
        claim_id=action_req.claim_id,
        order_id=matching["order_id"],
        decision=audit_entry["decision"],
        body_text=f"Supervisor {action_req.supervisor_id} finalized your claim: {action_req.override_notes}",
    )
    return {
        "status": "updated",
        "claim_id": action_req.claim_id,
        "new_decision": audit_entry["decision"],
        "audit_hash": audit_entry["entry_hash"],
    }


@app.get("/api/v1/audit/verify")
def verify_audit_chain() -> Dict[str, Any]:
    valid, count, message = pipeline.audit_logger.verify_integrity()
    entries = pipeline.audit_logger.get_entries()[-25:]
    return {
        "chain_valid": valid,
        "total_records": count,
        "message": message,
        "recent_entries": entries,
    }


@app.get("/api/v1/evaluation/metrics")
def get_evaluation_metrics() -> Dict[str, Any]:
    eval_path = Path("artifacts/evaluation/evaluation_report.json")
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation report not generated yet.")
    return load_json(eval_path)


@app.get("/api/v1/monitoring/drift")
def get_drift_report() -> Dict[str, Any]:
    drift_path = Path("artifacts/monitoring/drift_report.json")
    if not drift_path.exists():
        raise HTTPException(status_code=404, detail="Drift monitoring report not generated yet.")
    return load_json(drift_path)


@app.websocket("/ws/returns")
async def websocket_returns_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    ws_connections.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        if websocket in ws_connections:
            ws_connections.remove(websocket)


@app.get("/metrics")
def prometheus_metrics() -> Response:
    return Response(content=export_prometheus_metrics(), media_type="text/plain; version=0.0.4")
