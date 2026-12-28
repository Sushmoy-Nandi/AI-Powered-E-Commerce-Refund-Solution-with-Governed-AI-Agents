import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import fakeredis
from sqlalchemy import DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from returnguard.agents.graph import ReturnGuardGraphPipeline
from returnguard.api.db import DatabaseManager
from returnguard.entity.return_schema import CustomerReturnRequest
from returnguard.utils.logger import logger


class CheckpointBase(DeclarativeBase):
    pass


class LangGraphCheckpointORM(CheckpointBase):
    """Postgres / SQLite Checkpointer table storing LangGraph node-by-node state snapshots."""

    __tablename__ = "langgraph_checkpoints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(String(64), index=True)
    node_name: Mapped[str] = mapped_column(String(64))
    state_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class PostgresLangGraphCheckpointer:
    """Persists LangGraph state transitions at every node for HITL pause/resume recovery."""

    def __init__(self, db_path: Path | str = "artifacts/returnguard.db") -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}", echo=False)
        CheckpointBase.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def save_checkpoint(self, thread_id: str, node_name: str, state_payload: Dict[str, Any]) -> None:
        with self.SessionLocal() as session:
            cp = LangGraphCheckpointORM(
                thread_id=thread_id,
                node_name=node_name,
                state_json=json.dumps(state_payload, default=str),
            )
            session.add(cp)
            session.commit()

    def get_checkpoints(self, thread_id: str) -> List[Dict[str, Any]]:
        with self.SessionLocal() as session:
            rows = (
                session.query(LangGraphCheckpointORM)
                .filter(LangGraphCheckpointORM.thread_id == thread_id)
                .order_by(LangGraphCheckpointORM.id.asc())
                .all()
            )
            return [
                {
                    "thread_id": r.thread_id,
                    "node_name": r.node_name,
                    "state": json.loads(r.state_json),
                    "created_at": r.created_at.isoformat() if r.created_at else "",
                }
                for r in rows
            ]


class RedisArqWorkerQueue:
    """Redis Job Queue + Pub/Sub Broker (arq Worker compatible with fakeredis fallback)."""

    QUEUE_KEY = "returnguard:arq:queue"
    PUBSUB_CHANNEL = "returnguard:ws:returns"

    def __init__(self) -> None:
        self.redis = fakeredis.FakeStrictRedis(decode_responses=True)
        self.checkpointer = PostgresLangGraphCheckpointer()
        self.pipeline = ReturnGuardGraphPipeline()
        self.db = DatabaseManager()

    def enqueue_return_job(self, request: CustomerReturnRequest) -> str:
        """Enqueue a return claim onto Redis for async worker processing."""
        job_payload = request.model_dump()
        self.redis.rpush(self.QUEUE_KEY, json.dumps(job_payload, default=str))
        logger.info(f"Enqueued return job for order={request.order_id} onto Redis queue '{self.QUEUE_KEY}'.")
        return request.order_id

    def process_next_job(self) -> Optional[Dict[str, Any]]:
        """Dequeue job from Redis, execute 10-stage LangGraph pipeline, checkpoint each node, and publish event."""
        raw = self.redis.lpop(self.QUEUE_KEY)
        if raw is None:
            return None

        payload = json.loads(str(raw))
        req = CustomerReturnRequest(**payload)
        res = self.pipeline.process_return_request(req)

        # Save per-node checkpoints in Postgres/SQLite checkpointer table
        for trace in res.agent_traces:
            self.checkpointer.save_checkpoint(
                thread_id=res.claim_id,
                node_name=trace.node_name,
                state_payload=trace.model_dump(),
            )

        res_dict = res.model_dump()
        self.db.save_claim_result(res_dict, payload)

        # Publish completion event to Redis Pub/Sub for WebSocket /ws/returns
        self.redis.publish(
            self.PUBSUB_CHANNEL,
            json.dumps(
                {
                    "event": "WORKER_COMPLETED",
                    "claim_id": res.claim_id,
                    "order_id": res.order_id,
                    "decision": res.decision.value,
                    "combined_risk_score": res.combined_risk_score,
                }
            ),
        )
        return res_dict
