from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class ReturnClaimORM(Base):
    """Core DB table storing return claims and governed decisions."""

    __tablename__ = "return_claims"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    claim_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    order_id: Mapped[str] = mapped_column(String(64), index=True)
    customer_id: Mapped[str] = mapped_column(String(64), index=True)
    product_category: Mapped[str] = mapped_column(String(64))
    item_price: Mapped[float] = mapped_column(Float)
    days_since_delivery: Mapped[int] = mapped_column(Integer)
    decision: Mapped[str] = mapped_column(String(64), index=True)
    behavior_prediction: Mapped[str] = mapped_column(String(64))
    combined_risk_score: Mapped[float] = mapped_column(Float)
    requires_human_confirmation: Mapped[bool] = mapped_column(Boolean, default=True)
    supervisor_summary: Mapped[str] = mapped_column(Text)
    audit_hash: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class DatabaseManager:
    """SQLAlchemy 2.0 Persistence Layer (Postgres / SQLite compatible)."""

    def __init__(self, db_path: Path | str = "artifacts/returnguard.db") -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}", echo=False)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def save_claim_result(self, response_dict: Dict[str, Any], req_dict: Dict[str, Any]) -> None:
        with self.SessionLocal() as session:
            existing = (
                session.query(ReturnClaimORM)
                .filter(ReturnClaimORM.claim_id == response_dict["claim_id"])
                .first()
            )
            if existing:
                existing.decision = str(response_dict["decision"])
                existing.audit_hash = str(response_dict["audit_hash"])
                existing.requires_human_confirmation = bool(
                    response_dict["requires_human_confirmation"]
                )
            else:
                record = ReturnClaimORM(
                    claim_id=str(response_dict["claim_id"]),
                    order_id=str(response_dict["order_id"]),
                    customer_id=str(response_dict["customer_id"]),
                    product_category=str(req_dict.get("product_category", "electronics")),
                    item_price=float(req_dict.get("item_price", 0.0)),
                    days_since_delivery=int(req_dict.get("days_since_delivery", 0)),
                    decision=str(response_dict["decision"]),
                    behavior_prediction=str(response_dict["behavior_prediction"]),
                    combined_risk_score=float(response_dict["combined_risk_score"]),
                    requires_human_confirmation=bool(response_dict["requires_human_confirmation"]),
                    supervisor_summary=str(response_dict["supervisor_summary"]),
                    audit_hash=str(response_dict["audit_hash"]),
                )
                session.add(record)
            session.commit()

    def update_supervisor_decision(
        self, claim_id: str, new_decision: str, new_hash: str, notes: str
    ) -> bool:
        with self.SessionLocal() as session:
            record = (
                session.query(ReturnClaimORM)
                .filter(ReturnClaimORM.claim_id == claim_id)
                .first()
            )
            if not record:
                return False
            record.decision = new_decision
            record.requires_human_confirmation = False
            record.audit_hash = new_hash
            record.supervisor_summary = f"{record.supervisor_summary} | [OVERRIDE]: {notes}"
            session.commit()
            return True

    def list_claims(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.SessionLocal() as session:
            rows = (
                session.query(ReturnClaimORM)
                .order_by(ReturnClaimORM.id.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "claim_id": r.claim_id,
                    "order_id": r.order_id,
                    "customer_id": r.customer_id,
                    "product_category": r.product_category,
                    "item_price": r.item_price,
                    "days_since_delivery": r.days_since_delivery,
                    "decision": r.decision,
                    "behavior_prediction": r.behavior_prediction,
                    "combined_risk_score": r.combined_risk_score,
                    "requires_human_confirmation": r.requires_human_confirmation,
                    "supervisor_summary": r.supervisor_summary,
                    "audit_hash": r.audit_hash,
                    "created_at": r.created_at.isoformat() if r.created_at else "",
                }
                for r in rows
            ]
