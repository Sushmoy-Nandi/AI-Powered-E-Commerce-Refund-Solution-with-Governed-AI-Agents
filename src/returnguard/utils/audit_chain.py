import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from returnguard.utils.logger import logger

GENESIS_HASH = "0" * 64


class HashChainedAuditLogger:
    """Append-only SHA-256 hash-chained immutable audit logger for ReturnGuard governance."""

    def __init__(self, log_path: Path | str = "artifacts/audit/immutable_audit_chain.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _compute_hash(prev_hash: str, payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        digest_input = f"{prev_hash}|{canonical}".encode("utf-8")
        return hashlib.sha256(digest_input).hexdigest()

    def get_entries(self) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        entries: List[Dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    entries.append(json.loads(stripped))
        return entries

    def append_entry(
        self,
        claim_id: str,
        order_id: str,
        customer_id: str,
        decision: str,
        risk_score: float,
        refund_amount: float,
        policy_clauses: List[str],
        opa_allow_auto: bool,
        actor: str,
        reasoning_summary: str,
        agent_trace_digest: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Append a cryptographically chained audit entry to the immutable log."""
        existing = self.get_entries()
        seq_id = len(existing) + 1
        prev_hash = existing[-1]["entry_hash"] if existing else GENESIS_HASH

        payload: Dict[str, Any] = {
            "sequence_id": seq_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "claim_id": claim_id,
            "order_id": order_id,
            "customer_id": customer_id,
            "decision": decision,
            "risk_score": round(float(risk_score), 4),
            "refund_amount": round(float(refund_amount), 2),
            "policy_clauses": policy_clauses,
            "opa_allow_auto": bool(opa_allow_auto),
            "actor": actor,
            "reasoning_summary": reasoning_summary,
            "agent_trace_digest": agent_trace_digest,
        }

        entry_hash = self._compute_hash(prev_hash, payload)
        full_record = {
            **payload,
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
        }

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(full_record, default=str) + "\n")

        logger.info(
            f"Appended audit chain entry #{seq_id} for claim={claim_id} "
            f"decision={decision} hash={entry_hash[:12]}..."
        )
        return full_record

    def verify_integrity(self) -> Tuple[bool, int, str]:
        """Verify cryptographic hash chain integrity across all historical records."""
        entries = self.get_entries()
        expected_prev = GENESIS_HASH

        for idx, entry in enumerate(entries, start=1):
            recorded_prev = entry.get("prev_hash")
            recorded_hash = entry.get("entry_hash")
            if recorded_prev != expected_prev:
                return (
                    False,
                    idx,
                    f"Broken chain link at sequence #{idx}: expected prev_hash={expected_prev[:12]}, got {str(recorded_prev)[:12]}",
                )

            payload = {k: v for k, v in entry.items() if k not in ("prev_hash", "entry_hash")}
            recomputed = self._compute_hash(expected_prev, payload)
            if recomputed != recorded_hash:
                return (
                    False,
                    idx,
                    f"Tampered payload detected at sequence #{idx}: hash mismatch!",
                )
            expected_prev = recorded_hash

        return True, len(entries), f"Verified {len(entries)} hash-chained records with 100% integrity."
