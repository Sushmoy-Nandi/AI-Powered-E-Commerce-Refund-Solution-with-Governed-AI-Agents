import json
import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict


class MailHogEmailService:
    """MailHog Local SMTP Client (Port 1025) for outgoing customer & reviewer emails."""

    def __init__(self, spool_path: Path | str = "artifacts/mailhog/outgoing_emails.jsonl") -> None:
        self.smtp_host = os.getenv("MAILHOG_HOST", "localhost")
        self.smtp_port = int(os.getenv("MAILHOG_PORT", "1025"))
        self.spool_path = Path(spool_path)
        self.spool_path.parent.mkdir(parents=True, exist_ok=True)

    def send_resolution_email(
        self,
        recipient_email: str,
        claim_id: str,
        order_id: str,
        decision: str,
        body_text: str,
    ) -> Dict[str, Any]:
        """Attempt live MailHog SMTP delivery on port 1025 and persist to local spool."""
        subject = f"[ReturnGuard] Claim {claim_id} ({order_id}) — Status: {decision}"
        delivered_via_smtp = False
        try:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = "no-reply@returnguard.local"
            msg["To"] = recipient_email
            msg.set_content(body_text)
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=0.3) as server:
                server.send_message(msg)
            delivered_via_smtp = True
        except Exception:
            delivered_via_smtp = False

        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "to": recipient_email,
            "subject": subject,
            "claim_id": claim_id,
            "order_id": order_id,
            "decision": decision,
            "body": body_text,
            "delivered_via_mailhog_smtp": delivered_via_smtp,
        }
        with self.spool_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record
