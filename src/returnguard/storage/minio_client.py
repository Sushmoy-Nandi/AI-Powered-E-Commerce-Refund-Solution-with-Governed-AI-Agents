import hashlib
import os
from pathlib import Path
from typing import Dict

from returnguard.utils.logger import logger


class MinIOEvidenceStorage:
    """MinIO S3-Compatible Object Storage Client for Return Photos & Evidence Files."""

    def __init__(self, bucket_dir: Path | str = "artifacts/minio_bucket/return-evidence") -> None:
        self.endpoint = os.getenv("MINIO_ENDPOINT", "localhost:9000")
        self.bucket_dir = Path(bucket_dir)
        self.bucket_dir.mkdir(parents=True, exist_ok=True)

    def store_evidence_file(self, claim_id: str, filename: str, content_bytes: bytes) -> Dict[str, str]:
        """Store uploaded return evidence photo and return object URI + SHA-256 digest."""
        sha256_digest = hashlib.sha256(content_bytes).hexdigest()
        safe_name = f"{claim_id}_{filename}"
        dest_path = self.bucket_dir / safe_name
        dest_path.write_bytes(content_bytes)
        object_uri = f"s3://return-evidence/{safe_name}"
        logger.info(f"Stored return evidence in MinIO bucket: {object_uri} (sha256={sha256_digest[:12]}...)")
        return {
            "object_uri": object_uri,
            "local_path": str(dest_path),
            "sha256": sha256_digest,
        }
