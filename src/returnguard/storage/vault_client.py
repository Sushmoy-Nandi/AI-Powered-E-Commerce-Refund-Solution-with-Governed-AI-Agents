import os
from typing import Dict, Optional

import httpx


class HashiCorpVaultClient:
    """HashiCorp Vault KV v2 Secrets Manager Client (with local environment fallback)."""

    def __init__(self) -> None:
        self.vault_addr = os.getenv("VAULT_ADDR", "http://localhost:8200")
        self.vault_token = os.getenv("VAULT_TOKEN", "returnguard-dev-token")
        self._local_secrets: Dict[str, str] = {
            "GROQ_API_KEY": os.getenv("GROQ_API_KEY", ""),
            "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
            "DEV_JWT_SECRET": os.getenv("DEV_JWT_SECRET", "returnguard-local-oidc-secret-key"),
        }

    def get_secret(self, key: str, mount_path: str = "secret/data/returnguard") -> Optional[str]:
        """Fetch secret from HashiCorp Vault HTTP API or fallback to local secrets store."""
        try:
            url = f"{self.vault_addr}/v1/{mount_path}"
            headers = {"X-Vault-Token": self.vault_token}
            resp = httpx.get(url, headers=headers, timeout=0.3)
            if resp.status_code == 200:
                data = resp.json().get("data", {}).get("data", {})
                if key in data:
                    return str(data[key])
        except Exception:
            pass
        return self._local_secrets.get(key)
