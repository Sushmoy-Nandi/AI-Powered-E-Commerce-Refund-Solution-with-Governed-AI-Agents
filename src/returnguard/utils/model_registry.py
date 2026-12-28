"""Secure HTTPS model artifact resolver for local checkpoints and GitHub Releases."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from returnguard.utils.logger import logger

PROJECT_ROOT = Path(__file__).resolve().parents[3]

GITHUB_REPO = "Sushmoy-Nandi/AI-Powered-E-Commerce-Refund-Solution-with-Governed-AI-Agents"
DEFAULT_RELEASE_TAG = "v1.0"
DEFAULT_RELEASE_BASE_URL = (
    f"https://github.com/{GITHUB_REPO}/releases/download/{DEFAULT_RELEASE_TAG}"
)

_MAX_ARTIFACT_DOWNLOAD_BYTES: int = 256 * 1024 * 1024  # 256 MiB safety cap
_DOWNLOAD_CHUNK_BYTES: int = 64 * 1024

MODEL_ARTIFACT_SPECS: Dict[str, Dict[str, str]] = {
    "preprocessor": {
        "filename": "preprocessor.pkl",
        "local_relpath": "artifacts/transformation/preprocessor.pkl",
        "env_var": "RETURNGUARD_PREPROCESSOR_URL",
    },
    "best_model": {
        "filename": "best_model.pkl",
        "local_relpath": "artifacts/models/best_model.pkl",
        "env_var": "RETURNGUARD_BEST_MODEL_URL",
    },
    "xgboost": {
        "filename": "xgboost.pkl",
        "local_relpath": "artifacts/models/xgboost.pkl",
        "env_var": "RETURNGUARD_XGBOOST_URL",
    },
    "dl_return_risk_net": {
        "filename": "dl_return_risk_net.pt",
        "local_relpath": "artifacts/models/dl_return_risk_net.pt",
        "env_var": "RETURNGUARD_DL_MODEL_URL",
    },
    "multiclass_behavior": {
        "filename": "multiclass_behavior_model.pkl",
        "local_relpath": "artifacts/models/multiclass_behavior_model.pkl",
        "env_var": "RETURNGUARD_MULTICLASS_URL",
    },
    "random_forest": {
        "filename": "random_forest.pkl",
        "local_relpath": "artifacts/models/random_forest.pkl",
        "env_var": "RETURNGUARD_RANDOM_FOREST_URL",
    },
    "logistic_regression": {
        "filename": "logistic_regression.pkl",
        "local_relpath": "artifacts/models/logistic_regression.pkl",
        "env_var": "RETURNGUARD_LOGREG_URL",
    },
}

INFERENCE_ARTIFACT_KEYS: Tuple[str, ...] = (
    "preprocessor",
    "best_model",
    "xgboost",
    "dl_return_risk_net",
    "multiclass_behavior",
)


def validate_artifact_url(url: str) -> str:
    """Validate that a remote model artifact URL strictly uses ``https://``."""
    if not isinstance(url, str):
        raise ValueError(f"Artifact URL must be a string, got {type(url).__name__}.")
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Artifact URL must not be empty.")
    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("Artifact URL contains illegal whitespace or control chars.")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError(
            f"Only 'https://' artifact URLs are permitted, got scheme {parsed.scheme!r}."
        )
    if not parsed.netloc:
        raise ValueError(f"Artifact URL is missing a valid host: {cleaned!r}.")
    return cleaned


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce ``https://`` on every HTTP redirect hop during model download."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_artifact_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _select_writable_cache_dir(cache_dir: Optional[Path] = None) -> Path:
    """Choose a writable cache directory for downloaded release artifacts."""
    candidates = (
        [Path(cache_dir)]
        if cache_dir is not None
        else [
            PROJECT_ROOT / ".cache" / "models",
            Path(tempfile.gettempdir()) / "returnguard_models",
        ]
    )
    last_exc: Optional[Exception] = None
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / f".write_probe_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return candidate
        except OSError as exc:
            last_exc = exc
            continue
    raise PermissionError(f"Unable to create writable model cache directory: {last_exc}")


def _read_config_value(key: str, env: Optional[Mapping[str, str]] = None) -> str:
    """Read a URL override from environment variables or Streamlit secrets if available."""
    env_map = os.environ if env is None else env
    val = env_map.get(key, "")
    if isinstance(val, str) and val.strip():
        return val.strip()

    if env is None:
        try:
            import streamlit as st  # type: ignore

            if key in st.secrets:
                secret_val = str(st.secrets[key]).strip()
                if secret_val:
                    return secret_val
        except Exception:
            pass
    return ""


def resolve_model_artifact(
    artifact_key: str,
    *,
    local_path: Optional[Path | str] = None,
    cache_dir: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    allow_default_release: bool = True,
    download_timeout_s: float = 45.0,
) -> Tuple[Path, str]:
    """Resolve a model artifact locally, or download it safely from GitHub Releases over HTTPS.

    Resolution order:
    1. Explicit ``local_path`` (or ``PROJECT_ROOT / spec['local_relpath']``) if present and non-empty.
    2. Explicit per-artifact URL override (``RETURNGUARD_*_URL`` via env or ``st.secrets``).
    3. Release base URL override (``RETURNGUARD_RELEASE_BASE_URL``) + ``/<filename>``.
    4. Default GitHub Release ``v1.0`` asset URL on ``Sushmoy-Nandi/AI-Powered-E-Commerce-Refund-Solution-with-Governed-AI-Agents``.

    Returns:
        ``(resolved_path, source_label)`` where ``source_label`` is ``"local"``,
        ``"github_release_cached"``, or ``"github_release"``.
    """
    if artifact_key not in MODEL_ARTIFACT_SPECS:
        raise ValueError(
            f"Unknown artifact_key {artifact_key!r}; expected one of {sorted(MODEL_ARTIFACT_SPECS)}."
        )

    spec = MODEL_ARTIFACT_SPECS[artifact_key]

    # 1. Local checkpoint lookup (check explicit path, CWD relative, and PROJECT_ROOT relative)
    local_candidates = []
    if local_path is not None:
        p = Path(local_path)
        local_candidates.append(p)
        if not p.is_absolute():
            local_candidates.append(PROJECT_ROOT / p)
    local_candidates.append(PROJECT_ROOT / spec["local_relpath"])

    for candidate in local_candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate, "local"

    # 2. Resolve HTTPS remote URL
    raw_url = _read_config_value(spec["env_var"], env=env)
    if not raw_url:
        base_url = _read_config_value("RETURNGUARD_RELEASE_BASE_URL", env=env)
        if base_url:
            raw_url = f"{base_url.rstrip('/')}/{spec['filename']}"
        elif allow_default_release:
            raw_url = f"{DEFAULT_RELEASE_BASE_URL}/{spec['filename']}"
        else:
            raise FileNotFoundError(
                f"Model artifact '{artifact_key}' not found locally and remote release download disabled."
            )

    safe_url = validate_artifact_url(raw_url)
    url_hash = hashlib.sha256(safe_url.encode("utf-8")).hexdigest()[:12]
    stem = Path(spec["filename"]).stem
    suffix = Path(spec["filename"]).suffix

    target_dir = _select_writable_cache_dir(cache_dir)
    dest_path = target_dir / f"{stem}_{url_hash}{suffix}"
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path, "github_release_cached"

    logger.info(f"Downloading model artifact '{artifact_key}' from {safe_url} -> {dest_path}")
    part_path = target_dir / f"{dest_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    request = urllib.request.Request(
        safe_url,
        headers={"User-Agent": "returnguard-model-registry/1.0"},
    )
    total_bytes = 0
    try:
        with opener.open(request, timeout=float(download_timeout_s)) as response:
            with part_path.open("wb") as out_fh:
                while True:
                    chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > _MAX_ARTIFACT_DOWNLOAD_BYTES:
                        raise ValueError(
                            f"Artifact download exceeded safety cap ({_MAX_ARTIFACT_DOWNLOAD_BYTES} bytes)."
                        )
                    out_fh.write(chunk)
        if total_bytes == 0:
            raise ValueError(f"Downloaded artifact from {safe_url} is empty.")
        os.replace(part_path, dest_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    logger.info(f"Downloaded '{artifact_key}' ({total_bytes / 1024:.1f} KiB) successfully.")
    return dest_path, "github_release"


def ensure_inference_artifacts(
    *,
    cache_dir: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Tuple[Path, str]]:
    """Resolve all inference-critical artifacts (local or GitHub Release)."""
    resolved: Dict[str, Tuple[Path, str]] = {}
    for key in INFERENCE_ARTIFACT_KEYS:
        resolved[key] = resolve_model_artifact(key, cache_dir=cache_dir, env=env)
    return resolved
