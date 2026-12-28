import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

import joblib
import yaml

from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger


def read_yaml(path_to_yaml: Path | str) -> Dict[str, Any]:
    """Read a YAML configuration file and return a dictionary."""
    try:
        path = Path(path_to_yaml)
        with path.open("r", encoding="utf-8") as yaml_file:
            content = yaml.safe_load(yaml_file)
            return content or {}
    except Exception as e:
        raise ReturnGuardException(f"Failed to read YAML file at {path_to_yaml}: {e}", sys) from e


def create_directories(paths: Iterable[Path | str]) -> None:
    """Create a list of directories if they do not exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_json(path: Path | str, data: Dict[str, Any]) -> None:
    """Save a dictionary as a formatted JSON file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"Saved JSON artifact to: {file_path}")


def load_json(path: Path | str) -> Dict[str, Any]:
    """Load a JSON file into a dictionary."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_object(file_path: Path | str, obj: Any) -> None:
    """Serialize and save a Python object using joblib."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info(f"Saved serialized object to: {path}")


def load_object(file_path: Path | str) -> Any:
    """Load a serialized Python object using joblib with cross-version sklearn compatibility."""
    path = Path(file_path)
    if not path.exists():
        raise ReturnGuardException(f"Serialized object not found at {path}", sys)
    try:
        import sklearn.compose._column_transformer as _ct

        if not hasattr(_ct, "_RemainderColsList"):

            class _RemainderColsList(list):
                pass

            _ct._RemainderColsList = _RemainderColsList
    except Exception:
        pass
    return joblib.load(path)
