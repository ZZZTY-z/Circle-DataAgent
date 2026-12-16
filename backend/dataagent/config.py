from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_storage() -> Path:
    override = os.environ.get("DATAAGENT_HOME")
    if override:
        return Path(override).expanduser()
    local = os.environ.get("LOCALAPPDATA")
    if local and os.environ.get("DATAAGENT_PACKAGED") == "1":
        return Path(local) / "DataAgent"
    return PROJECT_ROOT / "storage"


class Settings(BaseSettings):
    """Runtime configuration. Everything except the LLM credentials stays local."""

    model_config = SettingsConfigDict(
        env_prefix="DATAAGENT_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    storage_dir: Path = Field(default_factory=_default_storage)

    # --- cloud model (OpenAI compatible) ---
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 2048

    # --- agent ---
    max_steps: int = 16
    max_tool_calls: int = 18
    locale: str = "zh"

    # --- privacy ---
    privacy_level: str = "aggregate"  # schema | aggregate | strict
    min_cell: int = 5

    @property
    def datasets_dir(self) -> Path:
        return self.storage_dir / "datasets"

    @property
    def artifacts_dir(self) -> Path:
        return self.storage_dir / "artifacts"

    @property
    def audit_dir(self) -> Path:
        return self.storage_dir / "audit"

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    def ensure_dirs(self) -> None:
        for p in (self.storage_dir, self.datasets_dir, self.artifacts_dir, self.audit_dir, self.uploads_dir):
            p.mkdir(parents=True, exist_ok=True)

    def public_dict(self) -> dict:
        return {
            "base_url": self.llm_base_url,
            "model": self.llm_model,
            "temperature": self.llm_temperature,
            "has_api_key": bool(self.llm_api_key),
            "privacy_level": self.privacy_level,
            "locale": self.locale,
            "storage_dir": str(self.storage_dir),
        }

    def persist(self) -> None:
        """Persist non-secret preferences, and the key to a local file readable only by this app."""
        self.ensure_dirs()
        payload = {
            "llm_base_url": self.llm_base_url,
            "llm_api_key": self.llm_api_key,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "privacy_level": self.privacy_level,
            "locale": self.locale,
        }
        path = self.storage_dir / "settings.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def load_persisted(self) -> None:
        path = self.storage_dir / "settings.json"
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for key, value in payload.items():
            if hasattr(self, key) and value not in (None, ""):
                setattr(self, key, value)


settings = Settings()
