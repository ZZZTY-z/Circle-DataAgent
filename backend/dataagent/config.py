from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from pydantic import Field, PrivateAttr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .levels import normalize_base_level

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _dpapi(data: bytes, *, protect: bool) -> bytes:
    """Protect/unprotect bytes with the current Windows user's DPAPI key.

    No plaintext is ever written by this helper.  On non-Windows systems it
    raises, and callers keep credentials in memory only.
    """
    if sys.platform != "win32":
        raise OSError("DPAPI credential store is unavailable on this platform")
    import ctypes
    from ctypes import wintypes

    class DataBlob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.c_void_p)]

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    source = ctypes.create_string_buffer(data, len(data))
    blob_in = DataBlob(len(data), ctypes.cast(source, ctypes.c_void_p))
    blob_out = DataBlob()
    if protect:
        crypt32.CryptProtectData.argtypes = [
            ctypes.POINTER(DataBlob), wintypes.LPCWSTR, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob),
        ]
        crypt32.CryptProtectData.restype = wintypes.BOOL
        ok = crypt32.CryptProtectData(
            ctypes.byref(blob_in), "DataAgent model credential", None, None, None,
            0x01, ctypes.byref(blob_out),  # CRYPTPROTECT_UI_FORBIDDEN
        )
    else:
        crypt32.CryptUnprotectData.argtypes = [
            ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob),
        ]
        crypt32.CryptUnprotectData.restype = wintypes.BOOL
        ok = crypt32.CryptUnprotectData(
            ctypes.byref(blob_in), None, None, None, None,
            0x01, ctypes.byref(blob_out),
        )
    if not ok:
        raise OSError(f"DPAPI operation failed ({ctypes.get_last_error()})")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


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
    # An existing legacy plaintext credential is only deleted after the
    # encrypted migration has been written and verified.  If DPAPI is
    # unavailable this field preserves that pre-existing file on persist.
    _legacy_pending_plain: str = PrivateAttr(default="")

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
    # L0 structure, L1 controlled profile, L2 precise statistical summary.
    # L3/L4 are NEVER accepted here: they require a per-request user grant.
    privacy_level: str = "L0"
    min_cell: int = 5

    @field_validator("privacy_level", mode="after")
    @classmethod
    def _normalize_privacy_level(cls, value: str) -> str:
        # Legacy schema/strict/aggregate settings migrate to L0/L1/L2 at the
        # same or lower disclosure; an env/settings value of L3/L4 degrades to
        # L1 instead of silently becoming a standing high-disclosure grant.
        return normalize_base_level(value)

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

    def _credential_path(self) -> Path:
        return self.storage_dir / "credentials.dpapi"

    def _write_preferences(self, *, preserve_legacy: str | None = None) -> None:
        """Atomically write non-secret preferences (never ``llm_api_key``)."""
        payload = {
            "llm_base_url": self.llm_base_url,
            "llm_model": self.llm_model,
            "llm_temperature": self.llm_temperature,
            "privacy_level": self.privacy_level,
            "locale": self.locale,
        }
        if preserve_legacy:
            # Only a credential that already existed on disk before migration
            # may remain here, and only while encrypted storage failed.  A new
            # key is never downgraded to this path.
            payload["llm_api_key"] = preserve_legacy
        path = self.storage_dir / "settings.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def _store_credential(self) -> bool:
        """Write and read-back-verify a DPAPI credential; memory-only on failure."""
        if not self.llm_api_key:
            try:
                self._credential_path().unlink()
            except OSError:
                pass
            return True
        path = self._credential_path()
        tmp = path.with_name(path.name + ".tmp")
        try:
            raw = self.llm_api_key.encode("utf-8")
            protected = _dpapi(raw, protect=True)
            tmp.write_bytes(protected)
            # Confirm the encrypted file decrypts to exactly the key before
            # replacing the previous credential or removing legacy plaintext.
            if _dpapi(tmp.read_bytes(), protect=False) != raw:
                raise OSError("credential verification failed")
            os.replace(tmp, path)
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            return True
        except Exception:  # noqa: BLE001 - never fall back to plaintext
            try:
                tmp.unlink()
            except OSError:
                pass
            return False

    def persist(self) -> None:
        """Persist non-secret preferences and a DPAPI-protected credential."""
        self.ensure_dirs()
        stored = self._store_credential()
        if stored:
            self._legacy_pending_plain = ""
            self._write_preferences()
        else:
            # Memory-only: keep already-present legacy plaintext (if any)
            # untouched so a failed DPAPI write cannot destroy the old key.
            self._write_preferences(
                preserve_legacy=self._legacy_pending_plain or None
            )

    def load_persisted(self) -> None:
        path = self.storage_dir / "settings.json"
        payload: dict = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            except (OSError, json.JSONDecodeError):
                payload = {}
        for key, value in payload.items():
            if key == "llm_api_key":
                continue
            if hasattr(self, key) and value not in (None, ""):
                setattr(self, key, value)
        self.privacy_level = normalize_base_level(self.privacy_level)
        legacy = payload.get("llm_api_key")
        if isinstance(legacy, str) and legacy:
            if not self.llm_api_key:
                self.llm_api_key = legacy
            # Migrate only after encrypted write + read-back verification.
            # If DPAPI fails, keep the legacy file untouched (no destructive
            # downgrade); the key still works in memory for this session.
            if self._store_credential():
                self._legacy_pending_plain = ""
                self._write_preferences()
            else:
                self._legacy_pending_plain = legacy
        elif not self.llm_api_key:
            try:
                credential = self._credential_path()
                if credential.exists():
                    self.llm_api_key = _dpapi(
                        credential.read_bytes(), protect=False
                    ).decode("utf-8")
                self._legacy_pending_plain = ""
            except Exception:  # noqa: BLE001 - unavailable/corrupt vault -> memory only
                pass


settings = Settings()
