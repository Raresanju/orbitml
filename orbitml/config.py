"""Runtime configuration, read from environment variables with sane local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value).expanduser().resolve() if value else default


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: _env_path("ORBITML_DATA_DIR", PROJECT_ROOT / "data"))
    database_url: str = field(default_factory=lambda: os.getenv("ORBITML_DATABASE_URL", ""))

    # CelesTrak groups that make up the screened catalog. "active" covers operational
    # payloads; the debris groups add the large fragmentation clouds still in orbit.
    celestrak_groups: tuple[str, ...] = (
        "active",
        "cosmos-1408-debris",
        "fengyun-1c-debris",
        "iridium-33-debris",
        "cosmos-2251-debris",
    )
    # CelesTrak asks clients not to download the same data more than once per 2 hours.
    celestrak_min_refresh_s: int = 2 * 3600
    http_user_agent: str = "orbitml/0.2 (conjunction screening research)"

    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip()
            for o in os.getenv("ORBITML_CORS_ORIGINS", "http://localhost:5173").split(",")
            if o.strip()
        )
    )

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite:///{self.data_dir / 'orbitml.sqlite'}"


def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
