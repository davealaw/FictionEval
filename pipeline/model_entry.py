"""Parser for extended models.txt format with backend support."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelEntry:
    """Represents a model entry from models.txt with backend information."""

    model_key: str
    backend: str  # "lmstudio" or "cloud"

    @classmethod
    def parse(cls, line: str, default_backend: str = "lmstudio") -> "ModelEntry":
        line = line.strip()
        if line.startswith("cloud:"):
            return cls(model_key=line[6:].strip(), backend="cloud")
        if line.startswith("lmstudio:"):
            return cls(model_key=line[9:].strip(), backend="lmstudio")
        return cls(model_key=line, backend=default_backend or "lmstudio")

    def __str__(self) -> str:
        return f"{self.backend}:{self.model_key}"


def load_model_entries(file_path: Path, default_backend: str = "lmstudio") -> List[ModelEntry]:
    entries: List[ModelEntry] = []
    try:
        for line_num, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                entry = ModelEntry.parse(line, default_backend=default_backend)
                entries.append(entry)
                logger.debug("Line %s: parsed %s", line_num, entry)
            except Exception as exc:
                logger.warning("Line %s: failed to parse '%s': %s", line_num, line, exc)

        if not entries:
            raise ValueError(f"No models found in {file_path}")

        lmstudio_count = len([e for e in entries if e.backend == "lmstudio"])
        cloud_count = len([e for e in entries if e.backend == "cloud"])
        logger.info(
            "📁 Loaded %s models: %s LM Studio, %s cloud",
            len(entries),
            lmstudio_count,
            cloud_count,
        )
        return entries

    except FileNotFoundError as exc:
        raise ValueError(f"Models file not found: {file_path}") from exc


def validate_cloud_credentials(
    entries: List[ModelEntry],
    cloud_api_url: str,
    cloud_api_key: str,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    cloud_entries = [e for e in entries if e.backend == "cloud"]
    if cloud_entries:
        if not cloud_api_url:
            errors.append(
                "Cloud models specified ({}) but --generator-api-url not provided. "
                "Models: {}".format(
                    len(cloud_entries),
                    ", ".join(e.model_key for e in cloud_entries[:3]),
                )
            )
        if not cloud_api_key:
            errors.append(
                "Cloud models specified ({}) but --generator-api-key not provided. "
                "Use --generator-api-key or set via environment variable.".format(len(cloud_entries))
            )
    return len(errors) == 0, errors
