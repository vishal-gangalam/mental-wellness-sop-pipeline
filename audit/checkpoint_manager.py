
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from models.enums import PipelineStatus, ProviderName
from models.schemas import PipelineCheckpoint


class CheckpointManager:
    """Creates, saves, and loads validated pipeline checkpoints."""

    def __init__(self, checkpoint_path: str | Path):
        self.checkpoint_path = Path(checkpoint_path)

    @staticmethod
    def compute_path_hash(path: str | Path) -> str:
        """Calculate a stable SHA-256 hash for a file or directory."""

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Input path does not exist: {path}")

        hasher = hashlib.sha256()

        if path.is_file():
            with path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    hasher.update(block)

            return hasher.hexdigest()

        if not path.is_dir():
            raise ValueError("Input path must be a file or directory.")

        files = sorted(item for item in path.rglob("*") if item.is_file())

        for file_path in files:
            relative_path = file_path.relative_to(path).as_posix()

            hasher.update(relative_path.encode("utf-8"))
            hasher.update(b"\0")

            with file_path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    hasher.update(block)

            hasher.update(b"\0")

        return hasher.hexdigest()

    @staticmethod
    def compute_configuration_hash(configuration: dict[str, Any]) -> str:
        """Calculate a stable hash from a configuration dictionary."""

        if not isinstance(configuration, dict):
            raise TypeError("Configuration must be a dictionary.")

        serialized = json.dumps(
            configuration,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def create_checkpoint(
        self,
        input_hash: str,
        configuration_hash: str,
        provider: ProviderName,
        current_chapter: str | None = None,
        completed_stage: str | None = None,
        status: PipelineStatus = PipelineStatus.PARTIAL,
        output_path: str | None = None,
    ) -> PipelineCheckpoint:
        """Build a validated checkpoint using the project schema."""

        return PipelineCheckpoint(
            current_chapter=current_chapter,
            completed_stage=completed_stage,
            status=status,
            output_path=output_path,
            input_hash=input_hash,
            configuration_hash=configuration_hash,
            provider=provider,
        )

    def save(self, checkpoint: PipelineCheckpoint) -> Path:
        """Atomically save a checkpoint as JSON."""

        if not isinstance(checkpoint, PipelineCheckpoint):
            raise TypeError("checkpoint must be a PipelineCheckpoint.")

        self.checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = self.checkpoint_path.with_suffix(
            self.checkpoint_path.suffix + ".tmp"
        )

        try:
            temporary_path.write_text(
                checkpoint.model_dump_json(indent=2),
                encoding="utf-8",
            )

            os.replace(temporary_path, self.checkpoint_path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return self.checkpoint_path

    def load(self) -> PipelineCheckpoint | None:
        """Load and validate a checkpoint, or return None if absent."""

        if not self.checkpoint_path.exists():
            return None

        try:
            content = self.checkpoint_path.read_text(encoding="utf-8")

            return PipelineCheckpoint.model_validate_json(content)

        except (ValueError, OSError) as exc:
            raise ValueError(
                f"Checkpoint is invalid or unreadable: {exc}"
            ) from exc
