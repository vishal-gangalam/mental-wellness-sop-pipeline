
import json

import pytest

from audit.checkpoint_manager import CheckpointManager
from models.enums import PipelineStatus, ProviderName
from models.schemas import PipelineCheckpoint


def test_checkpoint_manager_initializes(tmp_path):
    path = tmp_path / "checkpoint.json"

    manager = CheckpointManager(path)

    assert manager.checkpoint_path == path


def test_missing_checkpoint_returns_none(tmp_path):
    manager = CheckpointManager(tmp_path / "missing.json")

    assert manager.load() is None


def test_compute_file_hash(tmp_path):
    file_path = tmp_path / "input.txt"
    file_path.write_text("synthetic input", encoding="utf-8")

    result = CheckpointManager.compute_path_hash(file_path)

    assert len(result) == 64
    assert result == CheckpointManager.compute_path_hash(file_path)


def test_file_hash_changes_when_content_changes(tmp_path):
    file_path = tmp_path / "input.txt"
    file_path.write_text("first version", encoding="utf-8")

    first_hash = CheckpointManager.compute_path_hash(file_path)

    file_path.write_text("second version", encoding="utf-8")

    second_hash = CheckpointManager.compute_path_hash(file_path)

    assert first_hash != second_hash


def test_compute_directory_hash(tmp_path):
    folder = tmp_path / "knowledge_base"
    folder.mkdir()

    (folder / "one.txt").write_text("first", encoding="utf-8")
    (folder / "two.txt").write_text("second", encoding="utf-8")

    result = CheckpointManager.compute_path_hash(folder)

    assert len(result) == 64
    assert result == CheckpointManager.compute_path_hash(folder)


def test_missing_hash_input_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        CheckpointManager.compute_path_hash(tmp_path / "missing.txt")


def test_configuration_hash_is_deterministic():
    first = CheckpointManager.compute_configuration_hash({
        "provider": "mock",
        "top_k": 5,
    })

    second = CheckpointManager.compute_configuration_hash({
        "top_k": 5,
        "provider": "mock",
    })

    assert first == second
    assert len(first) == 64


def test_configuration_hash_changes_when_settings_change():
    first = CheckpointManager.compute_configuration_hash({
        "provider": "mock",
        "top_k": 5,
    })

    second = CheckpointManager.compute_configuration_hash({
        "provider": "mock",
        "top_k": 10,
    })

    assert first != second


def test_create_and_save_checkpoint(tmp_path):
    manager = CheckpointManager(tmp_path / "state" / "checkpoint.json")

    checkpoint = manager.create_checkpoint(
        input_hash="a" * 64,
        configuration_hash="b" * 64,
        provider=ProviderName.MOCK,
        current_chapter="CH-04",
        completed_stage="REVIEW",
        status=PipelineStatus.PARTIAL,
    )

    saved_path = manager.save(checkpoint)

    assert saved_path.exists()
    assert saved_path.suffix == ".json"


def test_saved_checkpoint_can_be_loaded(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    original = manager.create_checkpoint(
        input_hash="a" * 64,
        configuration_hash="b" * 64,
        provider=ProviderName.MOCK,
        current_chapter="CH-04",
        completed_stage="REVIEW",
        status=PipelineStatus.PARTIAL,
    )

    manager.save(original)
    loaded = manager.load()

    assert isinstance(loaded, PipelineCheckpoint)
    assert loaded.current_chapter == "CH-04"
    assert loaded.completed_stage == "REVIEW"
    assert loaded.input_hash == "a" * 64
    assert loaded.configuration_hash == "b" * 64
    assert loaded.provider == ProviderName.MOCK


def test_save_rejects_invalid_checkpoint(tmp_path):
    manager = CheckpointManager(tmp_path / "checkpoint.json")

    with pytest.raises(TypeError, match="PipelineCheckpoint"):
        manager.save({"current_chapter": "CH-01"})


def test_corrupted_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "checkpoint.json"
    path.write_text("{ invalid json", encoding="utf-8")

    manager = CheckpointManager(path)

    with pytest.raises(ValueError, match="Checkpoint is invalid"):
        manager.load()
