
from types import SimpleNamespace

from main import (
    build_pipeline_configuration,
    calculate_run_hashes,
    get_checkpoint_manager,
)
from audit.checkpoint_manager import CheckpointManager


def test_build_pipeline_configuration():
    args = SimpleNamespace(
        provider="mock",
        model=None,
        max_retries=3,
    )

    configuration = build_pipeline_configuration(args)

    assert configuration["provider"] == "mock"
    assert configuration["human_approval_required"] is True
    assert configuration["synthetic_data_only"] is True


def test_calculate_run_hashes(tmp_path):
    input_dir = tmp_path / "knowledge_base"
    input_dir.mkdir()

    (input_dir / "sample.txt").write_text(
        "Synthetic test evidence.",
        encoding="utf-8",
    )

    args = SimpleNamespace(
        input=input_dir,
        provider="mock",
        model=None,
        max_retries=3,
    )

    input_hash, configuration_hash = calculate_run_hashes(args)

    assert len(input_hash) == 64
    assert len(configuration_hash) == 64


def test_checkpoint_manager_uses_output_directory(tmp_path):
    args = SimpleNamespace(output=tmp_path)

    manager = get_checkpoint_manager(args)

    assert isinstance(manager, CheckpointManager)
    assert manager.checkpoint_path == (
        tmp_path / "pipeline_checkpoint.json"
    )


def test_input_hash_changes_when_document_changes(tmp_path):
    input_dir = tmp_path / "knowledge_base"
    input_dir.mkdir()

    document = input_dir / "sample.txt"
    document.write_text("Version one.", encoding="utf-8")

    args = SimpleNamespace(
        input=input_dir,
        provider="mock",
        model=None,
        max_retries=3,
    )

    first_hash, _ = calculate_run_hashes(args)

    document.write_text("Version two.", encoding="utf-8")

    second_hash, _ = calculate_run_hashes(args)

    assert first_hash != second_hash
