
import pytest

from types import SimpleNamespace

from main import execute_pipeline


def test_audit_mode_is_not_silently_executed():
    args = SimpleNamespace(
        mode="audit",
        chapter=None,
        resume=False,
    )

    with pytest.raises(
        NotImplementedError,
        match="Standalone audit mode",
    ):
        execute_pipeline(args, provider=None)


def test_single_chapter_resume_is_rejected():
    args = SimpleNamespace(
        mode="generate",
        chapter="CH-01",
        resume=True,
    )

    with pytest.raises(
        ValueError,
        match="Single-chapter execution",
    ):
        execute_pipeline(args, provider=None)
