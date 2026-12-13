
def test_cli_imports_pipeline_components():
    from main import main
    from providers.factory import create_provider
    from rag.setup import initialize_rag
    from pipeline.sop_pipeline import SOPPipeline
    from audit.checkpoint_manager import CheckpointManager

    assert callable(main)
    assert callable(create_provider)
    assert callable(initialize_rag)
    assert SOPPipeline is not None
    assert CheckpointManager is not None
