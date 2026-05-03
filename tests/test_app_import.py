import importlib.util
from pathlib import Path

import gradio.blocks


def test_app_import_creates_demo_without_launching(monkeypatch):
    def fail_launch(*args, **kwargs):
        raise AssertionError("app.py launched Gradio during import")

    monkeypatch.setattr(gradio.blocks.Blocks, "launch", fail_launch)

    spec = importlib.util.spec_from_file_location("qfind_app_import_test", Path("app.py"))
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert hasattr(module, "demo")
    assert isinstance(module.demo, gradio.blocks.Blocks)
