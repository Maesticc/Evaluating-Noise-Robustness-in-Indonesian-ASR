from src.utils import PROJECT_ROOT, relative_to_project, results_path


def test_results_path_uses_config_and_default():
    assert results_path({"paths": {"results_dir": "out/res"}}, "test") == PROJECT_ROOT / "out/res/test"
    assert results_path({"paths": {}}, "test_pilot") == PROJECT_ROOT / "output/results/test_pilot"


def test_relative_to_project():
    assert relative_to_project(PROJECT_ROOT / "output" / "predictions" / "run.json") == "output/predictions/run.json"
    outside = PROJECT_ROOT.parent / "elsewhere.json"
    assert relative_to_project(outside) == str(outside)
