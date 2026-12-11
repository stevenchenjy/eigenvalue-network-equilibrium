"""The graph command consumes completed evidence without rerunning the model."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

from network_models.experiments import run_experiment


PROJECT = Path(__file__).resolve().parents[1]
DATA_WRAPPER = PROJECT / "run_experiment.py"
PLOT_WRAPPER = PROJECT / "plot_results.py"


def blocked_import_command(wrapper, arguments, blocked):
    """Exercise the real launcher in a fresh process with a missing dependency."""
    script = """
import importlib.abc
import runpy
import sys

blocked = BLOCKED
class BlockImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise ImportError('Intentionally unavailable: ' + fullname)

sys.meta_path.insert(0, BlockImports())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
""".replace("BLOCKED", repr(blocked))
    return [sys.executable, "-c", script, str(wrapper), *map(str, arguments)]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_snapshot(output, run_id):
    return {
        path: file_hash(path)
        for kind in ("data", "logs")
        for path in (output / kind / run_id).iterdir()
        if path.is_file()
    }


def assert_evidence_unchanged(snapshot):
    assert {path: file_hash(path) for path in snapshot} == snapshot


@pytest.fixture
def saved_run(tmp_path):
    config = {
        "schema_version": 1, "experiment": "baseline", "metric": "l1",
        "epsilon": 0.001, "max_steps": 100,
        "cases": [{
            "id": "c10", "model": "four_room", "parameters": {"c": 0.1},
            "starts": [
                {"id": "A", "vector": [1, 0, 0, 0]},
                {"id": "C", "vector": [0.5, 0, 0.5, 0]},
                {"id": "D", "vector": [0.25, 0.25, 0.25, 0.25]},
            ],
        }],
    }
    config_path = tmp_path / "external-inputs.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "outputs"
    result = run_experiment(config_path, "saved", output)
    return output, result, config_path


def test_data_help_does_not_require_matplotlib(tmp_path):
    command = blocked_import_command(DATA_WRAPPER, ["--help"], ["matplotlib"])
    process = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr
    assert "--config" in process.stdout
    assert not (tmp_path / "outputs").exists()


def test_complete_data_run_does_not_require_matplotlib(tmp_path):
    command = blocked_import_command(
        DATA_WRAPPER, ["--run-id", "no-plot-dependency", "--output-root", tmp_path],
        ["matplotlib"],
    )
    process = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=45)
    assert process.returncode == 0, process.stderr
    data = tmp_path / "data/no-plot-dependency"
    logs = tmp_path / "logs/no-plot-dependency"
    with (data / "summary.csv").open() as stream:
        assert [int(row["convergence_time"]) for row in csv.DictReader(stream)] == [5, 8, 14, 31, 66, 170, 342]
    with (data / "traces.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 643
    assert {path.name for path in logs.iterdir()} == {"config.json", "run_report.md", "provenance.json"}
    assert not (tmp_path / "figures").exists()
    provenance = json.loads((logs / "provenance.json").read_text())
    assert "matplotlib" not in provenance["runtime"]
    for relative_path, expected in provenance["artifact_sha256"].items():
        assert file_hash(tmp_path / relative_path) == expected


def test_graph_cli_uses_recorded_data_without_model_imports_or_original_config(saved_run, tmp_path):
    output, result, config_path = saved_run
    snapshot = evidence_snapshot(output, "saved")
    config_path.unlink()
    # A plotting-only process must not need numerical computation modules.
    command = blocked_import_command(
        PLOT_WRAPPER, ["--run-id", "saved", "--output-root", output],
        ["network_models.experiments", "network_models.convergence",
         "network_models.matrices", "network_models.eigen_analysis"],
    )
    process = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=45)
    assert process.returncode == 0, process.stderr
    figures = output / "figures/saved"
    assert {p.name for p in figures.iterdir()} == {"magnitude_vs_convergence.png", "distance_traces.png"}
    provenance = json.loads((result["log_dir"] / "plot_provenance.json").read_text())
    assert provenance["command"] == [
        sys.executable, str(PLOT_WRAPPER), "--run-id", "saved", "--output-root", str(output),
    ]
    assert provenance["runtime"]["matplotlib"]
    assert provenance["input_sha256"]
    for relative_path, expected in provenance["input_sha256"].items():
        assert file_hash(output / relative_path) == expected
    for relative_path, expected in provenance["artifact_sha256"].items():
        assert file_hash(output / relative_path) == expected
    assert_evidence_unchanged(snapshot)


def test_graphs_preserve_paper_figure_and_refuse_overwrite(tmp_path):
    from network_models.plotting import plot_run

    run_experiment(PROJECT / "experiments/baseline/config.json", "paper", tmp_path)
    snapshot = evidence_snapshot(tmp_path, "paper")
    plotted = plot_run("paper", tmp_path)
    with Image.open(plotted["figure_dir"] / "magnitude_vs_convergence.png") as image:
        assert image.size == (1440, 792)
        footer = image.crop((0, image.height - 36, image.width, image.height)).convert("RGB")
        assert footer.getextrema() == ((255, 255), (255, 255), (255, 255))
    figure_snapshot = {path: file_hash(path) for path in plotted["figure_dir"].iterdir()}
    with pytest.raises(FileExistsError):
        plot_run("paper", tmp_path)
    assert_evidence_unchanged(snapshot)
    assert_evidence_unchanged(figure_snapshot)


def test_missing_graph_dependency_explains_install_and_preserves_data(saved_run, tmp_path):
    output, result, _ = saved_run
    snapshot = evidence_snapshot(output, "saved")
    command = blocked_import_command(
        PLOT_WRAPPER, ["--run-id", "saved", "--output-root", output], ["matplotlib"],
    )
    process = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=30)
    assert process.returncode == 2
    assert "Graphs not completed" in process.stderr
    assert "Matplotlib" in process.stderr and "pip install" in process.stderr
    assert "Traceback" not in process.stderr
    assert not (output / "figures/saved").exists()
    assert not (result["log_dir"] / "plot_provenance.json").exists()
    assert_evidence_unchanged(snapshot)


def test_plot_failure_preserves_completed_data_and_allows_retry(saved_run, monkeypatch):
    from network_models.plotting import plot_run
    from network_models import visualization

    output, result, _ = saved_run
    snapshot = evidence_snapshot(output, "saved")
    render = visualization.render_figures

    def fail_after_partial_figure(rows, traces, figure_dir, selected_trace_ids=None):
        figure_dir = Path(figure_dir)
        figure_dir.mkdir(parents=True, exist_ok=True)
        (figure_dir / "partial.png").write_bytes(b"incomplete")
        raise RuntimeError("deliberate plotting failure")

    monkeypatch.setattr(visualization, "render_figures", fail_after_partial_figure)
    with pytest.raises(RuntimeError, match="deliberate plotting failure"):
        plot_run("saved", output)
    assert_evidence_unchanged(snapshot)
    assert not (output / "figures/saved").exists()
    assert not (result["log_dir"] / "plot_provenance.json").exists()

    monkeypatch.setattr(visualization, "render_figures", render)
    plotted = plot_run("saved", output)
    assert len(plotted["figure_paths"]) == 2
    assert_evidence_unchanged(snapshot)


@pytest.mark.parametrize("corruption", ["bad_distribution", "unknown_status"])
def test_malformed_saved_data_is_rejected_before_graph_output(saved_run, corruption):
    from network_models.plotting import plot_run

    output, _, _ = saved_run
    path = output / "data/saved" / ("traces.csv" if corruption == "bad_distribution" else "summary.csv")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if corruption == "bad_distribution":
        rows[0]["distribution"] = "[1, 0, 0]"
    else:
        rows[0]["status"] = "claimed_convergent"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    snapshot = evidence_snapshot(output, "saved")
    with pytest.raises(ValueError):
        plot_run("saved", output)
    assert not (output / "figures/saved").exists()
    assert_evidence_unchanged(snapshot)


def test_graph_cli_missing_data_has_clear_error(tmp_path):
    process = subprocess.run(
        [sys.executable, str(PLOT_WRAPPER), "--run-id", "missing", "--output-root", str(tmp_path)],
        cwd=tmp_path, text=True, capture_output=True, timeout=30,
    )
    assert process.returncode == 2
    assert "Graphs not completed" in process.stderr
    assert "Traceback" not in process.stderr
    assert not (tmp_path / "figures").exists()
