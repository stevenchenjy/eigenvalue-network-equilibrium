"""Checks of exported results and failure behavior."""

import copy
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import uuid

import numpy as np
import pytest

from network_models import experiments
from network_models.experiments import prepare_config, run_experiment


PROJECT = Path(__file__).resolve().parents[1]
WRAPPER = PROJECT / "run_experiment.py"


def small_config():
    return {
        "schema_version": 1, "experiment": "baseline", "metric": "l1",
        "epsilon": 0.001, "max_steps": 100,
        "cases": [{"id": "c10", "model": "four_room", "parameters": {"c": 0.1},
                   "starts": [{"id": "A", "vector": [1, 0, 0, 0]},
                              {"id": "C", "vector": [0.5, 0, 0.5, 0]},
                              {"id": "D", "vector": [0.25, 0.25, 0.25, 0.25]}]}],
    }


def write_config(tmp_path, config=None):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config or small_config()), encoding="utf-8")
    return path


@pytest.mark.parametrize("c,magnitude", [(0.1, 0.8), (0.5, 0.0), (0.9, 0.8)])
def test_reported_magnitude_uses_formula_while_retaining_numerical_diagnostic(tmp_path, monkeypatch, c, magnitude):
    numerical_summary = experiments.spectral_summary

    def slightly_rounded_summary(matrix):
        spectrum = numerical_summary(matrix)
        # Add a tiny rounding error to check that the CSV still uses |1 - 2c|.
        return replace(spectrum, slem=spectrum.slem + 1e-13)

    monkeypatch.setattr(experiments, "spectral_summary", slightly_rounded_summary)
    config = small_config()
    config["cases"][0]["parameters"]["c"] = c
    result = run_experiment(write_config(tmp_path, config), "formula", tmp_path / "outputs")
    assert all(row["eigenvalue_magnitude"] == magnitude for row in result["rows"])
    with (result["data_dir"] / "summary.csv").open() as stream:
        assert all(float(row["eigenvalue_magnitude"]) == magnitude for row in csv.DictReader(stream))
    details = json.loads((result["data_dir"] / "case_details.json").read_text())
    assert details[0]["spectrum"]["slem"] > magnitude


def test_inconsistent_numerical_spectrum_is_rejected_before_export(tmp_path, monkeypatch):
    numerical_summary = experiments.spectral_summary
    monkeypatch.setattr(experiments, "spectral_summary",
                        lambda matrix: replace(numerical_summary(matrix), slem=0.1))
    output = tmp_path / "outputs"
    with pytest.raises(ArithmeticError, match="numerical spectrum"):
        run_experiment(write_config(tmp_path), "inconsistent", output)
    assert not output.exists()


def test_cli_exports_crossing_trace_and_valid_hashes(tmp_path):
    config_path = write_config(tmp_path)
    output_root = tmp_path / "outputs"
    command = [sys.executable, str(WRAPPER), "--config", str(config_path),
               "--run-id", "test-cli", "--output-root", str(output_root)]
    process = subprocess.run(command, text=True, capture_output=True, timeout=45)
    assert process.returncode == 0, process.stderr
    assert process.stdout.startswith("Run: test-cli\n")
    with (output_root / "data/test-cli/summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    by_start = {row["start_id"]: row for row in summary}
    assert {row["status"] for row in summary} == {"converged"}
    assert int(by_start["A"]["convergence_time"]) == 31
    assert int(by_start["C"]["convergence_time"]) == 1
    assert int(by_start["D"]["convergence_time"]) == 0
    with (output_root / "data/test-cli/traces.csv").open() as stream:
        traces = list(csv.DictReader(stream))
    point_trace = [row for row in traces if row["start_id"] == "A"]
    assert len(point_trace) == 32
    assert float(point_trace[-2]["distance"]) >= 0.001
    assert float(point_trace[-1]["distance"]) < 0.001
    assert int(point_trace[0]["t"]) == 0
    np.testing.assert_allclose(json.loads(point_trace[1]["distribution"]), [.45, .45, .05, .05])
    provenance = json.loads((output_root / "logs/test-cli/provenance.json").read_text())
    obsolete_keys = {"academic_use", "student_authored", "instructor_approval"}
    assert not obsolete_keys.intersection(summary[0])
    assert not obsolete_keys.intersection(provenance)
    assert provenance["config_file_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest()
    assert provenance["command"] == command
    assert provenance["source_sha256"]
    for relative_path, expected_hash in provenance["artifact_sha256"].items():
        assert hashlib.sha256((output_root / relative_path).read_bytes()).hexdigest() == expected_hash
    report = (output_root / "logs/test-cli/run_report.md").read_text(encoding="utf-8")
    generated_text = "\n".join([
        process.stdout, (output_root / "data/test-cli/summary.csv").read_text(),
        report, json.dumps(provenance),
    ]).lower()
    for obsolete_notice in ["not approved", "assessed use", "instructor approval",
                            "student independent verification", "material passport"]:
        assert obsolete_notice not in generated_text
    assert not (output_root / "figures").exists()
    assert "matplotlib" not in provenance["runtime"]


def test_default_cli_runs_only_the_seven_paper_cases(tmp_path):
    command = [sys.executable, str(WRAPPER), "--run-id", "paper", "--output-root", str(tmp_path)]
    process = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, timeout=45)
    assert process.returncode == 0, process.stderr
    assert {path.name for path in (tmp_path / "data").iterdir()} == {"paper"}

    with (tmp_path / "data/paper/summary.csv").open() as stream:
        measured = [int(row["convergence_time"]) for row in csv.DictReader(stream)]
    assert measured == [5, 8, 14, 31, 66, 170, 342]
    run_report = (tmp_path / "logs/paper/run_report.md").read_text(encoding="utf-8")
    assert "Four-room convergence near the cutoff" in run_report
    assert "Eigenvalue magnitude | Cutoff | Convergence time (steps)" in run_report
    assert "Distance before | Distance at crossing" in run_report
    assert "| c10:A | 0.1 | 0.8 | 0.001 | 31 | 0.00123794 | 0.000990352" in run_report
    with (tmp_path / "data/paper/traces.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 643
    assert not (tmp_path / "figures").exists()
    assert process.stdout.count("Run report:") == 1


def test_retired_experiment_choice_is_rejected(tmp_path):
    process = subprocess.run(
        [sys.executable, str(WRAPPER), "--experiment", "different-starts", "--output-root", str(tmp_path)],
        text=True, capture_output=True, timeout=30,
    )
    assert process.returncode == 2
    assert "unrecognized arguments" in process.stderr
    assert not (tmp_path / "data").exists()


def test_identical_design_repeats_tables_and_refuses_overwrite(tmp_path):
    path = write_config(tmp_path)
    output = tmp_path / "output"
    first = run_experiment(path, "first", output)
    second = run_experiment(path, "second", output)
    for filename in ["summary.csv", "traces.csv", "case_details.json"]:
        assert (first["data_dir"] / filename).read_bytes() == (second["data_dir"] / filename).read_bytes()
    original = (first["data_dir"] / "summary.csv").read_bytes()
    with pytest.raises(FileExistsError):
        run_experiment(path, "first", output)
    assert (first["data_dir"] / "summary.csv").read_bytes() == original


@pytest.mark.parametrize("mutation", ["bad_last_start", "entry_over_one", "unknown_key", "nan_epsilon", "duplicate_case", "bad_model", "path_run_id"])
def test_invalid_design_has_no_partial_output(tmp_path, mutation):
    config = small_config()
    run_id = "bad"
    if mutation == "bad_last_start":
        config["cases"][0]["starts"].append({"id": "bad", "vector": [1, 1, 0, 0]})
    elif mutation == "entry_over_one":
        vector = [1 + 3e-13, 1e-13, 0, 0]
        assert np.isclose(sum(vector), 1, atol=1e-12, rtol=0)
        config["cases"][0]["starts"].append({"id": "bad", "vector": vector})
    elif mutation == "unknown_key":
        config["epslion"] = .01
    elif mutation == "nan_epsilon":
        config["epsilon"] = float("nan")
    elif mutation == "duplicate_case":
        config["cases"].append(copy.deepcopy(config["cases"][0]))
    elif mutation == "bad_model":
        config["cases"][0]["model"] = "does_not_exist"
    else:
        run_id = "../escape"
    path = write_config(tmp_path, config)
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        run_experiment(path, run_id, output)
    assert not output.exists()


def test_periodic_case_is_diagnosed_without_false_time(tmp_path):
    config = small_config()
    config["cases"].append({"id": "periodic", "model": "four_room", "parameters": {"c": 1.},
                            "starts": [{"id": "A", "vector": [1, 0, 0, 0]}]})
    result = run_experiment(write_config(tmp_path, config), "periodic", tmp_path / "out")
    periodic = [row for row in result["rows"] if row["case_id"] == "periodic"][0]
    assert periodic["status"] == "diagnostic_nonergodic"
    assert periodic["convergence_time"] is None
    assert periodic["period"] == 2
    assert "periodic:A" not in result["traces"]


def test_every_shipped_configuration_validates():
    project = Path(__file__).resolve().parents[1]
    paths = sorted((project / "experiments").glob("*/config.json"))
    assert {path.parent.name for path in paths} == {"baseline"}
    for path in paths:
        config = json.loads(path.read_text())
        assert prepare_config(config)


def test_cli_reports_numerically_unresolved_stationary_system(tmp_path):
    config = small_config()
    config["cases"][0]["parameters"]["c"] = 1e-10
    path = write_config(tmp_path, config)
    output = tmp_path / "output"
    process = subprocess.run(
        [sys.executable, str(WRAPPER), "--config", str(path),
         "--run-id", "ill-conditioned", "--output-root", str(output)],
        text=True, capture_output=True, timeout=30,
    )
    assert process.returncode == 2
    assert "Experiment not completed" in process.stderr
    assert "ill-conditioned" in process.stderr
    assert "Traceback" not in process.stderr
    assert not output.exists()


def test_launcher_from_other_directory_uses_current_source_and_project_outputs(tmp_path):
    path = write_config(tmp_path)
    other_directory = tmp_path / "different-working-directory"
    other_directory.mkdir()
    run_id = f"test-cwd-{uuid.uuid4().hex}"
    output_dirs = [PROJECT / "outputs" / kind / run_id for kind in ("data", "figures", "logs")]
    assert not any(p.exists() for p in output_dirs)
    command = [sys.executable, str(WRAPPER), "--config", str(path), "--run-id", run_id]
    try:
        process = subprocess.run(command, cwd=other_directory, text=True, capture_output=True, timeout=45)
        assert process.returncode == 0, process.stderr
        assert output_dirs[0].is_dir() and output_dirs[2].is_dir()
        assert not output_dirs[1].exists()
        assert not (other_directory / "outputs").exists()
        provenance = json.loads((output_dirs[2] / "provenance.json").read_text())
        assert provenance["output_root"] == str(PROJECT / "outputs")
        assert Path(provenance["working_directory"]).resolve() == other_directory.resolve()
        assert provenance["command"] == command
        for relative_path in ["run_experiment.py", "src/network_models/experiments.py", "requirements-lock.txt", "pyproject.toml"]:
            assert provenance["source_sha256"][relative_path] == hashlib.sha256((PROJECT / relative_path).read_bytes()).hexdigest()
        graph_line = next(line for line in process.stdout.splitlines() if line.startswith("Graph step: "))
        graph_command = shlex.split(graph_line.removeprefix("Graph step: "))
        assert graph_command == [sys.executable, str(PROJECT / "plot_results.py"), "--run-id", run_id,
                                 "--output-root", str(PROJECT / "outputs")]
        graph_process = subprocess.run(graph_command, cwd=other_directory, text=True, capture_output=True, timeout=45)
        assert graph_process.returncode == 0, graph_process.stderr
        assert len(list(output_dirs[1].glob("*.png"))) == 2
        assert (output_dirs[2] / "plot_provenance.json").is_file()
        assert not (other_directory / "outputs").exists()
    finally:
        for path in output_dirs:
            if path.exists():
                shutil.rmtree(path)
