"""Plot a completed data run without rerunning its mathematical calculations."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import shutil
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


def _csv_rows(data, name, required):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    columns = reader.fieldnames or []
    if len(columns) != len(set(columns)) or not required <= set(columns):
        raise ValueError(f"{name} has missing or duplicate columns; required: {sorted(required)}")
    rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{name} contains an incomplete or overlong row")
    return rows


def _number(value, name, minimum=0, maximum=None):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not np.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"{name} is outside its valid range")
    return number


def _integer(value, name):
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a nonnegative integer") from error
    if number < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return number


def _distribution(value, name):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{name} must contain four room probabilities")
    probabilities = np.array([_number(v, name, maximum=1) for v in value])
    if not np.isclose(probabilities.sum(), 1, atol=1e-8, rtol=0):
        raise ValueError(f"{name} probabilities must sum to 1")
    return probabilities


def _load_saved_run(inputs):
    """Read the recorded schema and check the values needed by the two plots."""
    config = json.loads(inputs["config"].decode("utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1 or config.get("experiment") != "baseline":
        raise ValueError("Saved config.json must describe a schema-version-1 four-room baseline")
    selected = config.get("selected_traces", [])
    if not isinstance(selected, list) or not all(isinstance(value, str) for value in selected):
        raise ValueError("Saved selected_traces must be a list of case_id:start_id strings")

    required = {"case_id", "start_id", "model", "n", "parameters", "p0", "eigenvalue_magnitude",
                "metric", "epsilon", "max_steps", "status", "convergence_time", "iterations"}
    rows = _csv_rows(inputs["summary"], "summary.csv", required)
    if not rows:
        raise ValueError("summary.csv has no result rows")
    by_id, traces = {}, {}
    for row in rows:
        if not all(SAFE_ID.fullmatch(row[key]) for key in ("case_id", "start_id")):
            raise ValueError("summary.csv has an invalid case or start ID")
        trace_id = f"{row['case_id']}:{row['start_id']}"
        if trace_id in by_id:
            raise ValueError(f"summary.csv repeats {trace_id}")
        if row["model"] != "four_room" or row["n"] != "4" or row["metric"] != "l1":
            raise ValueError(f"{trace_id} must use the four-room model and L1 distance")
        row["parameters"] = json.loads(row["parameters"])
        if not isinstance(row["parameters"], dict) or set(row["parameters"]) != {"c"}:
            raise ValueError(f"{trace_id} parameters must contain crossing chance c")
        row["parameters"]["c"] = _number(row["parameters"]["c"], f"{trace_id} c", maximum=1)
        row["p0"] = _distribution(json.loads(row["p0"]), f"{trace_id} p0").tolist()
        row["eigenvalue_magnitude"] = _number(row["eigenvalue_magnitude"], f"{trace_id} magnitude", maximum=1)
        row["epsilon"] = _number(row["epsilon"], f"{trace_id} epsilon")
        if row["epsilon"] == 0:
            raise ValueError(f"{trace_id} epsilon must be positive")
        for key in ("max_steps", "iterations"):
            row[key] = _integer(row[key], f"{trace_id} {key}")
        if row["iterations"] > row["max_steps"]:
            raise ValueError(f"{trace_id} iterations exceed max_steps")
        status = row["status"]
        if status not in {"converged", "iteration_limit", "diagnostic_nonergodic"}:
            raise ValueError(f"{trace_id} has an unknown status: {status}")
        time = row["convergence_time"]
        if status == "converged":
            row["convergence_time"] = _integer(time, f"{trace_id} convergence_time")
            if row["convergence_time"] != row["iterations"]:
                raise ValueError(f"{trace_id} convergence time must equal its last recorded step")
        else:
            if time:
                raise ValueError(f"{trace_id} must have a blank convergence time for status {status}")
            row["convergence_time"] = None
            if row["iterations"] != (row["max_steps"] if status == "iteration_limit" else 0):
                raise ValueError(f"{trace_id} iteration count is inconsistent with status {status}")
        by_id[trace_id] = row
        if status != "diagnostic_nonergodic":
            traces[trace_id] = {key: row[key] for key in ("case_id", "start_id", "p0", "epsilon", "metric", "convergence_time")}
            traces[trace_id].update(distances=[], distributions=[])

    required = {"case_id", "start_id", "t", "distance", "distribution", "metric", "epsilon"}
    for row in _csv_rows(inputs["traces"], "traces.csv", required):
        trace_id = f"{row['case_id']}:{row['start_id']}"
        if trace_id not in traces:
            raise ValueError(f"traces.csv has an unknown or nonergodic trace: {trace_id}")
        trace = traces[trace_id]
        if _integer(row["t"], f"{trace_id} t") != len(trace["distances"]):
            raise ValueError(f"{trace_id} steps must be consecutive from t=0")
        if row["metric"] != "l1" or _number(row["epsilon"], f"{trace_id} epsilon") != trace["epsilon"]:
            raise ValueError(f"{trace_id} trace metric or epsilon differs from summary.csv")
        trace["distances"].append(_number(row["distance"], f"{trace_id} distance"))
        trace["distributions"].append(_distribution(json.loads(row["distribution"]), f"{trace_id} distribution"))
    for trace_id, trace in traces.items():
        if len(trace["distances"]) != by_id[trace_id]["iterations"] + 1:
            raise ValueError(f"{trace_id} is missing recorded trajectory steps")
        if not np.allclose(trace["distributions"][0], trace["p0"], atol=1e-12, rtol=0):
            raise ValueError(f"{trace_id} step 0 differs from the recorded start")
        trace["distances"] = np.array(trace["distances"])
        trace["distributions"] = np.array(trace["distributions"])
        # A converged run should cross the cutoff only on its last saved step.
        below = trace["distances"] < trace["epsilon"]
        expected_crossing = trace["convergence_time"] is not None
        if np.any(below[:-1]) or bool(below[-1]) != expected_crossing:
            raise ValueError(f"{trace_id} distances disagree with the recorded stopping status")
    if not set(selected) <= set(by_id):
        raise ValueError("Saved selected_traces contains an unknown result ID")
    return rows, traces, selected


def plot_run(run_id, output_root=None, command=None):
    """Render a fresh graph run from saved CSVs; leave all data files unchanged."""
    if not isinstance(run_id, str) or not SAFE_ID.fullmatch(run_id):
        raise ValueError("run_id must use 1–80 letters, digits, underscores or hyphens")
    output_root = Path(output_root).resolve() if output_root else ROOT / "outputs"
    data_dir, log_dir = (output_root / kind / run_id for kind in ("data", "logs"))
    figure_dir = output_root / "figures" / run_id
    provenance_path = log_dir / "plot_provenance.json"
    if figure_dir.exists() or provenance_path.exists():
        raise FileExistsError(f"Graphs for run {run_id!r} already exist; use a fresh data run ID")
    paths = {"summary": data_dir / "summary.csv", "traces": data_dir / "traces.csv", "config": log_dir / "config.json"}
    inputs = {name: path.read_bytes() for name, path in paths.items()}
    rows, traces, selected = _load_saved_run(inputs)
    try:
        from .visualization import render_figures
        import matplotlib
    except ImportError as error:
        raise ImportError("Graph generation needs Matplotlib. Install it with: python -m pip install '.[plot]'") from error

    now = datetime.now(timezone.utc)
    figure_dir.mkdir(parents=True, exist_ok=False)
    wrote_provenance = False
    try:
        figure_paths = render_figures(rows, traces, figure_dir, selected)
        if any(path.read_bytes() != inputs[name] for name, path in paths.items()):
            raise ValueError("Saved plot inputs changed during graph generation; retry with stable input files")
        source_paths = [Path(__file__), Path(__file__).with_name("visualization.py"), ROOT / "plot_results.py", ROOT / "pyproject.toml"]
        provenance = {
            "schema_version": 1, "run_id": run_id, "stage": "plotting",
            "started_utc": now.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
            "command": command if command is not None else [sys.executable, "-m", "network_models.plotting", "--run-id", run_id, "--output-root", str(output_root)],
            "working_directory": str(Path.cwd()), "output_root": str(output_root),
            "method": "Plot saved summary.csv and traces.csv using recorded config.json; no simulation or eigenvalue calculation.",
            "selected_traces": selected,
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()},
            "input_sha256": {str(paths[name].relative_to(output_root)): hashlib.sha256(data).hexdigest() for name, data in inputs.items()},
            "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
            "artifact_sha256": {str(path.relative_to(output_root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in figure_paths},
            "display_note": "Distance plots use a floor of one tenth of the smallest selected cutoff. Values below it are marked with downward triangles; raw CSV values are unchanged. Starts already below cutoff at t=0 are legend-only.",
        }
        with provenance_path.open("x", encoding="utf-8") as stream:
            wrote_provenance = True
            stream.write(json.dumps(provenance, indent=2, sort_keys=True, allow_nan=False) + "\n")
    except BaseException:
        shutil.rmtree(figure_dir)
        if wrote_provenance:
            provenance_path.unlink()
        raise
    return {"run_id": run_id, "rows": rows, "traces": traces, "figure_dir": figure_dir,
            "log_dir": log_dir, "figure_paths": figure_paths, "provenance": provenance, "provenance_path": provenance_path}


def main(argv=None, command=None):
    parser = argparse.ArgumentParser(description="Plot saved results without rerunning the experiment.")
    parser.add_argument("--run-id", required=True, help="Completed data run to plot")
    parser.add_argument("--output-root", type=Path, help="Default: repository outputs directory")
    args = parser.parse_args(argv)
    try:
        result = plot_run(args.run_id, args.output_root, command=command)
    except (ValueError, TypeError, OSError, KeyError, csv.Error, ImportError, ArithmeticError) as error:
        parser.exit(2, f"Graphs not completed: {error}\n")
    print(f"Graphs for saved run: {result['run_id']}")
    print(f"Figures: {result['figure_dir']}\nPlot provenance: {result['provenance_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(command=[sys.executable, "-m", "network_models.plotting", *sys.argv[1:]]))
