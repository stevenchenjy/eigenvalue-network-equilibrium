"""Run the four-room experiment and save the settings, results and steps."""

import argparse
import csv
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import shlex
import sys

import numpy as np

from .matrices import four_room
from .convergence import simulate, validate_distribution
from .diagnostics import diagnose_chain, validate_stochastic
from .eigen_analysis import spectral_summary, stationary_distribution


ROOT = Path(__file__).resolve().parents[2]
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
# Each row in summary.csv describes one matrix and one starting distribution.
SUMMARY_FIELDS = [
    "case_id", "start_id", "model", "n", "parameters", "p0", "stationary", "eigenvalues",
    "eigenvalue_magnitude", "metric", "epsilon", "max_steps", "status", "convergence_time",
    "iterations", "initial_distance", "final_distance", "stationary_residual_l1",
    "irreducible", "aperiodic", "period",
]


def _jsonable(value):
    """Convert arrays and complex eigenvalues into values JSON can store."""
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (complex, np.complexfloating)):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, np.generic):
        return value.item()
    return value


def canonical_json(value):
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _positive_finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _identifier(value, name):
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise ValueError(f"{name} must use 1–80 letters, digits, underscores or hyphens and start with a letter/digit")
    return value


def _plot_command(run_id, output_root):
    return shlex.join([sys.executable, str(ROOT / "plot_results.py"), "--run-id", run_id,
                       "--output-root", str(output_root)])


def _keys(obj, allowed, name):
    if not isinstance(obj, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(obj) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}")


def _starting_vector(spec, matrix, stationary):
    """Build p(0), the room probabilities before the first move."""
    _keys(spec, {"id", "vector", "kind", "node"}, "start")
    _identifier(spec.get("id"), "start id")
    n = matrix.shape[0]
    if "vector" in spec:
        if "kind" in spec or "node" in spec:
            raise ValueError("A start must specify either vector or kind, not both")
        p0 = spec["vector"]
    elif spec.get("kind") == "point":
        node = spec.get("node", 0)
        if isinstance(node, bool) or not isinstance(node, int) or not 0 <= node < n:
            raise ValueError("Point-start node must be a valid integer index")
        p0 = np.zeros(n)
        p0[node] = 1.0
    elif spec.get("kind") == "uniform":
        if "node" in spec:
            raise ValueError("node is only valid for a point start")
        p0 = np.ones(n) / n
    elif spec.get("kind") == "stationary":
        if "node" in spec or stationary is None:
            raise ValueError("Stationary start needs a uniquely calculated stationary vector and no node")
        p0 = stationary.copy()
    else:
        raise ValueError("A start needs a vector or kind point/uniform/stationary")
    return validate_distribution(p0, n)


def prepare_config(config):
    """Check all cases and starting vectors before saving any results."""
    _keys(config, {
        "schema_version", "experiment", "description", "metric", "epsilon", "max_steps",
        "cases", "selected_traces",
    }, "configuration")
    if config.get("schema_version") != 1 or isinstance(config.get("schema_version"), bool):
        raise ValueError("schema_version must be 1")
    if config.get("experiment") != "baseline":
        raise ValueError("experiment must be 'baseline' for the four-room design")
    metric = config.get("metric", "l1")
    if metric != "l1":
        raise ValueError("metric must be l1")
    epsilon = _positive_finite(config.get("epsilon", 0.001), "epsilon")
    max_steps = config.get("max_steps", 100000)
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    cases = config.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty list")
    selected = config.get("selected_traces", [])
    if not isinstance(selected, list) or not all(isinstance(v, str) for v in selected):
        raise ValueError("selected_traces must be a list of case_id:start_id strings")
    prepared, seen, trace_ids = [], set(), set()
    # In Table 1, only the crossing chance c changes between runs.
    for case in cases:
        _keys(case, {"id", "model", "parameters", "starts", "epsilon"}, "case")
        case_id = _identifier(case.get("id"), "case id")
        if case_id in seen:
            raise ValueError(f"Duplicate case id: {case_id}")
        seen.add(case_id)
        model = case.get("model")
        if model != "four_room":
            raise ValueError("model must be 'four_room'")
        parameters = case.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be an object")
        try:
            matrix = validate_stochastic(four_room(**parameters))
        except TypeError as error:
            raise ValueError(f"Invalid parameters for {case_id}: {error}") from error
        diagnostic = diagnose_chain(matrix)
        stationary = stationary_distribution(matrix) if diagnostic.irreducible else None
        spectrum = spectral_summary(matrix)
        # Each move multiplies the difference between group totals by (1 - c) - c.
        # Take the absolute value of this eigenvalue to get its magnitude.
        magnitude = abs(1 - 2 * parameters["c"])
        # Check this magnitude against the eigenvalues NumPy found for P.
        if not np.isclose(magnitude, spectrum.slem, atol=1e-12, rtol=0):
            raise ArithmeticError(f"{case_id}: four-room formula magnitude disagrees with the numerical spectrum")
        case_epsilon = _positive_finite(case.get("epsilon", epsilon), f"epsilon for {case_id}")
        starts = case.get("starts")
        if not isinstance(starts, list) or not starts:
            raise ValueError("Each case needs a nonempty starts list")
        start_vectors = {}
        for start in starts:
            p0 = _starting_vector(start, matrix, stationary)
            start_id = start["id"]
            if start_id in start_vectors:
                raise ValueError(f"Duplicate start id in {case_id}: {start_id}")
            start_vectors[start_id] = p0
            trace_ids.add(f"{case_id}:{start_id}")
        prepared.append({
            "case_id": case_id, "model": model, "parameters": parameters,
            "matrix": matrix, "diagnostic": diagnostic, "spectrum": spectrum,
            "eigenvalue_magnitude": magnitude,
            "stationary": stationary, "starts": start_vectors,
            "epsilon": case_epsilon, "metric": metric, "max_steps": max_steps,
        })
    if not set(selected) <= trace_ids:
        raise ValueError(f"Unknown selected trace IDs: {sorted(set(selected) - trace_ids)}")
    return prepared


def calculate_cases(prepared):
    """Calculate all results without writing files; rejected chains are diagnosed."""
    rows, traces, details = [], {}, []
    for case in prepared:
        matrix, diagnostic, spectrum = case["matrix"], case["diagnostic"], case["spectrum"]
        stationary = case["stationary"]
        details.append({
            "case_id": case["case_id"], "model": case["model"], "parameters": case["parameters"],
            "transition_matrix": matrix, "starts": case["starts"], "diagnostics": diagnostic,
            "stationary": stationary, "spectrum": spectrum,
        })
        # The matrix stays the same for every start in this case.
        for start_id, p0 in case["starts"].items():
            row = {
                "case_id": case["case_id"], "start_id": start_id, "model": case["model"],
                "n": matrix.shape[0], "parameters": case["parameters"], "p0": p0.tolist(),
                "stationary": None if stationary is None else stationary.tolist(),
                "eigenvalues": _jsonable(spectrum.eigenvalues), "eigenvalue_magnitude": case["eigenvalue_magnitude"],
                "metric": case["metric"], "epsilon": case["epsilon"], "max_steps": case["max_steps"],
                "irreducible": diagnostic.irreducible, "aperiodic": diagnostic.aperiodic,
                "period": diagnostic.period,
                # At equilibrium, one more move should leave the probabilities unchanged.
                "stationary_residual_l1": None if stationary is None else float(np.abs(stationary @ matrix - stationary).sum()),
            }
            if not diagnostic.ergodic:
                # Record why the chain was skipped and leave its time blank.
                row.update(status="diagnostic_nonergodic", convergence_time=None, iterations=0, initial_distance=None, final_distance=None)
            else:
                # Measure time by multiplying p by P until the L1 distance is below the cutoff.
                result = simulate(matrix, p0, epsilon=case["epsilon"], max_steps=case["max_steps"], metric=case["metric"])
                row.update(
                    status=result.status, convergence_time=result.convergence_time,
                    iterations=result.iterations, initial_distance=float(result.distances[0]),
                    final_distance=float(result.distances[-1]),
                )
                traces[f"{case['case_id']}:{start_id}"] = {
                    "case_id": case["case_id"], "start_id": start_id, "p0": p0.tolist(),
                    "distances": result.distances, "distributions": result.distributions,
                    "epsilon": case["epsilon"], "metric": case["metric"],
                    "convergence_time": result.convergence_time,
                }
            rows.append(row)
    return rows, traces, details


def _write_json(path, value):
    path.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _fresh_output_directories(output_root, run_id):
    directories = [output_root / kind / run_id for kind in ("data", "logs")]
    if any(path.exists() for path in directories):
        raise FileExistsError(f"Run {run_id!r} already has output; choose a fresh --run-id")
    return directories


def _four_room_cutoff_lines(rows, traces):
    """Show the distance on either side of the four-room stopping step."""
    cases = [
        row for row in rows
        if row["model"] == "four_room" and row["metric"] == "l1"
        and row["status"] != "diagnostic_nonergodic"
    ]
    if not cases:
        return []

    lines = [
        "", "## Four-room convergence near the cutoff", "",
        "From step 1 onward, the two rooms in each group have equal probabilities.",
        "Each later move multiplies every difference from equilibrium by `1 - 2*c`.",
        "The L1 distance therefore keeps the fraction `abs(1 - 2*c)` after each move.",
        "The program measures each distance from the updated room probabilities.", "",
        "Convergence time is the first step when the distance falls below the cutoff.",
        "The displayed distances are rounded. Open `traces.csv` to see the full values.", "",
        "| Case / start | c | Eigenvalue magnitude | Cutoff | Convergence time (steps) | Distance before | Distance at crossing |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cases:
        case_start = f"{row['case_id']}:{row['start_id']}"
        c = row["parameters"]["c"]
        time = row["convergence_time"]
        distances = traces[case_start]["distances"]
        # For c = 0.10 in Table 1, step 30 is above 0.001 and step 31 is below.
        before = f"{distances[time - 1]:.8g}" if time else "—"
        crossing = f"{distances[time]:.8g}" if time is not None else "—"
        time_label = time if time is not None else "Not reached"
        lines.append(
            f"| {case_start} | {c:g} | {row['eigenvalue_magnitude']:.8g} | {row['epsilon']:g} | {time_label} "
            f"| {before} | {crossing} |"
        )
    return lines


def run_experiment(config_path, run_id=None, output_root=None, command=None):
    """Run a validated design and export data and its receipt without plotting."""
    config_path = Path(config_path).resolve()
    raw_config = config_path.read_bytes()
    config = json.loads(raw_config)
    prepared = prepare_config(config)
    now = datetime.now(timezone.utc)
    run_id = _identifier(run_id or f"{config['experiment']}-{now.strftime('%Y%m%dT%H%M%S%fZ')}", "run id")
    output_root = Path(output_root).resolve() if output_root else ROOT / "outputs"
    data_dir, log_dir = _fresh_output_directories(output_root, run_id)
    rows, traces, details = calculate_cases(prepared)
    for path in (data_dir, log_dir):
        path.mkdir(parents=True, exist_ok=False)

    with (data_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: canonical_json(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    # Save every step, including step 0, even for runs left off the distance graph.
    with (data_dir / "traces.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "start_id", "t", "distance", "distribution", "metric", "epsilon"])
        writer.writeheader()
        for trace in traces.values():
            for t, distance in enumerate(trace["distances"]):
                writer.writerow({
                    "case_id": trace["case_id"], "start_id": trace["start_id"], "t": t,
                    "distance": float(distance), "distribution": canonical_json(trace["distributions"][t]),
                    "metric": trace["metric"], "epsilon": trace["epsilon"],
                })
    _write_json(data_dir / "case_details.json", details)

    converged = sum(r["status"] == "converged" for r in rows)
    limited = sum(r["status"] == "iteration_limit" for r in rows)
    rejected = sum(r["status"] == "diagnostic_nonergodic" for r in rows)
    report = [
        "# Run report", "",
        f"- Run ID: `{run_id}`", f"- Started (UTC): {now.isoformat()}",
        "- Method: deterministic row-vector probability propagation; no random walkers or RNG.", "",
        "## Execution", "", f"Configuration: `{config_path}`",
        f"Cases/starts: {len(rows)}; converged: {converged}; iteration limit: {limited}; diagnosed nonergodic: {rejected}.",
        "The status 'converged' refers to the configured strict numerical threshold for that starting vector; it is not a worst-case mixing-time claim.", "",
        "| Case | Start | Metric | ε | Eigenvalue magnitude | Status | First step with D(t) < ε |", "|---|---|---|---|---|---|---|",
    ]
    report.extend(f"| {r['case_id']} | {r['start_id']} | {r['metric']} | {r['epsilon']:g} | {r['eigenvalue_magnitude']:.8g} | {r['status']} | {r['convergence_time'] if r['convergence_time'] is not None else '—'} |" for r in rows)
    report.extend(_four_room_cutoff_lines(rows, traces))
    graph_command = _plot_command(run_id, output_root)
    report.extend(["", "## Graphs", "", "Graph generation is a separate step. This command plots the saved CSVs and recorded configuration:", "", f"`{graph_command}`", "", "The data step does not require Matplotlib.", ""])
    (log_dir / "run_report.md").write_text("\n".join(report), encoding="utf-8")
    _write_json(log_dir / "config.json", config)
    artifacts = sorted([*data_dir.glob("*"), log_dir / "run_report.md", log_dir / "config.json"])
    source_dir = Path(__file__).parent
    source_paths = [*(source_dir / name for name in (
        "__init__.py", "matrices.py", "convergence.py", "diagnostics.py",
        "eigen_analysis.py", "experiments.py",
    )), *(ROOT / name for name in (
        "run_experiment.py", "requirements.txt", "requirements-lock.txt", "pyproject.toml",
    ))]
    source_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(source_paths) if p.is_file()}
    if command is None:
        command = [sys.executable, "-m", "network_models.experiments", "--config", str(config_path),
                   "--run-id", run_id, "--output-root", str(output_root)]
    # Keep the command, inputs and software versions so the run can be repeated.
    provenance = {
        "schema_version": 1, "run_id": run_id, "experiment": config["experiment"],
        "started_utc": now.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "working_directory": str(Path.cwd()), "config_path": str(config_path),
        "config_file_sha256": hashlib.sha256(raw_config).hexdigest(),
        "config_canonical_sha256": hashlib.sha256(canonical_json(config).encode()).hexdigest(),
        "config": config,
        "deterministic": True, "random_seed": None,
        "row_stochastic": True, "update_rule": "p_next = p @ P", "stopping_rule": "distance < epsilon; t=0 checked",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "source_sha256": source_hashes,
        "artifact_sha256": {str(p.relative_to(output_root)): sha256_file(p) for p in artifacts},
        "counts": {"total": len(rows), "converged": converged, "iteration_limit": limited, "diagnostic_nonergodic": rejected},
        "output_root": str(output_root),
        "reproducibility_note": "Numerical tables/traces repeat exactly on the same software/runtime. Timestamps, paths and run IDs differ between runs. Figures and their provenance are generated separately from these saved data.",
    }
    _write_json(log_dir / "provenance.json", provenance)
    return {"run_id": run_id, "rows": rows, "traces": traces, "provenance": provenance, "data_dir": data_dir, "log_dir": log_dir}


def _print_run(result):
    print(f"Run: {result['run_id']}")
    print("case_id,start_id,eigenvalue_magnitude,status,convergence_time")
    for row in result["rows"]:
        print(f"{row['case_id']},{row['start_id']},{row['eigenvalue_magnitude']:.8g},{row['status']},{row['convergence_time']}")
    print(f"Run report: {result['log_dir'] / 'run_report.md'}")
    print(f"Data: {result['data_dir']}\nProvenance: {result['log_dir'] / 'provenance.json'}")
    print(f"Graph step: {_plot_command(result['run_id'], result['data_dir'].parents[1])}")


def main(argv=None, command=None):
    parser = argparse.ArgumentParser(
        description="Run the paper’s seven crossing chances by default."
    )
    parser.add_argument("--config", type=Path, help="Run four-room cases listed in a JSON file")
    parser.add_argument("--run-id", help="Fresh output name")
    parser.add_argument("--output-root", type=Path, help="Default: repository outputs directory")
    args = parser.parse_args(argv)
    if command is None:
        command = [sys.executable, "-m", "network_models.experiments", *(sys.argv[1:] if argv is None else argv)]

    config_path = args.config
    if config_path is None:
        # The default file starts all seven runs in Room 1.
        config_path = ROOT / "experiments" / "baseline" / "config.json"

    try:
        output_root = args.output_root or ROOT / "outputs"
        result = run_experiment(config_path, args.run_id, output_root, command=command)
        _print_run(result)
    except (ValueError, TypeError, OSError, KeyError, ArithmeticError) as error:
        parser.exit(2, f"Experiment not completed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
