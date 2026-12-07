const cutoff = 0.001;
const stepLimit = 100000;
const exampleChance = 0.10;
const summaryHeaders = ["crossing_chance", "eigenvalue_magnitude", "simulated_steps", "predicted_steps", "prediction_error_steps"];
const equilibrium = 0.25;
const crossingChances = [0.40, 0.30, 0.20, 0.10, 0.05, 0.02, 0.01];
const starts = {
  A: [1, 0, 0, 0],
  B: [0, 1, 0, 0],
  C: [0.5, 0, 0.5, 0],
  D: [0.25, 0.25, 0.25, 0.25],
};

function simulate(c, start) {
  const magnitude = Math.abs(1 - 2 * c);
  const stay = (1 - c) / 2;
  const cross = c / 2;
  const matrix = [
    [stay, stay, cross, cross],
    [stay, stay, cross, cross],
    [cross, cross, stay, stay],
    [cross, cross, stay, stay],
  ];
  let p = start;
  const trace = [];
  for (let step = 0; step <= stepLimit; step++) {
    const distance = p.reduce((sum, value) => sum + Math.abs(value - equilibrium), 0);
    trace.push({ step, p, distance });
    if (distance < cutoff) {
      return { magnitude, steps: step, trace };
    }
    // p is a row vector. Each new entry uses one column of the matrix.
    p = p.map((_, col) => p.reduce((sum, value, row) => sum + value * matrix[row][col], 0));
  }
  throw new Error("The step limit was reached.");
}

// For the Room 1 start, D(t) = |λ|^t from step 1 on.
function predictRoomOneSteps(magnitude) {
  for (let step = 1; step <= stepLimit; step++) {
    if (magnitude ** step < cutoff) return step;
  }
  throw new Error("The prediction reached the step limit.");
}

function paperRuns() {
  return crossingChances.map(c => {
    const run = simulate(c, starts.A);
    const predicted = predictRoomOneSteps(run.magnitude);
    return {
      experiment: "crossing", c, label: "A", ...run, predicted,
      error: Math.abs(run.steps - predicted),
    };
  });
}

function startingRuns(c) {
  return Object.entries(starts).map(([label, start]) => ({
    experiment: "start", c, label, ...simulate(c, start),
  }));
}

function summaryCells(run) {
  return [run.c.toFixed(2), run.magnitude.toFixed(2), run.steps, run.predicted, run.error];
}

function drawGraph(svg, {
  xTicks, yTicks, xLabel, yLabel, series,
  xMin = 0, xMax = xTicks.at(-1), yMin = 0, yMax = yTicks.at(-1),
}) {
  const left = 66, right = 610, top = 13, bottom = 229;
  const x = value => left + (value - xMin) / (xMax - xMin) * (right - left);
  const y = value => bottom - (value - yMin) / (yMax - yMin) * (bottom - top);
  const line = (x1, y1, x2, y2, cls) =>
    `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${cls}"/>`;
  const text = (a, b, label, css = "") =>
    `<text x="${a}" y="${b}" text-anchor="middle" class="plot-text ${css}">${label}</text>`;
  let drawing = "";
  for (const t of xTicks) {
    drawing += line(x(t), top, x(t), bottom, "grid") + text(x(t), bottom + 23, t);
  }
  for (const t of yTicks) {
    drawing += line(left, y(t), right, y(t), "grid") + text(left - 24, y(t) + 6, t);
  }
  drawing += line(left, top, left, bottom, "axis") + line(left, bottom, right, bottom, "axis");
  drawing += text((left + right) / 2, bottom + 52, xLabel, "axis-label");
  drawing += `<g transform="translate(16 ${(top + bottom) / 2}) rotate(-90)">${text(0, 0, yLabel, "axis-label")}</g>`;
  for (const { points, color, dash, mark, numbers, scatter, ring } of series) {
    const coords = points.map(([a, b]) => `${x(a)},${y(b)}`).join(" ");
    if (points.length > 1 && !scatter) {
      drawing += `<polyline points="${coords}" fill="none" stroke="${color}" stroke-width="2.6" stroke-dasharray="${dash || "none"}"/>`;
    }
    if (mark) {
      for (const [a, b] of points) {
        const appearance = ring ? `r="7" fill="none" stroke="${color}" stroke-width="1.8"` : `r="4.5" fill="${color}"`;
        drawing += `<circle cx="${x(a)}" cy="${y(b)}" ${appearance}><title>${Number(a.toFixed(6))}, ${b}</title></circle>`;
        if (numbers) drawing += text(x(a), y(b) - 12, b);
      }
    }
  }
  svg.innerHTML = drawing;
}

const colors = { A: "#175477", B: "#b34d15", C: "#24754f", D: "#764469" };

function downloadCsv(filename, headers, rows) {
  const csv = [headers, ...rows].map(row => row.join(",")).join("\n") + "\n";
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function showPage() {
  const get = id => document.getElementById(id);
  const paper = paperRuns();
  const tableRows = paper.map(summaryCells);
  get("paper-rows").innerHTML = tableRows.map(row =>
    `<tr>${row.map(value => `<td>${value}</td>`).join("")}</tr>`
  ).join("");

  function showComparison() {
    const gap = get("comparison-axis").value === "gap";
    const horizontal = run => gap ? 1 - run.magnitude : run.magnitude;
    const xLabel = gap ? "Spectral gap" : "Eigenvalue magnitude |λ|";
    const graph = get("magnitude-graph");
    graph.setAttribute("aria-label", `Predicted and simulated convergence steps versus ${xLabel.toLowerCase()}`);
    drawGraph(graph, {
      xTicks: gap ? [0, 0.2, 0.4, 0.6, 0.8] : [0.2, 0.4, 0.6, 0.8, 1],
      yTicks: [0, 100, 200, 300, 350],
      xMin: gap ? -0.035 : 0.15, xMax: gap ? 0.85 : 1.035, yMin: -10, yMax: 385,
      xLabel, yLabel: "Steps",
      series: [
        { points: paper.map(run => [horizontal(run), run.predicted]), color: colors.A, mark: true, scatter: true, ring: true },
        { points: paper.map(run => [horizontal(run), run.steps]), color: colors.A, mark: true, scatter: true, numbers: true },
      ],
    });
  }

  get("comparison-axis").addEventListener("change", showComparison);
  showComparison();

  const example = paper.find(run => run.c === exampleChance);
  get("first-move-rows").innerHTML = example.trace.slice(0, 3).map(({ step, p, distance }) =>
    `<tr><td>${step}</td><td>[${p.map(value => value.toFixed(2)).join(", ")}]</td><td>${distance.toFixed(2)}</td></tr>`
  ).join("");
  const before = example.trace.at(-2);
  const after = example.trace.at(-1);
  get("cutoff-details").textContent = `At c = ${exampleChance.toFixed(2)}, step ${before.step} is above 0.001 (${before.distance.toFixed(8)}). Step ${after.step} is the first below it (${after.distance.toFixed(8)}).`;

  function showStarts() {
    const c = Number(get("chance").value);
    const show = get("start-view").value;
    const runs = startingRuns(c);
    const shown = runs.filter(run => show === "all" || run.label === show);
    const longest = Math.max(4, ...shown.map(run => run.steps));
    const tick = Math.ceil(longest / 4);
    get("chance-value").value = c.toFixed(2);
    const magnitude = runs[0].magnitude;
    get("start-summary").textContent = `Eigenvalue magnitude ${magnitude.toFixed(2)} for every start (spectral gap ${(1 - magnitude).toFixed(2)}).`;
    get("start-rows").innerHTML = runs.map(run =>
      `<tr><td>${run.label}</td><td>[${starts[run.label].join(", ")}]</td><td>${run.steps}</td></tr>`
    ).join("");
    get("start-legend").innerHTML = shown.map(({ label }) =>
      `<li><span class="key" style="--line:${colors[label]}"></span>Start ${label}${label === "B" ? " (dashed)" : ""}</li>`
    ).join("");
    const series = shown.map(run => ({
      points: run.trace.map(({ step, distance }) => [step, distance]),
      color: colors[run.label],
      dash: run.label === "B" ? "7 4" : "",
      mark: run.trace.length < 3,
    }));
    series.unshift({ points: [[0, cutoff], [4 * tick, cutoff]], color: "#46535c", dash: "2 4" });
    drawGraph(get("start-graph"), {
      xTicks: [0, tick, 2 * tick, 3 * tick, 4 * tick],
      yTicks: [0, 0.5, 1, 1.5],
      xLabel: "Completed steps", yLabel: "L1 distance", series,
    });
  }

  get("chance").addEventListener("input", showStarts);
  get("start-view").addEventListener("change", showStarts);
  get("reset").addEventListener("click", () => {
    get("chance").value = exampleChance.toFixed(2);
    get("start-view").value = "all";
    showStarts();
  });
  get("download-summary").addEventListener("click", () => {
    downloadCsv("four-room-paper-summary.csv", summaryHeaders, tableRows);
  });
  get("download").addEventListener("click", () => {
    const headers = ["experiment", "c", "start", "step", "room_1", "room_2", "room_3", "room_4", "l1_distance"];
    const rows = [...paper, ...startingRuns(exampleChance)].flatMap(run =>
      run.trace.map(({ step, p, distance }) => [run.experiment, run.c, run.label, step, ...p, distance])
    );
    downloadCsv("four-room-paper-data.csv", headers, rows);
  });
  showStarts();
}

if (typeof document !== "undefined") showPage();
