// The browser runs the seven Table 1 cases using these fixed settings.
const cutoff = 0.001;
const stepLimit = 100000;
const exampleChance = 0.10;
const summaryHeaders = ["crossing_chance", "eigenvalue_magnitude", "convergence_time_steps"];
const equilibrium = 0.25;
const crossingChances = [0.40, 0.30, 0.20, 0.10, 0.05, 0.02, 0.01];

function simulate(c) {
  // From step 1 on, each move multiplies the L1 distance by |1 - 2c|.
  const magnitude = Math.abs(1 - 2 * c);
  // Split each group's probability equally between its two rooms.
  const stay = (1 - c) / 2;
  const cross = c / 2;
  const matrix = [
    [stay, stay, cross, cross],
    [stay, stay, cross, cross],
    [cross, cross, stay, stay],
    [cross, cross, stay, stay],
  ];
  let p = [1, 0, 0, 0]; // Every run starts in Room 1.
  const trace = [];
  for (let step = 0; step <= stepLimit; step++) {
    // L1 adds up how far each room's probability is from 0.25.
    const distance = p.reduce((sum, value) => sum + Math.abs(value - equilibrium), 0);
    trace.push({ step, p, distance });
    // Check step 0 too. A distance of exactly 0.001 still needs another move.
    if (distance < cutoff) {
      return { magnitude, steps: step, trace };
    }
    // For p(t + 1) = p(t)P, multiply the current row by each column of P.
    p = p.map((_, col) => p.reduce((sum, value, row) => sum + value * matrix[row][col], 0));
  }
  throw new Error("The step limit was reached.");
}

function paperRuns() {
  return crossingChances.map(c => ({
    experiment: "crossing", c, label: "A", ...simulate(c),
  }));
}

function summaryCells(run) {
  return [run.c.toFixed(2), run.magnitude.toFixed(2), run.steps];
}

function drawConvergenceGraph(svg, runs) {
  // Each point pairs one run's eigenvalue magnitude with its stopping step.
  const xTicks = [0.2, 0.4, 0.6, 0.8, 1];
  const yTicks = [0, 100, 200, 300, 350];
  const xMin = 0.15, xMax = 1.035, yMin = -10, yMax = 385;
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
  drawing += text((left + right) / 2, bottom + 52, "Eigenvalue magnitude |λ|", "axis-label");
  drawing += `<g transform="translate(22 ${(top + bottom) / 2}) rotate(-90)">${text(0, 0, "Convergence time (steps)", "axis-label")}</g>`;
  for (const { magnitude, steps } of runs) {
    const cx = x(magnitude);
    const cy = y(steps);
    drawing += `<circle cx="${cx}" cy="${cy}" r="4.5" fill="#175477"><title>${Number(magnitude.toFixed(6))}, ${steps}</title></circle>`;
    drawing += text(cx, cy - 12, steps);
  }
  svg.innerHTML = drawing;
}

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

  drawConvergenceGraph(get("magnitude-graph"), paper);

  // Use the same run for the first two moves and the cutoff example.
  const example = paper.find(run => run.c === exampleChance);
  get("first-move-rows").innerHTML = example.trace.slice(0, 3).map(({ step, p, distance }) =>
    `<tr><td>${step}</td><td>[${p.map(value => value.toFixed(2)).join(", ")}]</td><td>${distance.toFixed(2)}</td></tr>`
  ).join("");
  const before = example.trace.at(-2);
  const after = example.trace.at(-1);
  get("cutoff-details").textContent = `At c = ${exampleChance.toFixed(2)}, step ${before.step} is above 0.001 (${before.distance.toFixed(8)}). Step ${after.step} is the first below it (${after.distance.toFixed(8)}).`;

  get("download-summary").addEventListener("click", () => {
    downloadCsv("four-room-paper-summary.csv", summaryHeaders, tableRows);
  });
  get("download").addEventListener("click", () => {
    const headers = ["experiment", "c", "start", "step", "room_1", "room_2", "room_3", "room_4", "l1_distance"];
    const rows = paper.flatMap(run =>
      run.trace.map(({ step, p, distance }) => [run.experiment, run.c, run.label, step, ...p, distance])
    );
    downloadCsv("four-room-paper-data.csv", headers, rows);
  });
}

if (typeof document !== "undefined") showPage();
