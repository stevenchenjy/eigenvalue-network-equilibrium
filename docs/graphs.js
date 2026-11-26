const cutoff = 0.001;
const equilibrium = 0.25;
const crossingChances = [0.40, 0.30, 0.20, 0.10, 0.05, 0.02, 0.01];
const starts = {
  A: [1, 0, 0, 0],
  B: [0, 1, 0, 0],
  C: [0.5, 0, 0.5, 0],
  D: [0.25, 0.25, 0.25, 0.25],
};

function simulate(c, start) {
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
  for (let step = 0; step <= 100000; step++) {
    const distance = p.reduce((sum, value) => sum + Math.abs(value - equilibrium), 0);
    trace.push({ step, p, distance });
    if (distance < cutoff) {
      // The changing eigenvalue is 1 − 2c. The other two are zero.
      return { gap: 1 - Math.abs(1 - 2 * c), steps: step, trace };
    }
    // p is a row vector. Each new entry uses one column of the matrix.
    p = p.map((_, col) => p.reduce((sum, value, row) => sum + value * matrix[row][col], 0));
  }
  throw new Error("The step limit was reached.");
}

function paperRuns() {
  return [
    ...crossingChances.map(c => ({ experiment: "crossing", c, label: "A", ...simulate(c, starts.A) })),
    ...Object.entries(starts).map(([label, start]) => ({
      experiment: "start", c: 0.10, label, ...simulate(0.10, start),
    })),
  ];
}

function drawGraph(svg, { xTicks, yTicks, xLabel, yLabel, series }) {
  const left = 66, right = 610, top = 13, bottom = 229;
  const x = value => left + value / xTicks.at(-1) * (right - left);
  const y = value => bottom - value / yTicks.at(-1) * (bottom - top);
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
  for (const { points, color, dash, mark, numbers } of series) {
    const coords = points.map(([a, b]) => `${x(a)},${y(b)}`).join(" ");
    if (points.length > 1 && !numbers) {
      drawing += `<polyline points="${coords}" fill="none" stroke="${color}" stroke-width="2.6" stroke-dasharray="${dash || "none"}"/>`;
    }
    if (mark) {
      for (const [a, b] of points) {
        drawing += `<circle cx="${x(a)}" cy="${y(b)}" r="4.5" fill="${color}"><title>${a}, ${b}</title></circle>`;
        if (numbers) drawing += text(x(a) + 14, y(b) - 9, b);
      }
    }
  }
  svg.innerHTML = drawing;
}

const colors = { A: "#175477", B: "#b34d15", C: "#24754f", D: "#764469" };

function showPage() {
  const get = id => document.getElementById(id);
  const paper = paperRuns();
  const gapRuns = paper.filter(run => run.experiment === "crossing");
  get("gap-rows").innerHTML = gapRuns.map(run =>
    `<tr><td>${run.c.toFixed(2)}</td><td>${run.gap.toFixed(2)}</td><td>${run.steps}</td></tr>`
  ).join("");
  drawGraph(get("gap-graph"), {
    xTicks: [0, 0.2, 0.4, 0.6, 0.8],
    yTicks: [0, 100, 200, 300, 350],
    xLabel: "Spectral gap", yLabel: "Steps",
    series: [{ points: gapRuns.map(run => [run.gap, run.steps]), color: colors.A, mark: true, numbers: true }],
  });

  function showStarts() {
    const c = Number(get("chance").value);
    const show = get("start-view").value;
    const runs = Object.entries(starts).map(([label, start]) => ({ label, ...simulate(c, start) }));
    const shown = runs.filter(run => show === "all" || run.label === show);
    const longest = Math.max(4, ...shown.map(run => run.steps));
    const tick = Math.ceil(longest / 4);
    get("chance-value").value = c.toFixed(2);
    get("start-summary").textContent = `Spectral gap ${runs[0].gap.toFixed(2)} for every start.`;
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
    get("chance").value = "0.10";
    get("start-view").value = "all";
    showStarts();
  });
  get("download").addEventListener("click", () => {
    const rows = ["experiment,c,start,step,room_1,room_2,room_3,room_4,l1_distance"];
    for (const run of paper) {
      for (const { step, p, distance } of run.trace) {
        rows.push([run.experiment, run.c, run.label, step, ...p, distance].join(","));
      }
    }
    const url = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], { type: "text/csv" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "four-room-paper-data.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  showStarts();
}

if (typeof document !== "undefined") showPage();
