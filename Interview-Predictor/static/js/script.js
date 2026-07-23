/* Panel — Interview Selection Predictor frontend logic */

const FIELD_CONFIG = {
  Academic: [
    { key: "CGPA", label: "CGPA", min: 4, max: 10, step: 0.1, def: 7.5 },
    { key: "Tenth_Percentage", label: "10th Percentage", min: 40, max: 100, step: 1, def: 82 },
    { key: "Twelfth_Percentage", label: "12th Percentage", min: 40, max: 100, step: 1, def: 80 },
  ],
  Technical: [
    { key: "DSA_Score", label: "DSA Score", min: 0, max: 100, step: 1, def: 65 },
    { key: "Programming_Score", label: "Programming Score", min: 0, max: 100, step: 1, def: 68 },
    { key: "Aptitude_Score", label: "Aptitude Score", min: 0, max: 100, step: 1, def: 62 },
    { key: "Communication_Score", label: "Communication Score", min: 0, max: 100, step: 1, def: 65 },
    { key: "Projects_Completed", label: "Projects Completed", min: 0, max: 10, step: 1, def: 3 },
    { key: "Internships_Completed", label: "Internships Completed", min: 0, max: 4, step: 1, def: 1 },
    { key: "Certifications", label: "Certifications", min: 0, max: 8, step: 1, def: 2 },
  ],
  Experience: [
    { key: "Hackathons_Participated", label: "Hackathons Participated", min: 0, max: 10, step: 1, def: 2 },
    { key: "Coding_Contest_Rating", label: "Coding Contest Rating", min: 800, max: 2400, step: 10, def: 1350 },
    { key: "Mock_Interview_Score", label: "Mock Interview Score", min: 0, max: 100, step: 1, def: 64 },
  ],
  "Soft Skills": [
    { key: "Confidence_Level", label: "Confidence Level", min: 0, max: 100, step: 1, def: 63 },
    { key: "Teamwork_Score", label: "Teamwork Score", min: 0, max: 100, step: 1, def: 65 },
    { key: "Leadership_Score", label: "Leadership Score", min: 0, max: 100, step: 1, def: 58 },
  ],
  Optional: [
    { key: "Resume_Score", label: "Resume Score", min: 0, max: 100, step: 1, def: 60 },
    { key: "LinkedIn_Score", label: "LinkedIn Profile Score", min: 0, max: 100, step: 1, def: 55 },
    { key: "GitHub_Score", label: "GitHub Activity Score", min: 0, max: 100, step: 1, def: 55 },
  ],
};

const ALL_FIELDS = Object.values(FIELD_CONFIG).flat();

function buildForm() {
  const container = document.getElementById("form-fields");
  Object.entries(FIELD_CONFIG).forEach(([category, fields]) => {
    const cat = document.createElement("div");
    cat.className = "field-category";
    cat.innerHTML = `<div class="field-category-title">${category}</div>`;
    fields.forEach((f) => {
      const row = document.createElement("div");
      row.className = "field-row";
      row.innerHTML = `
        <label for="range-${f.key}">${f.label}</label>
        <input type="range" id="range-${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.def}">
        <input type="number" id="num-${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.def}">
      `;
      cat.appendChild(row);
    });
    container.appendChild(cat);
  });

  ALL_FIELDS.forEach((f) => {
    const range = document.getElementById(`range-${f.key}`);
    const num = document.getElementById(`num-${f.key}`);
    range.addEventListener("input", () => (num.value = range.value));
    num.addEventListener("input", () => (range.value = num.value));
  });
}

function getProfile() {
  const profile = {};
  ALL_FIELDS.forEach((f) => {
    profile[f.key] = parseFloat(document.getElementById(`num-${f.key}`).value);
  });
  return profile;
}

/* ---------------- Gauge ---------------- */
function drawGauge(percent, color) {
  const canvas = document.getElementById("gauge-canvas");
  const ctx = canvas.getContext("2d");
  const cx = canvas.width / 2, cy = canvas.height / 2, r = 92;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Track
  ctx.beginPath();
  ctx.arc(cx, cy, r, -0.5 * Math.PI, 1.5 * Math.PI);
  ctx.lineWidth = 16;
  ctx.strokeStyle = "#e2ddd0";
  ctx.stroke();

  // Value arc
  const endAngle = -0.5 * Math.PI + (percent / 100) * 2 * Math.PI;
  ctx.beginPath();
  ctx.arc(cx, cy, r, -0.5 * Math.PI, endAngle);
  ctx.lineWidth = 16;
  ctx.strokeStyle = color;
  ctx.lineCap = "round";
  ctx.stroke();
}

/* ---------------- Prediction flow ---------------- */
async function evaluateCandidate(e) {
  e.preventDefault();
  const profile = getProfile();

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profile),
  });
  const data = await res.json();
  if (data.error) { alert(data.error); return; }

  document.getElementById("verdict-empty").classList.add("hidden");
  document.getElementById("verdict-result").classList.remove("hidden");
  document.getElementById("notes-grid").classList.remove("hidden");
  document.getElementById("whatif-block").classList.remove("hidden");
  document.getElementById("compare-block").classList.remove("hidden");

  const selected = data.selected;
  const color = selected ? "#3f5f49" : "#8f3f29";

  drawGauge(data.probability, color);
  document.getElementById("gauge-number").textContent = `${data.probability}%`;
  document.getElementById("gauge-number").style.color = color;

  const stamp = document.getElementById("stamp-mark");
  stamp.classList.remove("rejected");
  if (!selected) stamp.classList.add("rejected");
  // restart animation
  stamp.style.animation = "none";
  void stamp.offsetWidth;
  stamp.style.animation = null;
  document.getElementById("stamp-text").textContent = selected ? "SELECTED" : "NOT SELECTED";

  document.getElementById("model-used").textContent = data.model_used;

  const strengthsList = document.getElementById("strengths-list");
  strengthsList.innerHTML = data.strengths.map((s) => `<li>${s}</li>`).join("");
  const improvementsList = document.getElementById("improvements-list");
  improvementsList.innerHTML = data.improvements.map((s) => `<li>${s}</li>`).join("");

  setupWhatIf(profile);
  await renderCompare(profile);
}

/* ---------------- What-if ---------------- */
function setupWhatIf(profile) {
  const select = document.getElementById("whatif-feature");
  if (!select.dataset.populated) {
    select.innerHTML = ALL_FIELDS.map((f) => `<option value="${f.key}">${f.label}</option>`).join("");
    select.dataset.populated = "1";
    select.addEventListener("change", () => syncWhatIfSlider(profile));
    document.getElementById("whatif-slider").addEventListener("input", () => runWhatIf(profile));
  }
  syncWhatIfSlider(profile);
}

function syncWhatIfSlider(profile) {
  const key = document.getElementById("whatif-feature").value;
  const cfg = ALL_FIELDS.find((f) => f.key === key);
  const slider = document.getElementById("whatif-slider");
  slider.min = cfg.min;
  slider.max = cfg.max;
  slider.step = cfg.step;
  slider.value = profile[key];
  document.getElementById("whatif-value").textContent = profile[key];
  runWhatIf(profile);
}

async function runWhatIf(profile) {
  const key = document.getElementById("whatif-feature").value;
  const slider = document.getElementById("whatif-slider");
  document.getElementById("whatif-value").textContent = slider.value;

  const res = await fetch("/api/whatif", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ profile, feature: key, new_value: parseFloat(slider.value) }),
  });
  const data = await res.json();
  if (data.error) return;

  const deltaClass = data.delta >= 0 ? "whatif-delta-pos" : "whatif-delta-neg";
  const sign = data.delta >= 0 ? "+" : "";
  document.getElementById("whatif-result").innerHTML = `
    ${data.probability_before}% &rarr; ${data.probability_after}%
    <span class="${deltaClass}">(${sign}${data.delta}pp)</span>
  `;
}

/* ---------------- Compare to selected avg ---------------- */
let compareChart;
async function renderCompare(profile) {
  const res = await fetch("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profile),
  });
  const data = await res.json();

  const normalize = (key, val) => {
    const cfg = ALL_FIELDS.find((f) => f.key === key);
    return ((val - cfg.min) / (cfg.max - cfg.min)) * 100;
  };

  const labels = data.map((d) => ALL_FIELDS.find((f) => f.key === d.feature)?.label || d.feature);
  const you = data.map((d) => normalize(d.feature, d.your_value));
  const avg = data.map((d) => normalize(d.feature, d.selected_avg));

  const ctx = document.getElementById("compare-canvas");
  if (compareChart) compareChart.destroy();
  compareChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "You", data: you, backgroundColor: "#c69a4a" },
        { label: "Selected avg.", data: avg, backgroundColor: "#5c8368" },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      scales: { x: { min: 0, max: 100, ticks: { display: false }, grid: { color: "#e2ddd0" } } },
      plugins: { legend: { position: "top", labels: { font: { family: "IBM Plex Mono", size: 11 } } } },
    },
  });
}

/* ---------------- Model Room ---------------- */
async function loadModelRoom() {
  let metrics;
  try {
    const res = await fetch("/api/metrics");
    metrics = await res.json();
  } catch (err) {
    console.error("Could not load /api/metrics:", err);
    return;
  }

  const tbody = document.getElementById("model-table-body");
  tbody.innerHTML = "";
  Object.entries(metrics.results).forEach(([name, r]) => {
    const isBest = name === metrics.best_model;
    const tr = document.createElement("tr");
    if (isBest) tr.className = "best-row";
    tr.innerHTML = `
      <td>${name}${isBest ? '<span class="best-tag">DEPLOYED</span>' : ""}</td>
      <td>${(r.accuracy * 100).toFixed(1)}%</td>
      <td>${(r.precision * 100).toFixed(1)}%</td>
      <td>${(r.recall * 100).toFixed(1)}%</td>
      <td>${(r.f1 * 100).toFixed(1)}%</td>
      <td>${r.roc_auc.toFixed(3)}</td>
    `;
    tbody.appendChild(tr);
  });

  // Confusion matrix for best model (plain HTML — render first, no chart lib needed)
  try {
    const cm = metrics.results[metrics.best_model].confusion_matrix;
    const [[tn, fp], [fn, tp]] = cm;
    const grid = document.getElementById("confusion-grid");
    grid.innerHTML = `
      <div class="confusion-cell tn"><span class="cc-value">${tn}</span><span class="cc-label">True Negative</span></div>
      <div class="confusion-cell fp"><span class="cc-value">${fp}</span><span class="cc-label">False Positive</span></div>
      <div class="confusion-cell fn"><span class="cc-value">${fn}</span><span class="cc-label">False Negative</span></div>
      <div class="confusion-cell tp"><span class="cc-value">${tp}</span><span class="cc-label">True Positive</span></div>
    `;
  } catch (err) {
    console.error("Confusion matrix render failed:", err);
  }

  if (typeof Chart === "undefined") {
    console.error("Chart.js failed to load — ROC curve and feature importance charts will be skipped.");
    document.getElementById("roc-canvas").replaceWith(chartErrorNote());
    document.getElementById("importance-canvas").replaceWith(chartErrorNote());
    return;
  }

  // ROC curves
  try {
    const colors = ["#1c2430", "#5c8368", "#b8563b", "#c69a4a", "#7a6fb0"];
    const rocDatasets = Object.entries(metrics.results).map(([name, r], i) => ({
      label: name,
      data: r.roc_curve.fpr.map((fpr, idx) => ({ x: fpr, y: r.roc_curve.tpr[idx] })),
      borderColor: colors[i % colors.length],
      backgroundColor: "transparent",
      pointRadius: 0,
      borderWidth: 2,
    }));
    rocDatasets.push({
      label: "Chance",
      data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
      borderColor: "#c9c2ae",
      borderDash: [4, 4],
      pointRadius: 0,
      borderWidth: 1,
    });
    new Chart(document.getElementById("roc-canvas"), {
      type: "line",
      data: { datasets: rocDatasets },
      options: {
        responsive: true,
        scales: {
          x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False Positive Rate" } },
          y: { min: 0, max: 1, title: { display: true, text: "True Positive Rate" } },
        },
        plugins: { legend: { position: "bottom", labels: { font: { family: "IBM Plex Mono", size: 10 } } } },
      },
    });
  } catch (err) {
    console.error("ROC chart render failed:", err);
  }

  // Feature importance
  try {
    const imp = metrics.feature_importance;
    new Chart(document.getElementById("importance-canvas"), {
      type: "bar",
      data: {
        labels: imp.map((d) => ALL_FIELDS.find((f) => f.key === d.feature)?.label || d.feature),
        datasets: [{ data: imp.map((d) => d.importance * 100), backgroundColor: "#c69a4a" }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        plugins: { legend: { display: false } },
        scales: { x: { title: { display: true, text: "Relative importance (%)" } } },
      },
    });
  } catch (err) {
    console.error("Feature importance chart render failed:", err);
  }
}

function chartErrorNote() {
  const p = document.createElement("p");
  p.style.cssText = "font-family:'IBM Plex Mono',monospace;font-size:12px;color:#8f3f29;";
  p.textContent = "Chart library failed to load (check your internet connection / ad blocker).";
  return p;
}

document.addEventListener("DOMContentLoaded", () => {
  if (document.getElementById("candidate-form")) {
    buildForm();
    document.getElementById("candidate-form").addEventListener("submit", evaluateCandidate);
  }
  if (document.getElementById("model-table-body")) {
    loadModelRoom();
  }
});
