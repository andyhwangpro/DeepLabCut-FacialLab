r"""
Local web GUI for facial-parameter classifier analysis.

Run:
    python facial_classifier_gui_app.py

Then open:
    http://127.0.0.1:8765

This app is intentionally framework-free: it uses Python's standard-library
HTTP server plus pandas/scikit-learn/matplotlib. It can preprocess BORIS labels
plus DLC coordinate CSV files into a parameter table, or analyze an existing
parameter CSV with user-selected feature, label, and mouse/group CV columns.
It does not use DLC x/y coordinate columns as model features.
"""

from __future__ import annotations

import argparse
import base64
import cgi
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import warnings
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import stroking_baseline_pleasure_facial_ml as preprocessing_pipe
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC


HOST = "127.0.0.1"
PORT = 8765
OUTPUT_ROOT = Path(
    os.environ.get(
        "FACIAL_CLASSIFIER_OUTPUT_DIR",
        str(Path.home() / "Documents" / "DLC_FacialLab_Classifier_Outputs"),
    )
)
RANDOM_STATE = 42

MODEL_SPECS = {
    "Logistic Regression": lambda: Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),
    "Elastic Net": lambda: Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    penalty="elasticnet",
                    solver="saga",
                    l1_ratio=0.5,
                    class_weight="balanced",
                    max_iter=8000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),
    "Random Forest": lambda: Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=500,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    ),
    "SVM": lambda: Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    probability=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),
}

LEAKAGE_EXACT_COLUMNS = {
    "row_id",
    "mouse_id",
    "video_id",
    "trial_id",
    "group",
    "stage",
    "period",
    "behavior",
    "label",
    "y_label",
    "y_binary",
    "cv_group_mouse",
    "time_bin_start_s",
    "time_bin_end_s",
    "time_from_stroking_onset_s",
    "frame",
    "frame_index",
    "time_s",
}

LEAKAGE_PATTERNS = [
    re.compile(r"(^|_)(x|y)$", re.IGNORECASE),
    re.compile(r"likelihood$", re.IGNORECASE),
    re.compile(r"coordinate", re.IGNORECASE),
    re.compile(r"timestamp|time_bin|start_s|end_s|stop_s", re.IGNORECASE),
]


HTML_PAGE = r"""<!doctype html>
<html lang="zh">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Facial Parameter Classifier GUI</title>
  <style>
    :root {
      --ink: #172033;
      --muted: #64748b;
      --line: #d9e2ec;
      --bg: #f7f9fc;
      --panel: #ffffff;
      --blue: #2878b5;
      --red: #d94e4e;
      --green: #238b45;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      color: var(--ink);
      background: var(--bg);
    }
    header {
      padding: 22px 28px 14px;
      border-bottom: 1px solid var(--line);
      background: white;
    }
    h1 { margin: 0 0 6px; font-size: 26px; }
    .sub { color: var(--muted); font-size: 14px; line-height: 1.45; }
    main {
      display: grid;
      grid-template-columns: minmax(320px, 430px) 1fr;
      gap: 18px;
      padding: 18px;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    h2 { margin: 0 0 12px; font-size: 18px; }
    h3 { margin: 18px 0 8px; font-size: 15px; }
    label { display: block; font-size: 13px; font-weight: 700; margin: 12px 0 5px; }
    select, input[type="file"], input[type="text"], button {
      width: 100%;
      font-size: 14px;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px 9px;
      background: white;
    }
    select[multiple] { min-height: 170px; }
    .hint { color: var(--muted); font-size: 12px; line-height: 1.35; }
    .models label, .checks label {
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 400;
      margin: 7px 0;
    }
    button {
      margin-top: 14px;
      background: var(--blue);
      color: white;
      border: 0;
      font-weight: 700;
      cursor: pointer;
    }
    button:disabled { opacity: 0.55; cursor: wait; }
    .grid { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 12px; }
    .metric-card {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #fbfdff;
    }
    .metric-card .value { font-size: 24px; font-weight: 700; margin-top: 4px; }
    table {
      border-collapse: collapse;
      width: 100%;
      font-size: 13px;
      margin: 8px 0 14px;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      padding: 7px 6px;
      text-align: left;
      vertical-align: top;
    }
    th { background: #f1f5f9; }
    img { max-width: 100%; border: 1px solid var(--line); border-radius: 6px; background: white; }
    .warn {
      border-left: 4px solid #f59e0b;
      background: #fffbeb;
      padding: 10px 12px;
      margin: 10px 0;
      font-size: 13px;
    }
    .ok {
      border-left: 4px solid var(--green);
      background: #f0fdf4;
      padding: 10px 12px;
      margin: 10px 0;
      font-size: 13px;
    }
    .error {
      border-left: 4px solid var(--red);
      background: #fef2f2;
      padding: 10px 12px;
      margin: 10px 0;
      white-space: pre-wrap;
      font-size: 13px;
    }
    .model-block { border-top: 1px solid var(--line); padding-top: 14px; margin-top: 14px; }
    code { background: #eef2f7; padding: 1px 4px; border-radius: 4px; }
    @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>Facial Parameter Classifier GUI</h1>
    <div class="sub">
      Preprocess BORIS + DLC coordinate files into facial parameters, or load an existing
      parameter CSV for mouse/video-level classifier analysis.
    </div>
  </header>

  <main>
    <section>
      <h2>1. Preprocessing</h2>
      <form id="preprocessForm">
        <label>Input folder containing BORIS label file and DLC CSV files</label>
        <input id="preprocessInputDir" name="input_dir" type="text"
               value="" placeholder="Select or enter the folder containing BORIS and DLC files" />
        <div class="hint">Folder should contain the BORIS export and DLC analyze_videos CSV files.</div>

        <label>BORIS label file name</label>
        <input id="preprocessLabelFile" name="label_file" type="text" value="stroking label.xlsx" />

        <label>Feature table to use after preprocessing</label>
        <select id="preprocessFeatureMode" name="feature_mode">
          <option value="baseline_corrected" selected>baseline-corrected parameters</option>
          <option value="raw">raw parameters</option>
        </select>

        <button id="preprocessBtn" type="submit">Run preprocessing</button>
      </form>
      <div id="preprocessStatus" class="hint"></div>

      <h2 style="margin-top:24px">2. Classifier Setup</h2>
      <form id="analysisForm">
        <label>Parameter CSV path</label>
        <input id="csvPath" name="csv_path" type="text"
               value="" placeholder="Select or enter a generated parameter CSV" />
        <button id="loadPathBtn" type="button">Load columns from path</button>

        <label>Or upload parameter CSV</label>
        <input id="csvFile" name="csv_file" type="file" accept=".csv" />
        <div class="hint">Use a parameter table with labels and mouse/video IDs. Raw DLC coordinate tables are handled by preprocessing above.</div>

        <label>Label column</label>
        <select id="labelCol" name="label_col"></select>

        <label>Positive class</label>
        <select id="positiveClass" name="positive_class"></select>
        <div class="hint">The model probability is interpreted as P(positive class).</div>

        <label>Grouped CV column</label>
        <select id="groupCol" name="group_col"></select>
        <div class="hint">Use mouse_id for leave-one-mouse-out CV, or video_id for leave-one-video-out CV.</div>

        <label>Feature columns</label>
        <select id="featureCols" name="feature_cols" multiple></select>
        <div class="hint">Numeric parameter columns are selected by default; metadata, time, x/y, and likelihood columns are excluded.</div>

        <label>Models</label>
        <div class="models">
          <label><input type="checkbox" name="models" value="Logistic Regression" checked /> Logistic Regression</label>
          <label><input type="checkbox" name="models" value="Random Forest" checked /> Random Forest</label>
          <label><input type="checkbox" name="models" value="SVM" /> SVM</label>
          <label><input type="checkbox" name="models" value="Elastic Net" /> Elastic Net</label>
        </div>

        <label>Permutation repeats</label>
        <input id="nPermutations" name="n_permutations" type="text" value="100" />
        <div class="hint">Computes permutation p for CV balanced accuracy. Use 0-100 for preview, 500-1000 for final runs.</div>

        <button id="runBtn" type="submit">Run classifier analysis</button>
      </form>
      <div id="status" class="hint"></div>
    </section>

    <section>
      <h2>3. Results</h2>
      <div id="results">
        <div class="hint">Load a parameter table, choose settings, and run classifier analysis.</div>
      </div>
    </section>
  </main>

<script>
function parseCSVHeader(text) {
  let line = text.split(/\r?\n/).find(x => x.trim().length > 0) || "";
  const out = [];
  let cur = "", inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"' && line[i+1] === '"') { cur += '"'; i++; }
    else if (ch === '"') { inQuotes = !inQuotes; }
    else if (ch === ',' && !inQuotes) { out.push(cur.replace(/^\ufeff/, "")); cur = ""; }
    else { cur += ch; }
  }
  out.push(cur.replace(/^\ufeff/, ""));
  return out;
}

function isLeakageColumn(c) {
  const lower = c.toLowerCase();
  const exact = new Set(["row_id","mouse_id","video_id","trial_id","group","stage","period","behavior","label","y_label","y_binary","cv_group_mouse","time_bin_start_s","time_bin_end_s","time_s","frame","frame_index"]);
  if (exact.has(lower)) return true;
  if (/(^|_)(x|y)$/.test(lower)) return true;
  if (/likelihood$/.test(lower)) return true;
  if (/timestamp|time_bin|start_s|end_s|stop_s|coordinate/.test(lower)) return true;
  return false;
}

function fillSelect(sel, cols, includeBlank=false) {
  sel.innerHTML = "";
  if (includeBlank) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "(none)";
    sel.appendChild(opt);
  }
  cols.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c;
    opt.textContent = c;
    sel.appendChild(opt);
  });
}

function guessColumn(cols, candidates) {
  const lowerMap = new Map(cols.map(c => [c.toLowerCase(), c]));
  for (const x of candidates) {
    if (lowerMap.has(x)) return lowerMap.get(x);
  }
  return cols[0] || "";
}

function populateColumnControls(cols) {
  fillSelect(document.getElementById("labelCol"), cols);
  fillSelect(document.getElementById("groupCol"), cols, true);
  fillSelect(document.getElementById("featureCols"), cols);

  const labelGuess = guessColumn(cols, ["label","behavior","period","stage","y_binary","y_label","group"]);
  document.getElementById("labelCol").value = labelGuess;
  const groupGuess = guessColumn(cols, ["mouse_id","cv_group_mouse","video_id"]);
  document.getElementById("groupCol").value = groupGuess;

  [...document.getElementById("featureCols").options].forEach(opt => {
    opt.selected = !isLeakageColumn(opt.value);
  });
  return labelGuess;
}

async function refreshClasses() {
  const fd = new FormData();
  const file = document.getElementById("csvFile").files[0];
  const path = document.getElementById("csvPath").value;
  if (file) fd.append("csv_file", file);
  if (path) fd.append("csv_path", path);
  fd.append("label_col", document.getElementById("labelCol").value);
  const resp = await fetch("/classes", { method: "POST", body: fd });
  if (resp.ok) {
    const data = await resp.json();
    fillSelect(document.getElementById("positiveClass"), data.classes || []);
    if (data.classes && data.classes.length) {
      const preferred = ["pleasure", "stroking", "music", "CKO", "1"];
      const chosen = preferred.find(x => data.classes.includes(x)) || data.classes[data.classes.length - 1];
      document.getElementById("positiveClass").value = chosen;
    }
  }
}

document.getElementById("csvFile").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const text = await file.slice(0, 65536).text();
  const cols = parseCSVHeader(text);
  populateColumnControls(cols);
  await refreshClasses();
});

document.getElementById("labelCol").addEventListener("change", async () => {
  await refreshClasses();
});

document.getElementById("loadPathBtn").addEventListener("click", async () => {
  const fd = new FormData();
  fd.append("csv_path", document.getElementById("csvPath").value);
  const resp = await fetch("/columns", { method: "POST", body: fd });
  const data = await resp.json();
  if (data.error) {
    renderResults({error: data.error});
    return;
  }
  populateColumnControls(data.columns || []);
  await refreshClasses();
});

document.getElementById("preprocessForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const btn = document.getElementById("preprocessBtn");
  btn.disabled = true;
  document.getElementById("preprocessStatus").textContent = "Preprocessing BORIS + DLC files...";
  const fd = new FormData();
  fd.append("input_dir", document.getElementById("preprocessInputDir").value);
  fd.append("label_file", document.getElementById("preprocessLabelFile").value);
  fd.append("feature_mode", document.getElementById("preprocessFeatureMode").value);
  try {
    const resp = await fetch("/preprocess", { method: "POST", body: fd });
    const data = await resp.json();
    if (data.error) {
      renderResults({error: data.error});
    } else {
      document.getElementById("csvPath").value = data.parameter_csv;
      document.getElementById("preprocessStatus").innerHTML =
        `Preprocessing complete. Parameter CSV: <code>${data.parameter_csv}</code>`;
      populateColumnControls(data.columns || []);
      await refreshClasses();
      renderResults({
        output_dir: data.output_dir,
        warnings: data.warnings || [],
        dataset: {n_samples: data.n_rows, n_features: data.n_parameter_columns, cv_mode: "not run yet"},
        best_model: "not run yet",
        summary: [],
        feature_cols: [],
        models: {}
      });
    }
  } catch (err) {
    renderResults({error: String(err)});
  } finally {
    btn.disabled = false;
    document.getElementById("preprocessStatus").textContent = document.getElementById("preprocessStatus").textContent;
  }
});

function fmt(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "NA";
  if (typeof x === "number") return x.toFixed(3);
  return x;
}

function tableFromRows(rows, columns) {
  let html = "<table><thead><tr>" + columns.map(c => `<th>${c}</th>`).join("") + "</tr></thead><tbody>";
  rows.forEach(r => {
    html += "<tr>" + columns.map(c => `<td>${fmt(r[c])}</td>`).join("") + "</tr>";
  });
  html += "</tbody></table>";
  return html;
}

function renderResults(data) {
  const root = document.getElementById("results");
  if (data.error) {
    root.innerHTML = `<div class="error">${data.error}</div>`;
    return;
  }
  let html = "";
  html += `<div class="ok"><b>Analysis complete.</b><br>Output folder: <code>${data.output_dir}</code></div>`;
  if (data.warnings && data.warnings.length) {
    html += `<div class="warn"><b>Warnings</b><br>${data.warnings.map(w => `- ${w}`).join("<br>")}</div>`;
  }
  html += `<div class="grid">
    <div class="metric-card"><div>Samples</div><div class="value">${data.dataset.n_samples}</div></div>
    <div class="metric-card"><div>Features used</div><div class="value">${data.dataset.n_features}</div></div>
    <div class="metric-card"><div>CV mode</div><div class="value" style="font-size:18px">${data.dataset.cv_mode}</div></div>
    <div class="metric-card"><div>Best model</div><div class="value" style="font-size:18px">${data.best_model}</div></div>
  </div>`;
  html += `<h3>Model performance summary</h3>`;
  html += tableFromRows(data.summary, ["model","accuracy_oof","balanced_accuracy_oof","f1_oof","roc_auc_oof","permutation_p","n_folds"]);
  if (data.performance_plot) {
    html += `<img src="data:image/png;base64,${data.performance_plot}" alt="performance plot" />`;
  }
  html += `<h3>Feature list used</h3><div class="hint">${data.feature_cols.map(x => `<code>${x}</code>`).join(" ")}</div>`;
  Object.entries(data.models).forEach(([name, res]) => {
    html += `<div class="model-block"><h3>${name}</h3>`;
    html += `<p>${res.conclusion}</p>`;
    html += tableFromRows([res.overall], ["accuracy","balanced_accuracy","precision","recall","f1","roc_auc"]);
    if (res.confusion_matrix_plot) {
      html += `<img src="data:image/png;base64,${res.confusion_matrix_plot}" alt="${name} confusion matrix" />`;
    }
    if (res.report) {
      html += `<details><summary>Classification report</summary><pre>${res.report}</pre></details>`;
    }
    if (res.feature_importance && res.feature_importance.length) {
      html += `<h3>Feature importance / sensitivity</h3>`;
      html += tableFromRows(res.feature_importance.slice(0, 12), ["feature","importance","coefficient","direction"]);
      if (res.feature_importance_plot) {
        html += `<img src="data:image/png;base64,${res.feature_importance_plot}" alt="${name} feature importance" />`;
      }
    }
    html += `</div>`;
  });
  root.innerHTML = html;
}

document.getElementById("analysisForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = document.getElementById("csvFile").files[0];
  const path = document.getElementById("csvPath").value;
  if (!file && !path) return;
  const btn = document.getElementById("runBtn");
  btn.disabled = true;
  document.getElementById("status").textContent = "Running...";
  const fd = new FormData();
  if (file) fd.append("csv_file", file);
  if (path) fd.append("csv_path", path);
  fd.append("label_col", document.getElementById("labelCol").value);
  fd.append("positive_class", document.getElementById("positiveClass").value);
  fd.append("group_col", document.getElementById("groupCol").value);
  fd.append("feature_cols", JSON.stringify([...document.getElementById("featureCols").selectedOptions].map(o => o.value)));
  fd.append("models", JSON.stringify([...document.querySelectorAll('input[name="models"]:checked')].map(x => x.value)));
  fd.append("n_permutations", document.getElementById("nPermutations").value);
  try {
    const resp = await fetch("/analyze", { method: "POST", body: fd });
    const data = await resp.json();
    renderResults(data);
  } catch (err) {
    renderResults({error: String(err)});
  } finally {
    btn.disabled = false;
    document.getElementById("status").textContent = "";
  }
});
</script>
</body>
</html>
"""


def safe_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def is_leakage_column(column: str) -> bool:
    lower = str(column).strip().lower()
    if lower in LEAKAGE_EXACT_COLUMNS:
        return True
    return any(pattern.search(lower) for pattern in LEAKAGE_PATTERNS)


def read_uploaded_csv(file_item) -> pd.DataFrame:
    data = file_item.file.read()
    if not data:
        raise ValueError("Uploaded CSV is empty.")
    return pd.read_csv(io.BytesIO(data), low_memory=False)


def read_csv_path(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"CSV path does not exist: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV file path, got: {path}")
    return pd.read_csv(path, low_memory=False)


def read_dataframe_from_form(form: cgi.FieldStorage) -> pd.DataFrame:
    if "csv_file" in form and getattr(form["csv_file"], "filename", ""):
        return read_uploaded_csv(form["csv_file"])
    csv_path = field_value(form, "csv_path", "").strip()
    if csv_path:
        return read_csv_path(csv_path)
    raise ValueError("Provide a parameter CSV path or upload a parameter CSV file.")


def field_value(form: cgi.FieldStorage, name: str, default: str = "") -> str:
    item = form[name] if name in form else None
    if item is None:
        return default
    if isinstance(item, list):
        item = item[0]
    return str(item.value) if item.value is not None else default


def json_field(form: cgi.FieldStorage, name: str, default):
    raw = field_value(form, name, "")
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def encode_labels(y_raw: pd.Series, positive_class: str) -> tuple[np.ndarray, dict[int, str]]:
    y_text = y_raw.astype(str).str.strip()
    if y_text.nunique(dropna=True) != 2:
        raise ValueError(
            f"Classifier GUI currently expects exactly two classes; found {y_text.nunique()}."
        )
    classes = list(pd.unique(y_text.dropna()))
    if positive_class not in classes:
        positive_class = classes[-1]
    negative = [c for c in classes if c != positive_class][0]
    y = (y_text == positive_class).astype(int).to_numpy()
    return y, {0: negative, 1: positive_class}


def choose_cv(y: np.ndarray, groups: np.ndarray | None):
    if groups is not None and len(pd.unique(groups)) >= 2:
        return "LeaveOneGroupOut", LeaveOneGroupOut().split(np.zeros_like(y), y, groups)
    class_counts = np.bincount(y.astype(int), minlength=2)
    min_class = int(class_counts.min())
    if min_class < 2:
        raise ValueError("Need at least two samples per class for stratified CV without groups.")
    n_splits = min(5, min_class)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return f"StratifiedKFold({n_splits})", splitter.split(np.zeros_like(y), y)


def positive_scores(model: Pipeline, x_test: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_test)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x_test)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(x_test).astype(float)


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None) -> dict[str, float | None]:
    has_both_classes = len(np.unique(y_true)) == 2
    out = {
        "accuracy": safe_float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": safe_float(balanced_accuracy_score(y_true, y_pred))
        if has_both_classes
        else None,
        "precision": safe_float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": safe_float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": safe_float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
    }
    if y_score is not None and has_both_classes:
        try:
            out["roc_auc"] = safe_float(roc_auc_score(y_true, y_score))
        except ValueError:
            out["roc_auc"] = None
    return out


def mean_std(values: list[float | None]) -> tuple[float | None, float | None]:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return None, None
    if len(arr) == 1:
        return safe_float(arr[0]), 0.0
    return safe_float(np.mean(arr)), safe_float(np.std(arr, ddof=1))


def plot_confusion(cm: np.ndarray, labels: dict[int, str], title: str) -> str:
    fig, ax = plt.subplots(figsize=(3.7, 3.3))
    row_totals = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(
        cm,
        row_totals,
        out=np.zeros_like(cm, dtype=float),
        where=row_totals > 0,
    )
    im = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1], [labels[0], labels[1]], rotation=25, ha="right")
    ax.set_yticks([0, 1], [labels[0], labels[1]])
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}\n{normalized[i, j] * 100:.1f}%",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if normalized[i, j] > 0.55 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_performance(summary: list[dict[str, object]]) -> str:
    models = [row["model"] for row in summary]
    bal = [row["balanced_accuracy_mean"] or 0 for row in summary]
    f1 = [row["f1_mean"] or 0 for row in summary]
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(5, len(models) * 1.5), 3.4))
    ax.bar(x - width / 2, bal, width, label="balanced accuracy", color="#2878B5")
    ax.bar(x + width / 2, f1, width, label="F1-score", color="#D94E4E")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, models, rotation=25, ha="right")
    ax.set_ylabel("score")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str) -> str:
    top = importance_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.6, max(3.0, 0.28 * len(top) + 1.0)))
    values = pd.to_numeric(top["importance"], errors="coerce").fillna(0.0)
    ax.barh(top["feature"], values, color="#2878B5")
    ax.set_xlabel("importance")
    ax.set_title(f"{model_name} feature importance", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_feature_sensitivity(sensitivity_df: pd.DataFrame, model_name: str) -> str:
    """Plot held-out feature permutation sensitivity (not in-sample importance)."""
    if sensitivity_df.empty:
        return ""
    top = sensitivity_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.8, max(3.2, 0.30 * len(top) + 1.1)))
    values = pd.to_numeric(top["sensitivity_mean"], errors="coerce").fillna(0.0)
    errors = pd.to_numeric(top["sensitivity_std"], errors="coerce").fillna(0.0)
    ax.barh(
        top["feature"], values, xerr=errors, color="#2878B5", alpha=0.9,
        error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#4b5563"},
    )
    ax.axvline(0, color="#4b5563", linewidth=0.8)
    ax.set_xlabel("drop in held-out balanced accuracy")
    ax.set_title(f"{model_name}: LOMO feature sensitivity", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig_to_base64(fig)


def plot_permutation_null(
    null_scores: np.ndarray,
    observed_score: float | None,
    model_name: str,
    permutation_p: float | None,
    permutation_metadata: dict[str, object] | None = None,
) -> str:
    arr = np.asarray(null_scores, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0 or observed_score is None or not np.isfinite(observed_score):
        return ""
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.hist(
        arr,
        bins=min(30, max(8, int(np.sqrt(len(arr))))),
        color="#9ecae1",
        edgecolor="white",
        label="permuted scores",
    )
    ax.axvline(
        float(observed_score),
        color="#d62728",
        linewidth=2.6,
        label=f"true score = {observed_score:.3f}",
    )
    metadata = permutation_metadata or {}
    p_text = "permutation p = n/a"
    if permutation_p is not None and np.isfinite(permutation_p):
        if bool(metadata.get("exact")):
            p_text = f"exact permutation p = {permutation_p:.6g}"
        elif permutation_p < 0.001:
            p_text = "permutation p < 0.001"
        elif permutation_p < 0.01:
            p_text = "permutation p < 0.01"
        else:
            p_text = f"permutation p = {permutation_p:.4g}"
    method = str(metadata.get("method", "label permutation"))
    ax.set_title(f"{model_name}: {method}", fontsize=10)
    ax.set_xlabel("Permuted balanced accuracy")
    ax.set_ylabel("Count")
    ax.text(
        0.02,
        0.96,
        p_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc"},
    )
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig_to_base64(fig)


def fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def model_conclusion(
    name: str,
    metrics: dict[str, float | None],
    cv_mode: str,
    positive_label: str,
    permutation_p: float | None,
    top_features: list[str] | None = None,
) -> str:
    bal = metrics.get("balanced_accuracy")
    auc = metrics.get("roc_auc")
    if bal is None:
        strength = "could not be summarized reliably"
    elif bal < 0.56:
        strength = "performed close to chance level"
    elif bal < 0.70:
        strength = "showed moderate separability"
    else:
        strength = "showed strong separability"
    auc_text = "ROC-AUC was not available for this validation split."
    if auc is not None:
        auc_text = f"ROC-AUC = {auc:.3f}."
    p_text = "Permutation p-value was not computed."
    if permutation_p is not None:
        if permutation_p < 0.001:
            p_text = "Permutation p < 0.001."
        elif permutation_p < 0.01:
            p_text = "Permutation p < 0.01."
        else:
            p_text = f"Permutation p = {permutation_p:.3f}."
    feature_text = ""
    if top_features:
        feature_text = " The strongest contributing features were: " + ", ".join(top_features[:5]) + "."
    return (
        f"{name} {strength} under {cv_mode}. The predicted probability is interpreted as "
        f"P({positive_label}) for the selected label column. {auc_text} {p_text}{feature_text} Results describe "
        "classifiability of the selected facial-parameter pattern, not a direct readout of "
        "pleasure or emotion."
    )


def permute_labels(
    y: np.ndarray,
    groups: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return one structure-preserving label permutation.

    For paired baseline/response data, every window from a selected mouse is
    inverted together.  This preserves contiguous time blocks and within-mouse
    autocorrelation instead of scattering labels across individual windows.
    """
    y_perm = y.copy()
    if groups is None:
        rng.shuffle(y_perm)
        return y_perm
    unique_groups = pd.unique(groups)
    group_classes = [np.unique(y[groups == group]) for group in unique_groups]
    if all(len(classes) == 1 for classes in group_classes):
        group_labels = np.array([classes[0] for classes in group_classes], dtype=int)
        shuffled = group_labels.copy()
        rng.shuffle(shuffled)
        mapping = dict(zip(unique_groups, shuffled))
        return np.array([mapping[group] for group in groups], dtype=int)
    for group in unique_groups:
        idx = np.where(groups == group)[0]
        classes = np.unique(y_perm[idx])
        if np.array_equal(classes, np.array([0, 1])) and bool(rng.integers(0, 2)):
            y_perm[idx] = 1 - y_perm[idx]
    return y_perm


def build_permutation_label_sets(
    y: np.ndarray,
    groups: np.ndarray | None,
    n_permutations: int,
    rng: np.random.Generator,
    exact_limit: int = 1024,
) -> tuple[list[np.ndarray], dict[str, object]]:
    """Build exact or Monte-Carlo label sets without breaking time blocks."""
    requested = max(0, int(n_permutations))
    if requested <= 0:
        return [], {
            "method": "not run",
            "unit": "none",
            "preserves_time_blocks": True,
            "exact": False,
            "n_requested": requested,
            "n_evaluated": 0,
            "n_groups": 0,
            "total_possible": 0,
        }

    if groups is not None:
        unique_groups = list(pd.unique(groups))
        group_classes = [np.unique(y[groups == group]) for group in unique_groups]
        paired_binary = all(
            np.array_equal(classes, np.array([0, 1])) for classes in group_classes
        )
        if paired_binary:
            n_groups = len(unique_groups)
            total_possible = 2**n_groups
            exact = total_possible <= max(2, int(exact_limit))
            if exact:
                swap_patterns = product((0, 1), repeat=n_groups)
            else:
                target = min(requested, total_possible)
                patterns: set[tuple[int, ...]] = set()
                while len(patterns) < target:
                    patterns.add(
                        tuple(
                            int(value)
                            for value in rng.integers(0, 2, size=n_groups)
                        )
                    )
                swap_patterns = iter(sorted(patterns))

            label_sets: list[np.ndarray] = []
            group_indices = [
                np.flatnonzero(groups == group) for group in unique_groups
            ]
            for pattern in swap_patterns:
                permuted = y.copy()
                for should_swap, indices in zip(pattern, group_indices):
                    if should_swap:
                        permuted[indices] = 1 - permuted[indices]
                label_sets.append(permuted)
            return label_sets, {
                "method": (
                    "exact mouse-block state-swap permutation"
                    if exact
                    else "Monte-Carlo mouse-block state-swap permutation"
                ),
                "unit": "group",
                "preserves_time_blocks": True,
                "exact": exact,
                "n_requested": requested,
                "n_evaluated": len(label_sets),
                "n_groups": n_groups,
                "total_possible": total_possible,
            }

    label_sets = [permute_labels(y, groups, rng) for _ in range(requested)]
    return label_sets, {
        "method": (
            "group-label permutation"
            if groups is not None
            else "global label permutation"
        ),
        "unit": "group" if groups is not None else "window",
        "preserves_time_blocks": groups is not None,
        "exact": False,
        "n_requested": requested,
        "n_evaluated": len(label_sets),
        "n_groups": int(len(pd.unique(groups))) if groups is not None else 0,
        "total_possible": None,
    }


def prepare_grouped_permutation_folds(
    model_name: str,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> list[dict[str, object]]:
    """Fit label-independent fold preprocessing once and reuse it."""
    _, split_iter = choose_cv(y, groups)
    prepared: list[dict[str, object]] = []
    for train_idx, test_idx in split_iter:
        pipeline = MODEL_SPECS[model_name]()
        transformer_steps = [
            (name, clone(step)) for name, step in pipeline.steps[:-1]
        ]
        if transformer_steps:
            transformer = Pipeline(transformer_steps)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                x_train = transformer.fit_transform(x[train_idx])
                x_test = transformer.transform(x[test_idx])
        else:
            x_train = x[train_idx]
            x_test = x[test_idx]
        estimator = clone(pipeline.steps[-1][1])
        # Probability calibration does not affect SVC class predictions but
        # makes every permutation fit several times slower.
        if isinstance(estimator, SVC):
            estimator.set_params(probability=False)
        if isinstance(estimator, RandomForestClassifier):
            # The outer permutation batch already runs in parallel. Avoid
            # nested all-core forests that oversubscribe the workstation.
            estimator.set_params(n_jobs=1)
        prepared.append(
            {
                "train_idx": train_idx,
                "test_idx": test_idx,
                "x_train": x_train,
                "x_test": x_test,
                "estimator": estimator,
            }
        )
    return prepared


def prepared_fold_balanced_accuracy(
    y_perm: np.ndarray,
    prepared_folds: list[dict[str, object]],
) -> float | None:
    true_parts: list[np.ndarray] = []
    pred_parts: list[np.ndarray] = []
    for fold in prepared_folds:
        train_idx = np.asarray(fold["train_idx"], dtype=int)
        test_idx = np.asarray(fold["test_idx"], dtype=int)
        if len(np.unique(y_perm[train_idx])) < 2:
            continue
        estimator = clone(fold["estimator"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(fold["x_train"], y_perm[train_idx])
            prediction = estimator.predict(fold["x_test"])
        true_parts.append(y_perm[test_idx])
        pred_parts.append(np.asarray(prediction, dtype=int))
    if not true_parts:
        return None
    y_true_all = np.concatenate(true_parts)
    y_pred_all = np.concatenate(pred_parts)
    if len(np.unique(y_true_all)) < 2:
        return None
    return safe_float(balanced_accuracy_score(y_true_all, y_pred_all))


def cross_validated_balanced_accuracy(
    model_name: str,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
) -> float | None:
    cv_mode, split_iter = choose_cv(y, groups)
    pred_rows = []
    for train_idx, test_idx in split_iter:
        if len(np.unique(y[train_idx])) < 2:
            continue
        model = MODEL_SPECS[model_name]()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x[train_idx], y[train_idx])
            y_pred = model.predict(x[test_idx])
        for local_i, row_i in enumerate(test_idx):
            pred_rows.append((int(y[row_i]), int(y_pred[local_i])))
    if not pred_rows:
        return None
    y_true_all = np.array([row[0] for row in pred_rows], dtype=int)
    y_pred_all = np.array([row[1] for row in pred_rows], dtype=int)
    if len(np.unique(y_true_all)) < 2:
        return None
    return safe_float(balanced_accuracy_score(y_true_all, y_pred_all))


def run_permutation_test(
    model_name: str,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    observed_score: float | None,
    n_permutations: int,
    progress_callback: Callable[[float, str], None] | None = None,
    progress_start: float = 0.0,
    progress_end: float = 1.0,
) -> tuple[float | None, np.ndarray, dict[str, object]]:
    if observed_score is None or n_permutations <= 0:
        return None, np.array([], dtype=float), {
            "method": "not run",
            "unit": "none",
            "preserves_time_blocks": True,
            "exact": False,
            "n_requested": int(n_permutations),
            "n_evaluated": 0,
            "n_groups": int(len(pd.unique(groups))) if groups is not None else 0,
            "total_possible": 0,
        }
    rng = np.random.default_rng(RANDOM_STATE)
    label_sets, metadata = build_permutation_label_sets(
        y,
        groups,
        n_permutations,
        rng,
    )
    null_scores = []
    prepared_folds = (
        prepare_grouped_permutation_folds(model_name, x, y, groups)
        if groups is not None
        else None
    )
    max_workers = min(
        max(1, int(os.environ.get("FACIAL_PERMUTATION_JOBS", "4"))),
        max(1, os.cpu_count() or 1),
    )
    batch_size = max(1, max_workers * 2)
    for batch_start in range(0, len(label_sets), batch_size):
        batch = label_sets[batch_start : batch_start + batch_size]
        if prepared_folds is not None:
            scores = joblib.Parallel(n_jobs=max_workers, prefer="threads")(
                joblib.delayed(prepared_fold_balanced_accuracy)(
                    y_perm,
                    prepared_folds,
                )
                for y_perm in batch
            )
        else:
            scores = [
                cross_validated_balanced_accuracy(model_name, x, y_perm, groups)
                for y_perm in batch
            ]
        null_scores.extend(
            score for score in scores if score is not None and np.isfinite(score)
        )
        if progress_callback:
            completed = min(batch_start + len(batch), len(label_sets))
            frac = completed / max(len(label_sets), 1)
            progress = progress_start + frac * (progress_end - progress_start)
            progress_callback(
                progress,
                f"{model_name}: mouse-block permutation {completed}/{len(label_sets)}",
            )
    if not null_scores:
        metadata["n_evaluated"] = 0
        return None, np.array([], dtype=float), metadata
    null = np.asarray(null_scores, dtype=float)
    metadata["n_evaluated"] = int(len(null))
    exceedances = int(np.sum(null >= observed_score))
    if bool(metadata.get("exact")):
        p_value = exceedances / len(null)
    else:
        p_value = (exceedances + 1.0) / (len(null) + 1.0)
    return safe_float(p_value), null, metadata


def compute_feature_importance(
    final_model: Pipeline,
    model_name: str,
    x: np.ndarray,
    y: np.ndarray,
    feature_cols: list[str],
) -> pd.DataFrame:
    estimator = final_model.named_steps.get("model")
    if estimator is None:
        return pd.DataFrame()
    if hasattr(estimator, "coef_"):
        coef = np.ravel(estimator.coef_)
        out = pd.DataFrame(
            {
                "feature": feature_cols,
                "coefficient": coef,
                "importance": np.abs(coef),
            }
        )
        out["direction"] = np.where(out["coefficient"] > 0, "positive class", "negative class")
    elif hasattr(estimator, "feature_importances_"):
        out = pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": np.ravel(estimator.feature_importances_),
                "coefficient": np.nan,
                "direction": "",
            }
        )
    else:
        try:
            result = permutation_importance(
                final_model,
                x,
                y,
                scoring="balanced_accuracy",
                n_repeats=5,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
            out = pd.DataFrame(
                {
                    "feature": feature_cols,
                    "importance": result.importances_mean,
                    "coefficient": np.nan,
                    "direction": "permutation sensitivity",
                }
            )
            out["importance"] = out["importance"].clip(lower=0)
        except Exception:
            return pd.DataFrame()
    out = out.sort_values("importance", ascending=False).reset_index(drop=True)
    return out


def assess_overfitting(
    model_name: str,
    apparent: dict[str, float | None],
    oof: dict[str, float | None],
    fold_df: pd.DataFrame,
) -> dict[str, object]:
    """Flag generalization risk from apparent-training versus grouped OOF performance."""
    train_bal = apparent.get("balanced_accuracy")
    oof_bal = oof.get("balanced_accuracy")
    train_auc = apparent.get("roc_auc")
    oof_auc = oof.get("roc_auc")
    bal_gap = (
        float(train_bal - oof_bal)
        if train_bal is not None and oof_bal is not None
        else None
    )
    auc_gap = (
        float(train_auc - oof_auc)
        if train_auc is not None and oof_auc is not None
        else None
    )
    fold_bal = pd.to_numeric(fold_df.get("balanced_accuracy"), errors="coerce").dropna()
    fold_std = float(fold_bal.std(ddof=1)) if len(fold_bal) > 1 else 0.0
    fold_min = float(fold_bal.min()) if len(fold_bal) else None
    largest_gap = max([gap for gap in [bal_gap, auc_gap] if gap is not None], default=0.0)

    if largest_gap >= 0.15 or (
        train_bal is not None and train_bal >= 0.95 and oof_bal is not None and oof_bal < 0.80
    ):
        risk = "high"
        label = "High overfitting risk"
    elif largest_gap >= 0.08 or fold_std >= 0.15 or (fold_min is not None and fold_min < 0.55):
        risk = "moderate"
        label = "Moderate overfitting/generalization risk"
    else:
        risk = "low"
        label = "No strong overfitting signal"
    reasons = []
    if bal_gap is not None:
        reasons.append(f"training-OOF balanced-accuracy gap = {bal_gap:.3f}")
    if auc_gap is not None:
        reasons.append(f"training-OOF ROC-AUC gap = {auc_gap:.3f}")
    reasons.append(f"mouse-fold balanced-accuracy SD = {fold_std:.3f}")
    if fold_min is not None:
        reasons.append(f"worst held-out mouse balanced accuracy = {fold_min:.3f}")
    return {
        "model": model_name,
        "risk": risk,
        "assessment": label,
        "training_balanced_accuracy": train_bal,
        "oof_balanced_accuracy": oof_bal,
        "balanced_accuracy_gap": bal_gap,
        "training_roc_auc": train_auc,
        "oof_roc_auc": oof_auc,
        "roc_auc_gap": auc_gap,
        "fold_balanced_accuracy_std": fold_std,
        "worst_fold_balanced_accuracy": fold_min,
        "reason": "; ".join(reasons),
        "note": (
            "Permutation tests label separability under a shuffled-label null; "
            "they do not diagnose overfitting. With few mice, this risk label is descriptive."
        ),
    }


def plot_overfitting_diagnostic(diagnostic: dict[str, object], model_name: str) -> str:
    metrics = ["Balanced accuracy", "ROC-AUC"]
    training = [
        diagnostic.get("training_balanced_accuracy"),
        diagnostic.get("training_roc_auc"),
    ]
    oof = [diagnostic.get("oof_balanced_accuracy"), diagnostic.get("oof_roc_auc")]
    training_values = [0 if value is None else float(value) for value in training]
    oof_values = [0 if value is None else float(value) for value in oof]
    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ax.bar(x - width / 2, training_values, width, color="#94a3b8", label="apparent training")
    ax.bar(x + width / 2, oof_values, width, color="#2563eb", label="LOMO OOF")
    ax.set_ylim(0, 1.06)
    ax.set_xticks(x, metrics)
    ax.set_ylabel("Score")
    ax.set_title(f"{model_name}: overfitting diagnostic ({diagnostic['risk']} risk)")
    for index, (train_value, oof_value) in enumerate(zip(training, oof)):
        if train_value is not None and oof_value is not None:
            ax.text(index, max(float(train_value), float(oof_value)) + 0.025, f"gap={float(train_value)-float(oof_value):.3f}", ha="center", fontsize=8)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig_to_base64(fig)


def evaluate_model(
    model_name: str,
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None,
    labels: dict[int, str],
    feature_cols: list[str],
    n_permutations: int,
    progress_callback: Callable[[float, str], None] | None = None,
    progress_start: float = 0.0,
    progress_end: float = 1.0,
) -> tuple[dict[str, object], pd.DataFrame, Pipeline]:
    def emit(local_fraction: float, message: str) -> None:
        if progress_callback is None:
            return
        progress = progress_start + local_fraction * (progress_end - progress_start)
        progress_callback(progress, message)

    emit(0.01, f"{model_name}: preparing cross-validation")
    cv_mode, split_iter = choose_cv(y, groups)
    splits = list(split_iter)
    fold_rows = []
    pred_rows = []
    sensitivity_rows = []
    for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
        emit(0.05 + 0.35 * (fold_idx - 1) / max(len(splits), 1), f"{model_name}: CV fold {fold_idx}/{len(splits)}")
        if len(np.unique(y[train_idx])) < 2:
            continue
        model = MODEL_SPECS[model_name]()
        model.fit(x[train_idx], y[train_idx])
        y_train_pred = model.predict(x[train_idx])
        try:
            y_train_score = positive_scores(model, x[train_idx])
        except Exception:
            y_train_score = None
        train_metrics = metric_dict(y[train_idx], y_train_pred, y_train_score)
        y_pred = model.predict(x[test_idx])
        try:
            y_score = positive_scores(model, x[test_idx])
        except Exception:
            y_score = None
        fold_metrics = metric_dict(y[test_idx], y_pred, y_score)
        fold_metrics["fold"] = fold_idx
        fold_metrics["n_train"] = int(len(train_idx))
        fold_metrics["n_test"] = int(len(test_idx))
        for metric_name, metric_value in train_metrics.items():
            fold_metrics[f"train_{metric_name}"] = metric_value
        if groups is not None:
            fold_metrics["test_group"] = ",".join(map(str, pd.unique(groups[test_idx])))
        fold_rows.append(fold_metrics)
        # Permute one feature only in the held-out mouse.  This measures the
        # loss of cross-mouse performance and avoids reporting training-set
        # importance as if it were generalization evidence.
        baseline_fold_bal = fold_metrics.get("balanced_accuracy")
        if baseline_fold_bal is not None:
            rng = np.random.default_rng(RANDOM_STATE + fold_idx)
            for feature_idx, feature_name in enumerate(feature_cols):
                held_out_values = x[test_idx, feature_idx]
                finite_values = held_out_values[np.isfinite(held_out_values)]
                if len(finite_values) < 2 or len(np.unique(finite_values)) < 2:
                    continue
                for repeat in range(5):
                    x_permuted = x[test_idx].copy()
                    x_permuted[:, feature_idx] = rng.permutation(x_permuted[:, feature_idx])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        permuted_pred = model.predict(x_permuted)
                    permuted_bal = balanced_accuracy_score(y[test_idx], permuted_pred)
                    sensitivity_rows.append(
                        {
                            "fold": fold_idx,
                            "test_group": ",".join(map(str, pd.unique(groups[test_idx]))) if groups is not None else str(fold_idx),
                            "feature": feature_name,
                            "repeat": repeat + 1,
                            "baseline_balanced_accuracy": float(baseline_fold_bal),
                            "permuted_balanced_accuracy": float(permuted_bal),
                            "sensitivity_drop": float(baseline_fold_bal - permuted_bal),
                        }
                    )
        for local_i, row_i in enumerate(test_idx):
            pred_rows.append(
                {
                    "row_index": int(row_i),
                    "model": model_name,
                    "true_binary": int(y[row_i]),
                    "true_label": labels[int(y[row_i])],
                    "pred_binary": int(y_pred[local_i]),
                    "pred_label": labels[int(y_pred[local_i])],
                    "pred_probability_positive": safe_float(y_score[local_i])
                    if y_score is not None
                    else None,
                    "cv_group": str(groups[row_i]) if groups is not None else "",
                }
            )
    if not pred_rows:
        raise ValueError(f"{model_name}: no valid CV folds were available.")
    pred_df = pd.DataFrame(pred_rows).sort_values("row_index")
    y_true_all = pred_df["true_binary"].to_numpy(dtype=int)
    y_pred_all = pred_df["pred_binary"].to_numpy(dtype=int)
    y_score_all = (
        pred_df["pred_probability_positive"].to_numpy(dtype=float)
        if pred_df["pred_probability_positive"].notna().any()
        else None
    )
    overall = metric_dict(y_true_all, y_pred_all, y_score_all)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
    fold_df = pd.DataFrame(fold_rows)
    sensitivity_raw_df = pd.DataFrame(sensitivity_rows)
    if sensitivity_raw_df.empty:
        sensitivity_df = pd.DataFrame()
    else:
        sensitivity_df = (
            sensitivity_raw_df.groupby("feature", as_index=False)
            .agg(
                sensitivity_mean=("sensitivity_drop", "mean"),
                sensitivity_std=("sensitivity_drop", "std"),
                n_folds=("fold", "nunique"),
                n_permutations=("sensitivity_drop", "size"),
            )
            .fillna({"sensitivity_std": 0.0})
            .sort_values("sensitivity_mean", ascending=False)
            .reset_index(drop=True)
        )

    summary = {"model": model_name, "cv_mode": cv_mode, "n_folds": int(len(fold_df))}
    for metric in ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]:
        mean_val, std_val = mean_std(fold_df[metric].tolist() if metric in fold_df else [])
        summary[f"{metric}_mean"] = mean_val
        summary[f"{metric}_std"] = std_val
        summary[f"{metric}_oof"] = overall.get(metric)
    emit(0.45, f"{model_name}: fitting final model")
    final_model = MODEL_SPECS[model_name]()
    final_model.fit(x, y)
    apparent_pred = final_model.predict(x)
    try:
        apparent_score = positive_scores(final_model, x)
    except Exception:
        apparent_score = None
    apparent_metrics = metric_dict(y, apparent_pred, apparent_score)
    overfitting = assess_overfitting(model_name, apparent_metrics, overall, fold_df)
    summary["training_balanced_accuracy"] = apparent_metrics.get("balanced_accuracy")
    summary["balanced_accuracy_gap"] = overfitting.get("balanced_accuracy_gap")
    summary["training_roc_auc"] = apparent_metrics.get("roc_auc")
    summary["roc_auc_gap"] = overfitting.get("roc_auc_gap")
    summary["overfitting_risk"] = overfitting.get("risk")
    emit(0.55, f"{model_name}: running permutation test")
    observed_balanced_accuracy = overall.get("balanced_accuracy")
    permutation_p, null_scores, permutation_metadata = run_permutation_test(
        model_name=model_name,
        x=x,
        y=y,
        groups=groups,
        observed_score=observed_balanced_accuracy,
        n_permutations=n_permutations,
        progress_callback=progress_callback,
        progress_start=progress_start + 0.55 * (progress_end - progress_start),
        progress_end=progress_start + 0.88 * (progress_end - progress_start),
    )
    summary["permutation_p"] = permutation_p
    summary["permutation_method"] = permutation_metadata.get("method")
    summary["permutation_n_evaluated"] = permutation_metadata.get("n_evaluated")
    summary["permutation_exact"] = permutation_metadata.get("exact")
    emit(0.90, f"{model_name}: computing feature importance")
    importance_df = compute_feature_importance(final_model, model_name, x, y, feature_cols)
    top_features = importance_df["feature"].head(5).tolist() if not importance_df.empty else []
    detail = {
        "summary": summary,
        "overall": overall,
        "apparent_training_metrics": apparent_metrics,
        "overfitting_diagnostic": overfitting,
        "overfitting_plot": plot_overfitting_diagnostic(overfitting, model_name),
        "fold_metrics": fold_df,
        "predictions": pred_df,
        "confusion_matrix": cm,
        "confusion_matrix_plot": plot_confusion(cm, labels, f"{model_name} confusion matrix"),
        "permutation_null_scores": null_scores,
        "permutation_metadata": permutation_metadata,
        "permutation_plot": plot_permutation_null(
            null_scores,
            observed_balanced_accuracy,
            model_name,
            permutation_p,
            permutation_metadata,
        ),
        "feature_importance": importance_df,
        "feature_importance_plot": plot_feature_importance(importance_df, model_name)
        if not importance_df.empty
        else "",
        "feature_sensitivity": sensitivity_df,
        "feature_sensitivity_raw": sensitivity_raw_df,
        "feature_sensitivity_plot": plot_feature_sensitivity(sensitivity_df, model_name),
        "report": classification_report(
            y_true_all,
            y_pred_all,
            target_names=[labels[0], labels[1]],
            zero_division=0,
        ),
        "conclusion": model_conclusion(
            model_name,
            overall,
            cv_mode,
            labels[1],
            permutation_p,
            top_features,
        ),
    }
    emit(1.0, f"{model_name}: complete")
    return detail, pred_df, final_model


def analyze_dataframe(
    df: pd.DataFrame,
    label_col: str,
    positive_class: str,
    group_col: str,
    feature_cols: list[str],
    model_names: list[str],
    n_permutations: int,
    output_root: Path | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> dict[str, object]:
    warnings: list[str] = []
    if progress_callback:
        progress_callback(1.0, "Validating input table")
    if label_col not in df.columns:
        raise ValueError(f"Label column not found: {label_col}")
    if not model_names:
        raise ValueError("Select at least one model.")

    cleaned_features = []
    dropped = []
    for col in feature_cols:
        if col not in df.columns:
            dropped.append(f"{col} (missing)")
            continue
        if col == label_col or col == group_col or is_leakage_column(col):
            dropped.append(col)
            continue
        if not pd.api.types.is_numeric_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() == 0:
                dropped.append(f"{col} (non-numeric)")
                continue
            df[col] = converted
        cleaned_features.append(col)
    cleaned_features = list(dict.fromkeys(cleaned_features))
    if not cleaned_features:
        raise ValueError("No usable numeric feature columns were selected.")
    if dropped:
        warnings.append(
            "Dropped leakage/missing/non-numeric columns from features: " + ", ".join(dropped[:25])
        )

    work = df[[label_col] + ([group_col] if group_col else []) + cleaned_features].copy()
    work = work.dropna(subset=[label_col])
    y, label_map = encode_labels(work[label_col], positive_class)
    x = work[cleaned_features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    groups = work[group_col].astype(str).to_numpy() if group_col else None
    if len(np.unique(y)) != 2:
        raise ValueError("Need both classes after dropping missing labels.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (output_root or OUTPUT_ROOT) / f"classifier_gui_run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    summary_rows = []
    model_payload = {}
    valid_model_names = [name for name in model_names if name in MODEL_SPECS]
    if not valid_model_names:
        raise ValueError("No selected model could be evaluated.")
    for model_index, model_name in enumerate(model_names):
        if model_name not in MODEL_SPECS:
            warnings.append(f"Unknown model skipped: {model_name}")
            continue
        segment_start = 5.0 + 90.0 * model_index / max(len(valid_model_names), 1)
        segment_end = 5.0 + 90.0 * (model_index + 1) / max(len(valid_model_names), 1)
        detail, pred_df, final_model = evaluate_model(
            model_name,
            x,
            y,
            groups,
            label_map,
            cleaned_features,
            n_permutations,
            progress_callback=progress_callback,
            progress_start=segment_start,
            progress_end=segment_end,
        )
        all_predictions.append(pred_df)
        summary_rows.append(detail["summary"])
        detail["fold_metrics"].to_csv(output_dir / f"fold_metrics_{safe_name(model_name)}.csv", index=False)
        pred_df.to_csv(output_dir / f"predictions_{safe_name(model_name)}.csv", index=False)
        if len(detail["permutation_null_scores"]):
            pd.DataFrame(
                {"permuted_balanced_accuracy": detail["permutation_null_scores"]}
            ).to_csv(output_dir / f"permutation_null_{safe_name(model_name)}.csv", index=False)
        (output_dir / f"permutation_method_{safe_name(model_name)}.json").write_text(
            json.dumps(detail["permutation_metadata"], indent=2),
            encoding="utf-8",
        )
        if detail["permutation_plot"]:
            (output_dir / f"permutation_shuffle_{safe_name(model_name)}.png").write_bytes(
                base64.b64decode(detail["permutation_plot"])
            )
        if detail["confusion_matrix_plot"]:
            (output_dir / f"confusion_matrix_{safe_name(model_name)}.png").write_bytes(
                base64.b64decode(detail["confusion_matrix_plot"])
            )
        if detail["overfitting_plot"]:
            (output_dir / f"overfitting_diagnostic_{safe_name(model_name)}.png").write_bytes(
                base64.b64decode(detail["overfitting_plot"])
            )
        (output_dir / f"overfitting_diagnostic_{safe_name(model_name)}.json").write_text(
            json.dumps(detail["overfitting_diagnostic"], indent=2),
            encoding="utf-8",
        )
        pd.DataFrame(
            detail["confusion_matrix"],
            index=[label_map[0], label_map[1]],
            columns=[label_map[0], label_map[1]],
        ).rename_axis("true_label").to_csv(
            output_dir / f"confusion_matrix_{safe_name(model_name)}.csv",
            encoding="utf-8-sig",
        )
        if not detail["feature_importance"].empty:
            detail["feature_importance"].to_csv(
                output_dir / f"feature_importance_{safe_name(model_name)}.csv",
                index=False,
            )
        if not detail["feature_sensitivity"].empty:
            detail["feature_sensitivity"].to_csv(
                output_dir / f"feature_sensitivity_lomo_{safe_name(model_name)}.csv", index=False
            )
            detail["feature_sensitivity_raw"].to_csv(
                output_dir / f"feature_sensitivity_lomo_raw_{safe_name(model_name)}.csv", index=False
            )
        if detail["feature_sensitivity_plot"]:
            (output_dir / f"feature_sensitivity_lomo_{safe_name(model_name)}.png").write_bytes(
                base64.b64decode(detail["feature_sensitivity_plot"])
            )
        joblib.dump(final_model, output_dir / f"final_model_{safe_name(model_name)}.joblib")
        model_payload[model_name] = {
            "overall": detail["overall"],
            "confusion_matrix": detail["confusion_matrix"].tolist(),
            "confusion_matrix_plot": detail["confusion_matrix_plot"],
            "permutation_plot": detail["permutation_plot"],
            "permutation": detail["permutation_metadata"],
            "apparent_training_metrics": detail["apparent_training_metrics"],
            "overfitting_diagnostic": detail["overfitting_diagnostic"],
            "overfitting_plot": detail["overfitting_plot"],
            "feature_importance": json.loads(
                detail["feature_importance"].head(30).to_json(orient="records")
            )
            if not detail["feature_importance"].empty
            else [],
            "feature_importance_plot": detail["feature_importance_plot"],
            "feature_sensitivity": json.loads(
                detail["feature_sensitivity"].head(30).to_json(orient="records")
            ) if not detail["feature_sensitivity"].empty else [],
            "feature_sensitivity_plot": detail["feature_sensitivity_plot"],
            "report": detail["report"],
            "conclusion": detail["conclusion"],
        }

    if not summary_rows:
        raise ValueError("No selected model could be evaluated.")
    if progress_callback:
        progress_callback(97.0, "Writing outputs")
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "model_performance_summary.csv", index=False)
    pd.DataFrame({"feature": cleaned_features}).to_csv(output_dir / "model_feature_list_used.csv", index=False)
    if all_predictions:
        pd.concat(all_predictions, ignore_index=True).to_csv(
            output_dir / "cross_validated_predictions_all_models.csv",
            index=False,
        )
    settings = {
        "label_col": label_col,
        "positive_class": label_map[1],
        "negative_class": label_map[0],
        "group_col": group_col,
        "features": cleaned_features,
        "models": model_names,
        "n_permutations": n_permutations,
    }
    (output_dir / "analysis_settings.json").write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )

    summary_records = json.loads(summary_df.to_json(orient="records"))
    best = max(
        summary_records,
        key=lambda row: (
            -1 if row.get("balanced_accuracy_oof") is None else row.get("balanced_accuracy_oof"),
            -1 if row.get("f1_oof") is None else row.get("f1_oof"),
        ),
    )
    best_balanced_accuracy = float(best.get("balanced_accuracy_oof") or -1)
    near_best = [
        row
        for row in summary_records
        if row.get("balanced_accuracy_oof") is not None
        and float(row["balanced_accuracy_oof"]) >= best_balanced_accuracy - 0.03
    ] or summary_records
    risk_rank = {"low": 2, "moderate": 1, "high": 0}
    recommended = max(
        near_best,
        key=lambda row: (
            risk_rank.get(str(row.get("overfitting_risk", "high")), 0),
            -1 if row.get("balanced_accuracy_oof") is None else row["balanced_accuracy_oof"],
        ),
    )

    if progress_callback:
        progress_callback(100.0, "Classifier analysis complete")
    return {
        "output_dir": str(output_dir),
        "warnings": warnings,
        "dataset": {
            "n_samples": int(len(work)),
            "n_features": int(len(cleaned_features)),
            "class_counts": work[label_col].astype(str).value_counts().to_dict(),
            "n_groups": int(len(pd.unique(groups))) if groups is not None else None,
            "cv_mode": summary_records[0].get("cv_mode", ""),
        },
        "feature_cols": cleaned_features,
        "label_map": label_map,
        "summary": summary_records,
        "best_model": best["model"],
        "recommended_model": recommended["model"],
        "recommendation_rule": (
            "Among models within 0.03 of the best LOMO balanced accuracy, prefer the lower overfitting-risk model."
        ),
        "performance_plot": plot_performance(summary_records),
        "models": model_payload,
    }


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def run_preprocessing(input_dir: str, label_file: str, feature_mode: str) -> dict[str, object]:
    input_path = Path(input_dir).expanduser()
    if not input_path.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_path}")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_ROOT / f"preprocessing_run_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_metrics, binned = preprocessing_pipe.build_frame_and_bin_tables(
        input_path,
        out_dir,
        label_file=label_file or preprocessing_pipe.DEFAULT_LABEL_FILE,
        subject_pattern="",
    )
    corrected, raw_features, bc_features, z_features = preprocessing_pipe.baseline_correct_bins(
        binned,
        out_dir,
    )
    if feature_mode == "raw":
        parameter_csv = out_dir / "binned_features_raw.csv"
        parameter_df = binned
        parameter_features = raw_features
    else:
        parameter_csv = out_dir / "binned_features_baseline_corrected.csv"
        parameter_df = corrected
        parameter_features = bc_features

    settings = {
        "input_dir": str(input_path),
        "label_file": label_file,
        "feature_mode": feature_mode,
        "parameter_csv": str(parameter_csv),
        "n_frame_rows": int(len(frame_metrics)),
        "n_binned_rows": int(len(parameter_df)),
        "subject_filter": "none",
    }
    (out_dir / "preprocessing_settings.json").write_text(
        json.dumps(settings, indent=2),
        encoding="utf-8",
    )
    return {
        "output_dir": str(out_dir),
        "parameter_csv": str(parameter_csv),
        "n_rows": int(len(parameter_df)),
        "n_parameter_columns": int(len(parameter_features)),
        "columns": list(parameter_df.columns),
        "warnings": [
            "Preprocessing used all subjects in the BORIS file; no control-only subject filter was applied."
        ],
    }


class GUIHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path != "/":
            self.send_response(404)
            self.end_headers()
            return
        data = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                    "CONTENT_LENGTH": self.headers.get("Content-Length", "0"),
                },
            )
            if path == "/preprocess":
                payload = run_preprocessing(
                    input_dir=field_value(form, "input_dir"),
                    label_file=field_value(form, "label_file", preprocessing_pipe.DEFAULT_LABEL_FILE),
                    feature_mode=field_value(form, "feature_mode", "baseline_corrected"),
                )
                self.send_json(payload)
                return
            if path == "/columns":
                df = read_dataframe_from_form(form)
                self.send_json({"columns": list(df.columns)})
                return
            df = read_dataframe_from_form(form)
            if path == "/classes":
                label_col = field_value(form, "label_col")
                if label_col not in df.columns:
                    self.send_json({"classes": []})
                    return
                classes = [str(x) for x in pd.unique(df[label_col].dropna().astype(str))]
                self.send_json({"classes": classes})
                return
            if path == "/analyze":
                payload = analyze_dataframe(
                    df=df,
                    label_col=field_value(form, "label_col"),
                    positive_class=field_value(form, "positive_class"),
                    group_col=field_value(form, "group_col"),
                    feature_cols=json_field(form, "feature_cols", []),
                    model_names=json_field(form, "models", []),
                    n_permutations=max(
                        0,
                        int(float(field_value(form, "n_permutations", "100") or "100")),
                    ),
                )
                self.send_json(payload)
                return
            self.send_json({"error": f"Unknown endpoint: {path}"}, status=404)
        except Exception as exc:
            self.send_json({"error": f"{type(exc).__name__}: {exc}"}, status=400)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local facial classifier GUI.")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), GUIHandler)
    print(f"Facial classifier GUI running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


if __name__ == "__main__":
    main()
