"""Live Training & Forward-Inverse Visual Monitor for EXO-GEN (`http://127.0.0.1:8765`).

Streams live multi-task batch losses, unseen holdout curves, and isolated-worker 3D Forward(Inverse)
re-renders for `HybridEncoderV2` (including optional side-by-side comparison against a frozen
`--baseline-model` checkpoint and OOD human-portrait alienification).

  python scripts/live_monitor.py --model-dir models/inverse_continual --baseline-model models/inverse/encoder_v2_initial_40k.pt --port 8765
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import multiprocessing as mp
import os
import shutil
import sys
import time
from urllib.parse import urlparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EXO-GEN Live Inverse Training &amp; Forward-Model Monitor</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #121722;
    --panel2: #171e2c;
    --border: #253047;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 16px 20px 36px;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", system-ui, sans-serif;
    font-size: 13px; line-height: 1.4;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 12px; border-bottom: 1px solid var(--border); margin-bottom: 14px;
  }
  .title-block h1 { margin: 0; font-size: 17px; font-weight: 650; letter-spacing: -0.01em; }
  .title-block p { margin: 2px 0 0; color: var(--muted); font-size: 12px; }
  .kpi-strip { display: flex; flex-wrap: wrap; gap: 8px; }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 11px; min-width: 108px;
  }
  .kpi .lbl { color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13.5px; font-weight: 600; margin-top: 1px; }
  .prog-wrap {
    width: 100%; height: 6px; background: #1a2233; border-radius: 999px; overflow: hidden; margin-bottom: 14px;
  }
  .prog-bar {
    height: 100%; background: linear-gradient(90deg, var(--cyan), var(--emerald));
    width: 0%; transition: width 0.4s ease;
  }
  .charts-grid {
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 16px;
  }
  @media (max-width: 900px) { .charts-grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }
  .card-hdr {
    display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; gap: 8px; flex-wrap: wrap;
  }
  .card-hdr h2 { margin: 0; font-size: 13px; font-weight: 600; }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted); }
  .legend span { display: inline-flex; align-items: center; gap: 4px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  canvas.chart { width: 100%; height: 175px; display: block; }
  .epoch-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
    margin-bottom: 12px; padding: 8px 12px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 9px;
  }
  .epoch-bar .lbl { color: var(--muted); font-size: 12px; margin-right: 6px; font-weight: 500; }
  .ep-btn {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 9px; font-size: 11.5px; cursor: pointer;
    font-family: ui-monospace, SFMono-Regular, monospace;
  }
  .ep-btn.active { background: #1d3557; border-color: var(--cyan); color: #fff; font-weight: 600; }
  .specimens { display: flex; flex-direction: column; gap: 12px; }
  .spec-row {
    display: grid; grid-template-columns: 546px minmax(0, 1fr); gap: 14px;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
    align-items: start;
  }
  .spec-row.two-col-wrap { grid-template-columns: 372px minmax(0, 1fr); }
  .visual-grid {
    display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 9px;
  }
  .visual-grid.two-col { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  @media (max-width: 1150px) {
    .spec-row, .spec-row.two-col-wrap { grid-template-columns: 1fr; }
  }
  .img-col { display: flex; flex-direction: column; gap: 5px; }
  .img-col img {
    width: 100%; aspect-ratio: 1 / 1; object-fit: cover;
    border-radius: 8px; border: 1px solid var(--border); background: #090c12;
  }
  .img-tag { font-weight: 600; font-size: 11px; display: flex; justify-content: space-between; gap: 4px; white-space: nowrap; }
  .img-sub { color: var(--muted); font-size: 10.5px; font-family: ui-monospace, SFMono-Regular, monospace; }
  .inspector { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
  .sec-title {
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .pills { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill {
    padding: 2px 7px; border-radius: 5px; font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, monospace;
    border: 1px solid var(--border); background: var(--panel2);
  }
  .pill.ok { border-color: rgba(52, 211, 153, 0.45); color: #6ee7b7; background: rgba(16, 185, 129, 0.1); }
  .pill.miss { border-color: rgba(251, 191, 36, 0.45); color: #fcd34d; background: rgba(245, 158, 11, 0.1); }
  .pill.neutral { border-color: rgba(56, 189, 248, 0.4); color: #7dd3fc; background: rgba(14, 165, 233, 0.08); }
  canvas.vec-plot { width: 100%; height: 66px; display: block; background: #0d121b; border-radius: 6px; border: 1px solid #1e283a; }
  .expr-grid {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 5px;
  }
  @media (max-width: 720px) { .expr-grid { grid-template-columns: repeat(2, 1fr); } }
  .expr-cell {
    background: var(--panel2); border: 1px solid #1f293d; border-radius: 5px; padding: 4px 6px;
  }
  .expr-hdr { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); margin-bottom: 3px; font-family: ui-monospace, monospace; }
  .bar-track { height: 4px; background: #0b0e14; border-radius: 2px; overflow: hidden; margin-bottom: 2px; }
  .bar-true { height: 100%; background: var(--cyan); }
  .bar-pred { height: 100%; background: var(--emerald); }
</style>
</head>
<body>
  <header>
    <div class="title-block">
      <h1 id="main-title">EXO-GEN Set 3 Dual-Scale Foveal Trainer &amp; Causal Latent Monitor (320&times;320)</h1>
      <p id="subtitle">Connecting to M4 Max continual replay pipeline...</p>
    </div>
    <div class="kpi-strip">
      <div class="kpi"><div class="lbl">Phase</div><div class="val" id="k-status">Init</div></div>
      <div class="kpi"><div class="lbl">Round / Batch</div><div class="val" id="k-epoch">--</div></div>
      <div class="kpi"><div class="lbl">Batch Loss</div><div class="val" id="k-loss">--</div></div>
      <div class="kpi"><div class="lbl">Holdout Med R&sup2;</div><div class="val" id="k-r2">--</div></div>
      <div class="kpi"><div class="lbl">Bauplan / Expr</div><div class="val" id="k-cat">--</div></div>
      <div class="kpi"><div class="lbl">Speed &amp; ETA</div><div class="val" id="k-eta">--</div></div>
    </div>
  </header>

  <div class="prog-wrap"><div class="prog-bar" id="prog-bar"></div></div>

  <div class="charts-grid">
    <div class="card">
      <div class="card-hdr">
        <h2>Live Multi-Task Batch Losses</h2>
        <div class="legend">
          <span><i class="dot" style="background:var(--cyan)"></i>Total</span>
          <span><i class="dot" style="background:var(--emerald)"></i>120-D Cont</span>
          <span><i class="dot" style="background:var(--amber)"></i>10-Cat Bauplan</span>
          <span><i class="dot" style="background:var(--violet)"></i>10-Expr</span>
        </div>
      </div>
      <canvas id="loss-chart" class="chart"></canvas>
    </div>
    <div class="card">
      <div class="card-hdr">
        <h2>Zero-Leakage Unseen High-LOD Holdout (Dashed Rose = Frozen Baseline)</h2>
        <div class="legend">
          <span><i class="dot" style="background:var(--emerald)"></i>Med R&sup2;</span>
          <span><i class="dot" style="background:var(--cyan)"></i>Mean R&sup2;</span>
          <span><i class="dot" style="background:var(--amber)"></i>Bauplan Acc</span>
          <span><i class="dot" style="background:var(--violet)"></i>Expr R&sup2;</span>
          <span><i class="dot" style="background:var(--rose)"></i>Set 2 (495k)</span>
        </div>
      </div>
      <canvas id="val-chart" class="chart"></canvas>
    </div>
  </div>

  <div class="epoch-bar" id="epoch-bar">
    <span class="lbl">Forward-Model ("What the Model Sees") Snapshot:</span>
  </div>

  <div class="specimens" id="specimens"></div>

<script>
let selectedEpoch = "latest";
let lastRenderedKey = "";
let serverBootId = null;

function fmtTime(sec) {
  if (sec == null || !isFinite(sec)) return "--";
  sec = Math.max(0, Math.round(sec));
  const m = Math.floor(sec / 60), s = sec % 60;
  return `${m}m ${String(s).padStart(2, "0")}s`;
}

function drawChart(canvas, seriesList, xKey, yMinFixed, yMaxFixed, refLineY) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 480, h = canvas.clientHeight || 175;
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr; canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const padL = 40, padR = 10, padT = 8, padB = 20;
  const pw = w - padL - padR, ph = h - padT - padB;

  let vals = [];
  seriesList.forEach(s => s.data.forEach(pt => { if (isFinite(pt[s.key])) vals.push(pt[s.key]); }));
  if (refLineY != null && isFinite(refLineY)) vals.push(refLineY);
  if (!vals.length) {
    ctx.fillStyle = "#8b9bb4"; ctx.font = "12px system-ui";
    ctx.fillText("Rendering initial high-LOD shards / waiting for first epoch...", padL + 8, padT + ph / 2);
    ctx.restore(); return;
  }
  let yMin = yMinFixed != null ? yMinFixed : Math.min(...vals);
  let yMax = yMaxFixed != null ? yMaxFixed : Math.max(...vals);
  if (yMax - yMin < 1e-4) { yMax += 0.5; yMin -= 0.5; }
  const span = yMax - yMin;

  ctx.strokeStyle = "#1f293d"; ctx.lineWidth = 1;
  ctx.fillStyle = "#8b9bb4"; ctx.font = "10px ui-monospace, monospace";
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (ph * i) / 4;
    const gv = yMax - (span * i) / 4;
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + pw, gy); ctx.stroke();
    ctx.fillText(gv.toFixed(2), 3, gy + 3);
  }

  if (refLineY != null && isFinite(refLineY)) {
    const ry = padT + (1 - (Math.min(yMax, Math.max(yMin, refLineY)) - yMin) / span) * ph;
    ctx.save();
    ctx.strokeStyle = "#fb7185"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(padL, ry); ctx.lineTo(padL + pw, ry); ctx.stroke();
    ctx.restore();
  }

  seriesList.forEach(s => {
    const pts = s.data;
    if (!pts.length) return;
    const x0 = pts[0][xKey], x1 = pts[pts.length - 1][xKey];
    const xSpan = Math.max(1, x1 - x0);
    ctx.strokeStyle = s.color; ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((pt, idx) => {
      const px = pts.length === 1 ? padL + pw / 2 : padL + ((pt[xKey] - x0) / xSpan) * pw;
      const py = padT + (1 - (Math.min(yMax, Math.max(yMin, pt[s.key])) - yMin) / span) * ph;
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    if (pts.length === 1) {
      const py = padT + (1 - (Math.min(yMax, Math.max(yMin, pts[0][s.key])) - yMin) / span) * ph;
      ctx.fillStyle = s.color; ctx.beginPath(); ctx.arc(padL + pw / 2, py, 3.5, 0, Math.PI * 2); ctx.fill();
    }
  });
  ctx.restore();
}

function drawVectorComparison(canvas, trueVec, predVec, uncVec, maskVec) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 460, h = canvas.clientHeight || 66;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const ctx = canvas.getContext("2d");
  ctx.save(); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, w, h);

  const midY = h / 2;
  ctx.strokeStyle = "#223049"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, midY); ctx.lineTo(w, midY); ctx.stroke();

  const n = predVec.length;
  const dx = w / n;

  if (uncVec && uncVec.length === n) {
    ctx.fillStyle = "rgba(52, 211, 153, 0.16)";
    for (let i = 0; i < n; i++) {
      if (maskVec && maskVec[i] < 0.2) continue;
      const mu = predVec[i], sd = Math.min(0.8, uncVec[i]);
      const yTop = midY - Math.min(1, mu + sd) * (midY - 5);
      const yBot = midY - Math.max(-1, mu - sd) * (midY - 5);
      ctx.fillRect(i * dx, yTop, Math.max(1.5, dx), Math.max(1, yBot - yTop));
    }
  }

  if (trueVec && trueVec.length === n) {
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = (i + 0.5) * dx, y = midY - trueVec[i] * (midY - 5);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  ctx.strokeStyle = "#34d399"; ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = (i + 0.5) * dx, y = midY - predVec[i] * (midY - 5);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();
}

function renderSnapshot(snap) {
  const container = document.getElementById("specimens");
  if (!snap || !snap.items) return;
  container.innerHTML = "";

  snap.items.forEach((item, idx) => {
    const isHuman = item.kind === "human";
    const hasBase = !!item.v2_url;
    const hasCausal = !!item.faceon_url;
    const useTwoCol = !hasBase && !hasCausal;
    const row = document.createElement("div");
    row.className = "spec-row" + (useTwoCol ? " two-col-wrap" : "");

    const qv = (u) => u ? (u.includes("?") ? `${u}&t=${snap.ts}` : `${u}?v=${snap.ts}`) : "";
    const inCol = `
      <div class="img-col">
        <div class="img-tag"><span>${item.title}</span><span style="color:var(--cyan)">Input</span></div>
        <img src="${qv(item.input_url)}" alt="input" />
        <div class="img-sub">${item.input_sub}</div>
      </div>`;

    const baseCol = hasBase ? `
      <div class="img-col">
        <div class="img-tag"><span>Set 2 (495k)</span><span style="color:var(--rose)">Baseline</span></div>
        <img src="${qv(item.v2_url)}" alt="v2 baseline" />
        <div class="img-sub">${item.v2_sub}</div>
      </div>` : "";

    const stageTag = snap.stage === "set3_highlod" ? "Set 3" : "v2+";
    const fwdCol = `
      <div class="img-col">
        <div class="img-tag"><span>(a) Matched (Rd ${snap.epoch})</span><span style="color:var(--emerald)">${stageTag}</span></div>
        <img src="${qv(item.rerender_url)}" alt="rerender" />
        <div class="img-sub">${item.rerender_sub}</div>
      </div>`;

    const faceOnCol = hasCausal ? `
      <div class="img-col">
        <div class="img-tag"><span>(b1) Face-On Neutral</span><span style="color:var(--amber)">Causal 0&deg;</span></div>
        <img src="${qv(item.faceon_url)}" alt="face-on neutral" />
        <div class="img-sub">${item.faceon_sub || "do(yaw=0°, expr=0)"}</div>
      </div>` : "";

    const rotCol = item.rot_url ? `
      <div class="img-col">
        <div class="img-tag"><span>${item.rot_title || "(b2) Opposite Pose"}</span><span style="color:var(--amber)">3D Turn</span></div>
        <img src="${qv(item.rot_url)}" alt="rotated counterfactual" />
        <div class="img-sub">${item.rot_sub || ""}</div>
      </div>` : "";

    const cfExprOrAlienCol = item.cf_expr_url ? `
      <div class="img-col">
        <div class="img-tag"><span>${item.cf_expr_title || "(b3) Novel Emotion"}</span><span style="color:var(--violet)">Causal Expr</span></div>
        <img src="${qv(item.cf_expr_url)}" alt="counterfactual expression" />
        <div class="img-sub">${item.cf_expr_sub || ""}</div>
      </div>` : (isHuman && item.alien_url ? `
      <div class="img-col">
        <div class="img-tag"><span>Alienified (spire)</span><span style="color:var(--violet)">Xenotype</span></div>
        <img src="${qv(item.alien_url)}" alt="alienified" />
        <div class="img-sub">${item.alien_sub}</div>
      </div>` : "");

    const visGrid = `<div class="visual-grid${useTwoCol ? " two-col" : ""}">${inCol}${baseCol}${fwdCol}${faceOnCol}${rotCol}${cfExprOrAlienCol}</div>`;

    const pillsHtml = item.cat_compare.map(c => {
      if (isHuman) return `<span class="pill neutral">${c.trait}: ${c.pred} (${Math.round(c.prob * 100)}%)</span>`;
      const cls = c.match ? "ok" : "miss";
      const txt = c.match ? `${c.trait}: ${c.pred} ✓` : `${c.trait}: ${c.pred} (true: ${c.true})`;
      return `<span class="pill ${cls}">${txt}</span>`;
    }).join("");

    const exprHtml = item.expressions.map(e => {
      const tPct = Math.round((e.true != null ? e.true : 0) * 100);
      const pPct = Math.round(e.pred * 100);
      return `
        <div class="expr-cell">
          <div class="expr-hdr"><span>${e.name}</span><span>${isHuman ? pPct + "%" : pPct + "/" + tPct + "%"}</span></div>
          ${!isHuman ? `<div class="bar-track"><div class="bar-true" style="width:${tPct}%"></div></div>` : ""}
          <div class="bar-track"><div class="bar-pred" style="width:${pPct}%"></div></div>
        </div>`;
    }).join("");

    const deltaInfo = (!isHuman && item.v2_r != null) ? ` (init 40k: r=${item.v2_r.toFixed(2)}, ${item.v2_cat}/10)` : "";
    const vecMetric = isHuman
      ? `Mean σ = ${item.mean_unc.toFixed(3)} | Top: ${item.top_traits.slice(0, 3).join(", ")}`
      : `Pearson r = ${item.r_val.toFixed(3)} | MAE = ${item.mae_val.toFixed(3)} | Bauplan ${item.cat_hits}/10${deltaInfo}`;

    const inspCol = `
      <div class="inspector">
        <div class="sec-title">
          <span>10 Discrete Bauplan Posteriors</span>
          <span style="color:var(--emerald);font-family:ui-monospace,monospace">${vecMetric}</span>
        </div>
        <div class="pills">${pillsHtml}</div>
        <div class="sec-title">
          <span>120-D Continuous Vector ${isHuman ? "(Predicted μ ± σ)" : "(Cyan = True, Emerald = Continual v2+ μ ± σ)"}</span>
        </div>
        <canvas class="vec-plot" id="vec-canvas-${idx}"></canvas>
        <div class="sec-title">
          <span>10 Continuous Expression Channels</span>
        </div>
        <div class="expr-grid">${exprHtml}</div>
      </div>`;

    row.innerHTML = visGrid + inspCol;
    container.appendChild(row);

    requestAnimationFrame(() => {
      const cv = document.getElementById(`vec-canvas-${idx}`);
      if (cv) drawVectorComparison(cv, item.true_vec, item.pred_vec, item.unc_vec, item.mask_vec);
    });
  });
}

async function poll() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    const data = await r.json();
    if (data.boot_id) {
      if (serverBootId && serverBootId !== data.boot_id) {
        window.location.reload();
        return;
      }
      serverBootId = data.boot_id;
    }
    const t = data.telemetry || {};
    const v2b = t.v2_baseline || null;

    const stLabel = t.phase || (t.status || "starting").toUpperCase();
    document.getElementById("k-status").textContent = (t.status || "init").toUpperCase();
    document.getElementById("k-status").style.color = t.status === "completed" ? "var(--emerald)" : (t.status === "rendering" ? "var(--amber)" : "var(--cyan)");

    document.getElementById("subtitle").textContent =
      `${stLabel} • ${t.params_m || 26.76}M params HybridEncoderV2 • ${t.n_val || 7000} zero-leakage unseen holdout faces`;

    if (t.status === "rendering") {
      document.getElementById("k-epoch").textContent = `${t.batch || 0}/${t.steps_per_epoch || 0} imgs`;
      const rPct = Math.min(100, ((t.batch || 0) / Math.max(1, t.steps_per_epoch || 1)) * 100);
      document.getElementById("prog-bar").style.width = `${rPct.toFixed(1)}%`;
    } else if (t.epoch) {
      document.getElementById("k-epoch").textContent = `Ep ${t.epoch}/${t.total_epochs} (${t.batch}/${t.steps_per_epoch})`;
      const pct = Math.min(100, ((t.global_step || 0) / Math.max(1, t.total_steps || 1)) * 100);
      document.getElementById("prog-bar").style.width = `${pct.toFixed(1)}%`;
    }

    if (t.latest_step) {
      document.getElementById("k-loss").textContent = `${t.latest_step.loss.toFixed(3)} (c:${t.latest_step.cont.toFixed(2)})`;
    }

    if (t.val_history && t.val_history.length) {
      const lv = t.val_history[t.val_history.length - 1];
      const baseStr = v2b ? ` (v2: ${v2b.median_r2.toFixed(3)})` : "";
      document.getElementById("k-r2").textContent = `${lv.median_r2.toFixed(3)}${baseStr}`;
      document.getElementById("k-cat").textContent = `${(lv.cat_acc * 100).toFixed(1)}% / R² ${lv.expr_r2.toFixed(2)}`;
    } else if (v2b) {
      document.getElementById("k-r2").textContent = `-- (v2: ${v2b.median_r2.toFixed(3)})`;
      document.getElementById("k-cat").textContent = `v2: ${(v2b.mean_cat_accuracy * 100).toFixed(1)}%`;
    }

    if (t.imgs_per_sec) {
      document.getElementById("k-eta").textContent = `${Math.round(t.imgs_per_sec)} img/s • ${fmtTime(t.eta_sec)}`;
    }

    const steps = t.step_history || [];
    drawChart(document.getElementById("loss-chart"), [
      { key: "loss", color: "#38bdf8", data: steps },
      { key: "cont", color: "#34d399", data: steps },
      { key: "cat", color: "#fbbf24", data: steps },
      { key: "expr", color: "#a78bfa", data: steps },
    ], "step", null, null, null);

    const vals = t.val_history || [];
    drawChart(document.getElementById("val-chart"), [
      { key: "median_r2", color: "#34d399", data: vals },
      { key: "mean_r2", color: "#38bdf8", data: vals },
      { key: "cat_acc", color: "#fbbf24", data: vals },
      { key: "expr_r2", color: "#a78bfa", data: vals },
    ], "epoch", -0.05, 1.0, v2b ? v2b.median_r2 : null);

    const epochs = data.epochs || [];
    const epBar = document.getElementById("epoch-bar");
    const btnHtml = [`<span class="lbl">Forward-Model ("What the Model Sees") Snapshot:</span>`];
    btnHtml.push(`<button class="ep-btn ${selectedEpoch === 'latest' ? 'active' : ''}" onclick="selectEp('latest')">Live Latest</button>`);
    epochs.forEach(ep => {
      const sMeta = data.snapshots && data.snapshots[String(ep)];
      const stg = sMeta && sMeta.stage === "stage2_refined" ? "+RC" : "";
      const label = ep === 0 ? "Rd 0 (Initial 40k)" : `Rd ${ep}${stg}`;
      btnHtml.push(`<button class="ep-btn ${selectedEpoch === ep ? 'active' : ''}" onclick="selectEp(${ep})">${label}</button>`);
    });
    epBar.innerHTML = btnHtml.join("");

    const targetEp = selectedEpoch === "latest" ? (epochs.length ? epochs[epochs.length - 1] : null) : selectedEpoch;
    if (targetEp != null && data.snapshots && data.snapshots[String(targetEp)]) {
      const snap = data.snapshots[String(targetEp)];
      const rKey = `${targetEp}_${snap.ts}`;
      if (rKey !== lastRenderedKey) {
        lastRenderedKey = rKey;
        renderSnapshot(snap);
      }
    }
  } catch (err) {
    console.error(err);
  }
}

window.selectEp = function(ep) {
  selectedEpoch = ep;
  lastRenderedKey = "";
  poll();
};

poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


class MonitorState:
    def __init__(self, model_dir: str, baseline_model: str | None = None, human_image: str | None = None):
        self.model_dir = os.path.abspath(model_dir)
        self.media_dir = os.path.join(self.model_dir, "live_media")
        os.makedirs(self.media_dir, exist_ok=True)
        self.snap_path = os.path.join(self.model_dir, "live_snapshots.json")
        self.baseline_model = baseline_model
        self.human_image = human_image
        self.boot_id = f"{int(time.time())}_{os.getpid()}"
        self.snapshots: dict[str, dict] = {}
        self.epochs: list[int] = []
        if os.path.exists(self.snap_path):
            try:
                with open(self.snap_path) as f:
                    sd = json.load(f)
                self.epochs = list(sd.get("epochs", []))
                self.snapshots = dict(sd.get("snapshots", {}))
            except Exception:
                pass
        self.v2_cache: dict[int | str, dict] = {}
        self._stop = False

    def read_telemetry(self) -> dict:
        p = os.path.join(self.model_dir, "live_telemetry.json")
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return json.load(f)
            except Exception:
                pass
        return {"status": "initializing"}

    def write_snapshots(self):
        tmp = f"{self.snap_path}.tmp.{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(dict(epochs=list(self.epochs), snapshots=dict(self.snapshots)), f)
        os.replace(tmp, self.snap_path)

    def get_api_payload(self) -> dict:
        epochs, snapshots = [], {}
        if os.path.exists(self.snap_path):
            try:
                with open(self.snap_path) as f:
                    sd = json.load(f)
                epochs = sd.get("epochs", [])
                snapshots = sd.get("snapshots", {})
            except Exception:
                pass
        return dict(
            boot_id=self.boot_id,
            telemetry=self.read_telemetry(),
            epochs=epochs,
            snapshots=snapshots,
        )


def _populate_v2_cache(state: MonitorState, renderer: AlienRenderer, refs: list[dict]):
    if not state.baseline_model or not os.path.exists(state.baseline_model) or state.v2_cache:
        return
    m2, ck2 = load(state.baseline_model, dev=torch.device("cpu"))
    for idx, ref in enumerate(refs[:4]):
        in_name = f"ref_{idx}_input.jpg"
        in_dst = os.path.join(state.media_dir, in_name)
        if not os.path.exists(in_dst) and os.path.exists(ref["image_path"]):
            shutil.copyfile(ref["image_path"], in_dst)
        src_im = Image.open(in_dst).convert("RGB")
        res2 = invert_full(m2, ck2, src_im, center_crop=False)
        v2_name = f"v2_base_ref_{idx}.jpg"
        v2_dst = os.path.join(state.media_dir, v2_name)
        p2 = res2["pose_deg"]
        bg_ref = tuple(ref["background"]) if "background" in ref and ref["background"] is not None else None
        renderer.render(res2["vector"], v2_dst, yaw_deg=p2["yaw"], pitch_deg=p2["pitch"], roll_deg=p2["roll"], cats=res2["cats"], expr=res2["expression"], lighting=res2["lighting"], background=bg_ref)

        v_gt = np.asarray(ref["vector"], dtype=np.float32)
        m_gt = np.asarray(ref["mask"], dtype=np.float32) > 0.5
        cats_gt = indices_to_cats(np.asarray(ref["cats"], dtype=np.int64))
        r2_val = float(np.corrcoef(v_gt[m_gt], res2["vector"][m_gt])[0, 1]) if m_gt.sum() > 4 else 0.0
        c_hits = sum(int(res2["cats"][k] == cats_gt[k]) for k in CAT_NAMES)
        state.v2_cache[idx] = dict(
            url=f"/media/{v2_name}",
            sub=f"v2 r={r2_val:.2f}, {c_hits}/10 cat | yaw {p2['yaw']:+.0f}°",
            r=r2_val,
            cat=c_hits,
        )

    if state.human_image and os.path.exists(state.human_image):
        src_h = Image.open(state.human_image).convert("RGB")
        res_h2 = invert_full(m2, ck2, src_h, portrait_framing=True)
        v2_h_name = "v2_base_human.jpg"
        v2_h_dst = os.path.join(state.media_dir, v2_h_name)
        ph2 = res_h2["pose_deg"]
        ch2 = res_h2["cats"]
        renderer.render(res_h2["vector"], v2_h_dst, yaw_deg=ph2["yaw"], pitch_deg=ph2["pitch"], roll_deg=ph2["roll"], cats=ch2, expr=res_h2["expression"], lighting="portrait")
        state.v2_cache["human"] = dict(
            url=f"/media/{v2_h_name}",
            sub=f"v2: {ch2['eye_count']}/{ch2['eye_type']}, {ch2['nose_type']}",
        )


def _build_snapshot(
    epoch: int,
    stage: str,
    model,
    ck_meta: dict,
    renderer: AlienRenderer,
    refs: list[dict],
    human_path: str | None,
    state: MonitorState,
) -> dict:
    items = []
    ts = int(time.time())

    for idx, ref in enumerate(refs[:4]):
        in_name = f"ref_{idx}_input.jpg"
        in_dst = os.path.join(state.media_dir, in_name)
        if not os.path.exists(in_dst) and os.path.exists(ref["image_path"]):
            shutil.copyfile(ref["image_path"], in_dst)

        src_im = Image.open(in_dst).convert("RGB")
        res = invert_full(model, ck_meta, src_im, center_crop=False)
        v_pr, cats_pr, e_pr = res["vector"], res["cats"], res["expression"]
        pose_pr = res["pose_deg"]

        rr_name = f"ep{epoch:02d}_ref_{idx}_rerender.jpg"
        rr_dst = os.path.join(state.media_dir, rr_name)
        bg_ref = tuple(ref["background"]) if "background" in ref and ref["background"] is not None else None
        renderer.render(
            v_pr,
            rr_dst,
            yaw_deg=pose_pr["yaw"],
            pitch_deg=pose_pr["pitch"],
            roll_deg=pose_pr["roll"],
            cats=cats_pr,
            expr=e_pr,
            lighting=res["lighting"],
            background=bg_ref,
        )

        v_gt = np.asarray(ref["vector"], dtype=np.float32)
        m_gt = np.asarray(ref["mask"], dtype=np.float32)
        cats_gt = indices_to_cats(np.asarray(ref["cats"], dtype=np.int64))
        e_gt = np.asarray(ref["expr"], dtype=np.float32)
        pose_gt = ref["pose"]
        light_gt = LIGHT_PRESET_NAMES[int(ref["lighting"])]

        active = m_gt > 0.5
        r_val = float(np.corrcoef(v_gt[active], v_pr[active])[0, 1]) if active.sum() > 4 else 0.0
        if not np.isfinite(r_val):
            r_val = 0.0
        mae_val = float(np.abs(v_gt[active] - v_pr[active]).mean()) if active.sum() > 0 else 0.0

        cat_compare = []
        cat_hits = 0
        for cid in CAT_NAMES:
            match = cats_pr[cid] == cats_gt[cid]
            cat_hits += int(match)
            cat_compare.append(
                dict(
                    trait=cid.replace("_type", "").replace("_pattern", ""),
                    pred=cats_pr[cid],
                    true=cats_gt[cid],
                    match=match,
                    prob=res["cat_probs"][cid][cats_pr[cid]],
                )
            )

        true_top_e = [f"{EXPRESSION_NAMES[j]}:{e_gt[j]:.2f}" for j in np.argsort(-e_gt) if e_gt[j] > 0.08][:2]
        pred_top_e = res["top_expressions"][:2]
        v2_info = state.v2_cache.get(idx)

        # (b1, b2, b3) Causal Counterfactuals holding decoded (v_pr, cats_pr) strictly fixed
        e_zero = np.zeros(N_EXPRESSIONS, dtype=np.float32)
        fo_name = f"ep{epoch:02d}_ref_{idx}_faceon.jpg"
        renderer.render(
            v_pr, os.path.join(state.media_dir, fo_name),
            yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0,
            cats=cats_pr, expr=e_zero, lighting="studio", background=bg_ref,
        )

        opp_yaw = -math.copysign(28.0, float(pose_gt[0])) if abs(float(pose_gt[0])) >= 6.0 else (28.0 if idx % 2 == 0 else -28.0)
        rot_name = f"ep{epoch:02d}_ref_{idx}_rot.jpg"
        renderer.render(
            v_pr, os.path.join(state.media_dir, rot_name),
            yaw_deg=opp_yaw, pitch_deg=2.0, roll_deg=0.0,
            cats=cats_pr, expr=e_zero, lighting="studio", background=bg_ref,
        )

        cf_candidates = ["flare", "gular", "cant", "trill"]
        cf_ename = cf_candidates[idx % len(cf_candidates)]
        if e_gt[EXPRESSION_NAMES.index(cf_ename)] > 0.25:
            cf_ename = "clench"
        cfe_name = f"ep{epoch:02d}_ref_{idx}_cfexpr.jpg"
        renderer.render(
            v_pr, os.path.join(state.media_dir, cfe_name),
            yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0,
            cats=cats_pr, expr=normalize_expr(cf_ename, intensity=0.88),
            lighting="studio", background=bg_ref,
        )

        items.append(
            dict(
                kind="val_alien",
                title=f"Unseen Val #{ref['dataset_index']}",
                input_url=f"/media/{in_name}",
                input_sub=f"true: {', '.join(true_top_e) or 'neutral'} | yaw {pose_gt[0]:+.0f}° | {light_gt}",
                v2_url=v2_info["url"] if v2_info else None,
                v2_sub=v2_info["sub"] if v2_info else "",
                v2_r=v2_info["r"] if v2_info else None,
                v2_cat=v2_info["cat"] if v2_info else None,
                rerender_url=f"/media/{rr_name}",
                rerender_sub=f"pred: {', '.join(pred_top_e) or 'neutral'} | yaw {pose_pr['yaw']:+.0f}° | {res['lighting']}",
                faceon_url=f"/media/{fo_name}",
                faceon_sub="do(yaw 0°, expr=neutral, studio)",
                rot_url=f"/media/{rot_name}",
                rot_title=f"(b2) Rotated {opp_yaw:+.0f}°",
                rot_sub=f"do(yaw {opp_yaw:+.0f}°, pitch +2°, neutral)",
                cf_expr_url=f"/media/{cfe_name}",
                cf_expr_title=f"(b3) {cf_ename.title()}",
                cf_expr_sub=f"do(yaw 0°, expr={cf_ename}:0.88)",
                r_val=round(r_val, 4),
                mae_val=round(mae_val, 4),
                cat_hits=cat_hits,
                cat_compare=cat_compare,
                true_vec=[round(float(x), 3) for x in v_gt],
                pred_vec=[round(float(x), 3) for x in v_pr],
                unc_vec=[round(float(x), 3) for x in res["uncertainty"]],
                mask_vec=[round(float(x), 2) for x in m_gt],
                expressions=[
                    dict(name=EXPRESSION_NAMES[j], true=round(float(e_gt[j]), 3), pred=round(float(e_pr[j]), 3))
                    for j in range(N_EXPRESSIONS)
                ],
            )
        )

    if human_path and os.path.exists(human_path):
        in_h_name = "human_probe_input.jpg"
        in_h_dst = os.path.join(state.media_dir, in_h_name)
        src_h = Image.open(human_path).convert("RGB")
        cropped_h = _center_square_crop(src_h, portrait_framing=True)
        if not os.path.exists(in_h_dst):
            cropped_h.resize((320, 320), Image.LANCZOS).save(in_h_dst, quality=94)

        res_h = invert_full(model, ck_meta, src_h, portrait_framing=True)
        vh, ch, eh, ph = res_h["vector"], res_h["cats"], res_h["expression"], res_h["pose_deg"]

        rr_h_name = f"ep{epoch:02d}_human_direct.jpg"
        rr_h_dst = os.path.join(state.media_dir, rr_h_name)
        renderer.render(vh, rr_h_dst, yaw_deg=ph["yaw"], pitch_deg=ph["pitch"], roll_deg=ph["roll"], cats=ch, expr=eh, lighting="portrait")

        e_zero_h = np.zeros(N_EXPRESSIONS, dtype=np.float32)
        fo_h_name = f"ep{epoch:02d}_human_faceon.jpg"
        renderer.render(vh, os.path.join(state.media_dir, fo_h_name), yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0, cats=ch, expr=e_zero_h, lighting="studio")

        rot_h_name = f"ep{epoch:02d}_human_rot28.jpg"
        renderer.render(vh, os.path.join(state.media_dir, rot_h_name), yaw_deg=28.0, pitch_deg=2.0, roll_deg=0.0, cats=ch, expr=e_zero_h, lighting="studio")

        va, ca, _ = alienify_genome(res_h, species="spire", seed_suffix="live_human_probe")
        al_h_name = f"ep{epoch:02d}_human_spire.jpg"
        al_h_dst = os.path.join(state.media_dir, al_h_name)
        renderer.render(va, al_h_dst, yaw_deg=-18.0, pitch_deg=2.0, roll_deg=0.0, cats=ca, expr=normalize_expr("gular", intensity=0.85), lighting="portrait")

        cat_compare_h = [
            dict(trait=cid.replace("_type", "").replace("_pattern", ""), pred=ch[cid], true="", match=True, prob=res_h["cat_probs"][cid][ch[cid]])
            for cid in CAT_NAMES
        ]
        top_tr = sorted([(abs(float(vh[d])), f"{DIM_NAMES[d]}={vh[d]:+.2f}") for d in range(len(vh))], reverse=True)[:4]
        v2_h = state.v2_cache.get("human")
        items.append(
            dict(
                kind="human",
                title="Human Portrait Probe",
                input_url=f"/media/{in_h_name}",
                input_sub="OOD real-human face test",
                v2_url=v2_h["url"] if v2_h else None,
                v2_sub=v2_h["sub"] if v2_h else "",
                rerender_url=f"/media/{rr_h_name}",
                rerender_sub=f"Set 3: {ch['eye_count']}/{ch['eye_type']}, {ch['nose_type']}, {ch['mouth_type']}",
                faceon_url=f"/media/{fo_h_name}",
                faceon_sub="do(yaw 0°, expr=neutral, studio)",
                rot_url=f"/media/{rot_h_name}",
                rot_title="(b2) Rotated +28°",
                rot_sub="do(yaw +28°, pitch +2°, neutral)",
                cf_expr_url=f"/media/{al_h_name}",
                cf_expr_title="(b3) Spire Twin + Gular",
                cf_expr_sub=f"do(spire, yaw -18°, gular:0.85)",
                alien_url=f"/media/{al_h_name}",
                alien_sub=f"spire twin ({ca['eye_count']} eyes, {ca['biolum_pattern']})",
                mean_unc=round(float(np.mean(res_h["uncertainty"])), 4),
                top_traits=[t[1] for t in top_tr],
                cat_compare=cat_compare_h,
                true_vec=None,
                pred_vec=[round(float(x), 3) for x in vh],
                unc_vec=[round(float(x), 3) for x in res_h["uncertainty"]],
                mask_vec=None,
                expressions=[
                    dict(name=EXPRESSION_NAMES[j], true=None, pred=round(float(eh[j]), 3))
                    for j in range(N_EXPRESSIONS)
                ],
            )
        )

    return dict(epoch=epoch, stage=stage, ts=ts, items=items)


def _watcher_loop(model_dir: str, baseline_model: str | None, human_image: str | None):
    global np, torch, Image, EXPRESSION_NAMES, N_EXPRESSIONS, normalize_expr, CAT_NAMES, CAT_SIZES, DIM_NAMES, indices_to_cats, AlienRenderer, LIGHT_PRESET_NAMES, RenderSettings, _center_square_crop, alienify_genome, invert_full, load, HybridEncoderV2
    import numpy as np
    import torch
    from PIL import Image

    from exogen.expressions import EXPRESSION_NAMES, N_EXPRESSIONS, normalize_expr
    from exogen.latent import CAT_NAMES, CAT_SIZES, DIM_NAMES, indices_to_cats
    from exogen.render import AlienRenderer, LIGHT_PRESET_NAMES, RenderSettings
    from invert import _center_square_crop, alienify_genome, invert_full, load
    from train_inverse import HybridEncoderV2

    state = MonitorState(model_dir=model_dir, baseline_model=baseline_model, human_image=human_image)
    torch.set_num_threads(2)
    renderer = AlienRenderer(
        RenderSettings(
            engine="EEVEE",
            size=320,
            samples=8,
            texture_size=512,
            texture_backend="numpy",  # Zero contention with Metal MPS training!
            mesh_lod="high",
            file_format="JPEG",
            jpeg_quality=94,
        )
    )

    refs_path = os.path.join(state.model_dir, "live_val_refs.json")
    ckpt_path = os.path.join(state.model_dir, "encoder_latest.pt")
    did_init_baseline = "0" in state.snapshots and bool(state.snapshots["0"].get("items", [{}])[0].get("faceon_url"))
    last_ckpt_epoch = max(state.epochs) if state.epochs else -1
    if last_ckpt_epoch > 0:
        latest_snap = state.snapshots.get(str(last_ckpt_epoch), {})
        if not (latest_snap.get("items") and latest_snap["items"][0].get("faceon_url")):
            # Backfill causal counterfactual cards on the latest round immediately after upgrade
            last_ckpt_epoch -= 1

    while not state._stop:
        if not os.path.exists(refs_path):
            time.sleep(1.0)
            continue
        try:
            with open(refs_path) as f:
                refs = json.load(f).get("samples", [])
        except Exception:
            time.sleep(1.0)
            continue

        _populate_v2_cache(state, renderer, refs)

        if not did_init_baseline and refs:
            tel = state.read_telemetry()
            torch.manual_seed(0)
            if state.baseline_model and os.path.exists(state.baseline_model):
                m0, ck0 = load(state.baseline_model, dev=torch.device("cpu"))
                stage0 = "initial_40k"
            else:
                m0 = HybridEncoderV2(arch=tel.get("arch", "base")).eval()
                ck0 = dict(kind="hybrid_v2", arch=tel.get("arch", "base"), size=224, _device=torch.device("cpu"))
                stage0 = "untrained"
            snap0 = _build_snapshot(0, stage0, m0, ck0, renderer, refs, state.human_image, state)
            state.snapshots["0"] = snap0
            if 0 not in state.epochs:
                state.epochs.append(0)
                state.epochs.sort()
            state.write_snapshots()
            did_init_baseline = True
            print("[live_monitor] Rendered Epoch 0 baseline + frozen v2 reference cards", flush=True)

        if os.path.exists(ckpt_path):
            try:
                m, ck = load(ckpt_path, dev=torch.device("cpu"))
                ep = int(ck.get("epoch", 1))
                stg = str(ck.get("stage", "stage1"))
                if ep > last_ckpt_epoch:
                    snap = _build_snapshot(ep, stg, m, ck, renderer, refs, state.human_image, state)
                    state.snapshots[str(ep)] = snap
                    if ep not in state.epochs:
                        state.epochs.append(ep)
                        state.epochs.sort()
                    state.write_snapshots()
                    last_ckpt_epoch = ep
                    print(f"[live_monitor] Rendered Epoch {ep} ({stg}) forward-inverse snapshot", flush=True)
            except Exception as exc:
                print(f"[live_monitor] Transient checkpoint read warning: {exc}", flush=True)

        time.sleep(2.0)


class _ReuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def run_server(model_dir: str, port: int = 8765, baseline_model: str | None = None, human_image: str | None = None):
    state = MonitorState(model_dir=model_dir, baseline_model=baseline_model, human_image=human_image)
    ctx = mp.get_context("spawn")
    worker = ctx.Process(target=_watcher_loop, args=(state.model_dir, baseline_model, human_image), daemon=True)
    worker.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/state":
                body = json.dumps(state.get_api_payload()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path.startswith("/media/"):
                rel = os.path.basename(path[len("/media/"):])
                fp = os.path.join(state.media_dir, rel)
                if os.path.isfile(fp):
                    ctype = mimetypes.guess_type(fp)[0] or "image/jpeg"
                    with open(fp, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self.send_response(404)
            self.end_headers()

    httpd = _ReuseHTTPServer(("127.0.0.1", port), Handler)
    print(f"[live_monitor] Serving live dashboard at http://127.0.0.1:{port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/inverse")
    ap.add_argument("--baseline-model", default=None)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--human-image", default=None)
    a = ap.parse_args()
    run_server(a.model_dir, port=a.port, baseline_model=a.baseline_model, human_image=a.human_image)
