"use strict";

(function () {
  function themeColors() {
    const dark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    return dark
      ? { bg: "#1b2742", axis: "#64748b", text: "#e2e8f0", accent: "#38bdf8", pareto: "#4ade80", point: "#93c5fd", amde: "#fbbf24", grid: "#2a3a5e" }
      : { bg: "#eef2f8", axis: "#475569", text: "#0f172a", accent: "#0f4c81", pareto: "#166534", point: "#2563eb", amde: "#b45309", grid: "#cbd5e1" };
  }

  function renderPareto2D(canvas, standings, onSelect) {
    if (!canvas || !canvas.getContext) return;
    const ctx = canvas.getContext("2d");
    const c = themeColors();
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, W, H);

    const rows = (standings || []).filter((r) => typeof r.mean_score === "number" && typeof r.mean_train_time_s === "number");
    if (!rows.length) {
      ctx.fillStyle = c.text;
      ctx.font = "14px system-ui, sans-serif";
      ctx.fillText("No completed runs available for Pareto plot.", 24, H / 2);
      return;
    }

    const pad = { left: 62, right: 24, top: 28, bottom: 48 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    const times = rows.map((r) => r.mean_train_time_s);
    const scores = rows.map((r) => r.mean_score);
    const minT = Math.max(0, Math.min(...times) * 0.85);
    const maxT = Math.max(minT + 1, Math.max(...times) * 1.1);
    const minS = Math.min(0, ...scores) - 0.05;
    const maxS = Math.max(1.02, Math.max(...scores) + 0.04);

    const sx = (t) => pad.left + ((t - minT) / (maxT - minT)) * pw;
    const sy = (s) => pad.top + ph - ((s - minS) / Math.max(1e-6, maxS - minS)) * ph;

    // Grid & axes
    ctx.strokeStyle = c.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ph * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + pw, y);
      ctx.stroke();
      const val = maxS - ((maxS - minS) * i) / 4;
      ctx.fillStyle = c.text;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(val.toFixed(2), 14, y + 4);
    }

    ctx.strokeStyle = c.axis;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top + ph);
    ctx.stroke();

    ctx.fillStyle = c.text;
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText("Mean Train Time (s) [lower is faster]", pad.left + pw / 2 - 105, H - 12);
    ctx.save();
    ctx.translate(14, pad.top + ph / 2 + 55);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Norm. Quality", 0, 0);
    ctx.restore();

    // Compute non-dominated Pareto frontier (minimize time, maximize score)
    const sortedByTime = [...rows].sort((a, b) => a.mean_train_time_s - b.mean_train_time_s);
    const frontier = [];
    let bestSoFar = -Infinity;
    for (const r of sortedByTime) {
      if (r.mean_score >= bestSoFar) {
        frontier.push(r);
        bestSoFar = r.mean_score;
      }
    }

    if (frontier.length >= 2) {
      ctx.strokeStyle = c.pareto;
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      frontier.forEach((pt, idx) => {
        const px = sx(pt.mean_train_time_s);
        const py = sy(pt.mean_score);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const hitPoints = [];
    for (const r of rows) {
      const px = sx(r.mean_train_time_s);
      const py = sy(r.mean_score);
      const isAmde = String(r.entrant_id).includes("amde");
      const onFrontier = frontier.some((f) => f.entrant_id === r.entrant_id);
      ctx.beginPath();
      ctx.arc(px, py, onFrontier ? 6.5 : 5, 0, Math.PI * 2);
      ctx.fillStyle = isAmde ? c.amde : (onFrontier ? c.pareto : c.point);
      ctx.fill();
      ctx.strokeStyle = c.text;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = c.text;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(String(r.entrant_id).replace("_automl", "").replace("_tabular", ""), px + 8, py - 5);
      hitPoints.push({ px, py, row: r });
    }

    // Legend
    ctx.fillStyle = c.pareto;
    ctx.fillRect(pad.left + 8, pad.top + 4, 10, 10);
    ctx.fillStyle = c.text;
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillText("Pareto Frontier", pad.left + 22, pad.top + 13);

    canvas.onmousemove = (ev) => {
      const rect = canvas.getBoundingClientRect();
      const mx = ((ev.clientX - rect.left) / rect.width) * W;
      const my = ((ev.clientY - rect.top) / rect.height) * H;
      const hit = hitPoints.find((p) => Math.hypot(p.px - mx, p.py - my) <= 12);
      if (hit && onSelect) onSelect(hit.row);
    };
  }

  function renderCIChart2D(canvas, standings, mode) {
    if (!canvas || !canvas.getContext) return;
    const ctx = canvas.getContext("2d");
    const c = themeColors();
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = c.bg;
    ctx.fillRect(0, 0, W, H);

    const rows = (standings || []).slice(0, 10);
    if (!rows.length) return;

    const pad = { left: 155, right: 28, top: 26, bottom: 42 };
    const pw = W - pad.left - pad.right;
    const ph = H - pad.top - pad.bottom;

    ctx.strokeStyle = c.axis;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(pad.left, pad.top);
    ctx.lineTo(pad.left, pad.top + ph);
    ctx.lineTo(pad.left + pw, pad.top + ph);
    ctx.stroke();

    const isReliability = mode === "reliability";
    const xLabel = isReliability ? "Completion Rate vs Quality" : "Mean Fixed-Baseline Skill Score (95% Clustered Bootstrap CI)";
    ctx.fillStyle = c.text;
    ctx.font = "12px system-ui, sans-serif";
    ctx.fillText(xLabel, pad.left, H - 10);

    let minV = 0;
    let maxV = 1;
    if (!isReliability) {
      const vals = [];
      for (const r of rows) {
        if (typeof r.ci_low === "number") vals.push(r.ci_low);
        if (typeof r.ci_high === "number") vals.push(r.ci_high);
        if (typeof r.mean_score === "number") vals.push(r.mean_score);
      }
      if (vals.length) {
        minV = Math.min(0, ...vals);
        maxV = Math.max(1, ...vals);
      }
    }
    const sx = (v) => pad.left + ((Math.max(minV, Math.min(maxV, v)) - minV) / Math.max(1e-6, maxV - minV)) * pw;
    rows.forEach((r, idx) => {
      const y = pad.top + ((idx + 0.5) / rows.length) * ph;
      ctx.fillStyle = c.text;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(String(r.entrant_id).slice(0, 20), 10, y + 4);

      if (isReliability) {
        const comp = typeof r.completion_rate === "number" ? r.completion_rate : 0;
        const qual = typeof r.mean_score === "number" ? r.mean_score : 0;
        ctx.fillStyle = c.point;
        ctx.fillRect(pad.left + 1, y - 7, Math.max(2, sx(qual) - pad.left), 6);
        ctx.fillStyle = c.pareto;
        ctx.fillRect(pad.left + 1, y + 1, Math.max(2, sx(comp) - pad.left), 6);
      } else {
        const lo = sx(typeof r.ci_low === "number" ? r.ci_low : (r.mean_score || 0));
        const hi = sx(typeof r.ci_high === "number" ? r.ci_high : (r.mean_score || 0));
        const mid = sx(r.mean_score || 0);
        ctx.strokeStyle = c.accent;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(lo, y);
        ctx.lineTo(hi, y);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(mid, y, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = String(r.entrant_id).includes("amde") ? c.amde : c.accent;
        ctx.fill();
      }
    });
  }

  window.GC2Viz2D = { renderPareto2D, renderCIChart2D };
})();
