"use strict";

(function () {
  function theme() {
    const dark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    return dark
      ? { bg: "#131c31", grid: "#2a3a5e", text: "#e2e8f0", accent: "#38bdf8", ok: "#4ade80", warn: "#fbbf24", err: "#f87171", queue: "#94a3b8" }
      : { bg: "#f1f5f9", grid: "#cbd5e1", text: "#0f172a", accent: "#0f4c81", ok: "#166534", warn: "#b45309", err: "#991b1b", queue: "#64748b" };
  }

  function project3D(x, y, z, yaw, pitch, zoom, W, H) {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);

    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;

    const dist = 3.2;
    const scale = (dist / Math.max(0.6, dist + z2)) * zoom * Math.min(W, H) * 0.42;
    return { sx: W * 0.5 + x1 * scale, sy: H * 0.52 - y2 * scale, depth: z2 };
  }

  function initUniverse3D(canvas, points, readoutEl) {
    if (!canvas || !canvas.getContext) return { update: function () {}, setFallback2D: function () {}, setMotionPaused: function () {} };
    const ctx = canvas.getContext("2d");
    let currentPoints = points || [];
    let yaw = 0.65;
    let pitch = 0.35;
    let zoom = 1.05;
    let selectedId = "";
    let fallback2D = false;
    let motionPaused = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    function draw() {
      const t = theme();
      const W = canvas.width;
      const H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = t.bg;
      ctx.fillRect(0, 0, W, H);

      if (!currentPoints.length) {
        ctx.fillStyle = t.text;
        ctx.font = "13px system-ui, sans-serif";
        ctx.fillText("No systems available for Benchmark Universe.", 20, H / 2);
        return;
      }

      if (fallback2D) {
        const pad = 48;
        ctx.strokeStyle = t.grid;
        ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
        ctx.fillStyle = t.text;
        ctx.font = "11px system-ui, sans-serif";
        ctx.fillText("2D Fallback Mode — X: Predictive Quality, Y: Compute Efficiency", pad, 26);
        for (const p of currentPoints) {
          const px = pad + p.x * (W - 2 * pad);
          const py = H - pad - p.y * (H - 2 * pad);
          ctx.beginPath();
          ctx.arc(px, py, selectedId === p.entrant_id ? 8 : 5.5, 0, Math.PI * 2);
          ctx.fillStyle = String(p.entrant_id).includes("amde") ? t.warn : t.accent;
          ctx.fill();
          ctx.fillStyle = t.text;
          ctx.fillText(p.entrant_id.replace("_automl", ""), px + 7, py - 4);
        }
        return;
      }

      // Draw 3D coordinate cube & axes
      const corners = [
        [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
      ];
      const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
      const projCorners = corners.map((c) => project3D(c[0], c[1], c[2], yaw, pitch, zoom, W, H));
      ctx.strokeStyle = t.grid;
      ctx.lineWidth = 1;
      for (const [a, b] of edges) {
        ctx.beginPath();
        ctx.moveTo(projCorners[a].sx, projCorners[a].sy);
        ctx.lineTo(projCorners[b].sx, projCorners[b].sy);
        ctx.stroke();
      }

      const projected = currentPoints.map((p) => {
        const pr = project3D(p.x - 0.5, p.y - 0.5, p.z - 0.5, yaw, pitch, zoom, W, H);
        return { p, pr };
      }).sort((a, b) => b.pr.depth - a.pr.depth);

      for (const item of projected) {
        const isSel = selectedId === item.p.entrant_id;
        const isAmde = String(item.p.entrant_id).includes("amde");
        ctx.beginPath();
        ctx.arc(item.pr.sx, item.pr.sy, isSel ? 9 : 6, 0, Math.PI * 2);
        ctx.fillStyle = isSel ? t.ok : (isAmde ? t.warn : t.accent);
        ctx.fill();
        ctx.strokeStyle = t.text;
        ctx.lineWidth = isSel ? 2 : 1;
        ctx.stroke();
        ctx.fillStyle = t.text;
        ctx.font = "11px system-ui, sans-serif";
        ctx.fillText(item.p.entrant_id.replace("_automl", ""), item.pr.sx + 8, item.pr.sy - 4);
      }

      ctx.fillStyle = t.text;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText("3D Benchmark Universe (X=Quality, Y=Compute Eff., Z=Generalization)", 14, 20);
    }

    canvas.addEventListener("pointerdown", (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
    window.addEventListener("pointerup", () => {
      if (dragging) {
        dragging = false;
        if (!motionPaused && !fallback2D && rafId === null) rafId = requestAnimationFrame(tick);
      }
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!dragging || fallback2D) return;
      yaw += (e.clientX - lastX) * 0.01;
      pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - lastY) * 0.01));
      lastX = e.clientX;
      lastY = e.clientY;
      draw();
    });
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      zoom = Math.max(0.55, Math.min(2.2, zoom - Math.sign(e.deltaY) * 0.08));
      draw();
    }, { passive: false });
    canvas.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") yaw -= 0.12;
      else if (e.key === "ArrowRight") yaw += 0.12;
      else if (e.key === "ArrowUp") pitch = Math.min(1.2, pitch + 0.1);
      else if (e.key === "ArrowDown") pitch = Math.max(-1.2, pitch - 0.1);
      else if (e.key === "+" || e.key === "=") zoom = Math.min(2.2, zoom + 0.1);
      else if (e.key === "-") zoom = Math.max(0.55, zoom - 0.1);
      else if (e.key.toLowerCase() === "r") { yaw = 0.65; pitch = 0.35; zoom = 1.05; }
      else return;
      e.preventDefault();
      draw();
    });

    let rafId = null;
    function tick() {
      rafId = null;
      if (!motionPaused && !dragging && !fallback2D) {
        yaw += 0.003;
        draw();
        rafId = requestAnimationFrame(tick);
      }
    }
    if (!motionPaused && !fallback2D) {
      rafId = requestAnimationFrame(tick);
    }
    draw();

    return {
      update(nextPoints, sel) {
        currentPoints = nextPoints || [];
        if (typeof sel === "string") selectedId = sel;
        if (readoutEl && selectedId) {
          const found = currentPoints.find((p) => p.entrant_id === selectedId);
          readoutEl.textContent = found && typeof found.x === "number" && typeof found.y === "number" && typeof found.z === "number"
            ? `${found.entrant_id}: Quality=${found.x.toFixed(3)}, ComputeEff=${found.y.toFixed(3)}, Generalization=${found.z.toFixed(3)}`
            : `${selectedId}: Incomplete 3D component coordinates.`;
        } else if (readoutEl) {
          readoutEl.textContent = `Showing ${currentPoints.length} systems in 3D space.`;
        }
        draw();
      },
      setFallback2D(flag) {
        fallback2D = !!flag;
        if (!fallback2D && !motionPaused && rafId === null) rafId = requestAnimationFrame(tick);
        draw();
      },
      setMotionPaused(flag) {
        motionPaused = !!flag;
        if (motionPaused && rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        } else if (!motionPaused && !fallback2D && rafId === null) {
          rafId = requestAnimationFrame(tick);
        }
      },
      reset() { yaw = 0.65; pitch = 0.35; zoom = 1.05; draw(); },
    };
  }

  function initActivity3D(canvas, readoutEl) {
    if (!canvas || !canvas.getContext) return { update: function () {}, setFallback2D: function () {} };
    const ctx = canvas.getContext("2d");
    const states = ["QUEUED", "INITIALIZING", "RUNNING", "EVALUATING", "COMPLETED", "FAILED", "CANCELLED"];
    let currentRuns = [];
    let fallback2D = false;
    let yaw = 0.4;

    function draw() {
      const t = theme();
      const W = canvas.width;
      const H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = t.bg;
      ctx.fillRect(0, 0, W, H);

      if (!currentRuns.length) {
        ctx.fillStyle = t.text;
        ctx.font = "13px system-ui, sans-serif";
        ctx.fillText("Idle: 0 active or recorded jobs (no decorative nodes rendered).", 20, H / 2);
        if (readoutEl) readoutEl.textContent = "Idle: 0 active or recorded jobs.";
        return;
      }

      const colorFor = {
        QUEUED: t.queue,
        INITIALIZING: t.accent,
        RUNNING: t.warn,
        EVALUATING: t.accent,
        COMPLETED: t.ok,
        FAILED: t.err,
        CANCELLED: t.err,
      };

      const counts = {};
      for (const s of states) counts[s] = 0;
      for (const r of currentRuns) counts[r.state] = (counts[r.state] || 0) + 1;

      if (fallback2D) {
        const barW = (W - 60) / states.length;
        states.forEach((st, idx) => {
          const x = 30 + idx * barW;
          const cnt = counts[st];
          const h = Math.min(H - 90, cnt * 2.2);
          ctx.fillStyle = colorFor[st];
          ctx.fillRect(x + 8, H - 50 - h, barW - 16, Math.max(2, h));
          ctx.fillStyle = t.text;
          ctx.font = "10px system-ui, sans-serif";
          ctx.fillText(st.slice(0, 6), x + 8, H - 32);
          ctx.fillText(String(cnt), x + 16, H - 56 - h);
        });
        return;
      }

      // Arrange real state hubs in a 3D ring; render real run nodes around non-empty hubs
      const hubPos = {};
      states.forEach((st, i) => {
        const ang = (i / states.length) * Math.PI * 2;
        const p = project3D(Math.cos(ang) * 0.55, 0.0, Math.sin(ang) * 0.55, yaw, 0.42, 1.0, W, H);
        hubPos[st] = p;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, counts[st] > 0 ? 11 : 6, 0, Math.PI * 2);
        ctx.fillStyle = colorFor[st];
        ctx.globalAlpha = counts[st] > 0 ? 0.9 : 0.25;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = t.text;
        ctx.font = "10px system-ui, sans-serif";
        ctx.fillText(`${st} (${counts[st]})`, p.sx - 24, p.sy + 20);
      });

      // Render real individual active jobs + capped terminal sample directly tied to real records
      const activeRuns = currentRuns.filter((r) => ["QUEUED", "INITIALIZING", "RUNNING", "EVALUATING", "FAILED", "CANCELLED"].includes(r.state));
      activeRuns.forEach((r, idx) => {
        const hub = hubPos[r.state];
        if (!hub) return;
        const ang = idx * 1.4;
        const nx = hub.sx + Math.cos(ang) * 22;
        const ny = hub.sy - 18 + Math.sin(ang) * 12;
        ctx.strokeStyle = colorFor[r.state];
        ctx.beginPath();
        ctx.moveTo(hub.sx, hub.sy);
        ctx.lineTo(nx, ny);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(nx, ny, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = colorFor[r.state];
        ctx.fill();
      });

      ctx.fillStyle = t.text;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(`3D Live Computational Activity (${currentRuns.length} real jobs tracked)`, 14, 20);
      if (readoutEl) {
        readoutEl.textContent = states.map((s) => `${s}: ${counts[s]}`).join(" · ");
      }
    }

    canvas.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") { yaw -= 0.15; draw(); }
      else if (e.key === "ArrowRight") { yaw += 0.15; draw(); }
    });

    return {
      update(runs) { currentRuns = runs || []; draw(); },
      setFallback2D(flag) { fallback2D = !!flag; draw(); },
    };
  }

  window.GC2Viz3D = { initUniverse3D, initActivity3D };
})();
