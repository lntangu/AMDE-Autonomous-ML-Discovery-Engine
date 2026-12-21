"use strict";

(function () {
  const state = {
    overview: null,
    leaderboards: null,
    competitors: [],
    datasets: [],
    runs: [],
    events: [],
    evidence: null,
    streamPaused: false,
    lastSeq: 0,
    viz2dMode: "ci",
    universeCtrl: null,
    activityCtrl: null,
    snapshotFallback: false,
    lastApiSuccessMs: 0,
    cluster: null,
    demoMode: (typeof window !== "undefined" && new URLSearchParams(window.location.search).get("officiality") === "demo"),
  };

  function getApiBase() {
    if (typeof window !== "undefined" && typeof window.GC2_API_BASE === "string" && window.GC2_API_BASE.trim()) {
      return window.GC2_API_BASE.trim().replace(/\/+$/, "");
    }
    if (typeof window !== "undefined" && window.location && /^(127\.0\.0\.1|localhost|\[::1\])$/.test(window.location.hostname)) {
      if (window.location.port === "8052") {
        const host = window.location.hostname === "[::1]" ? "127.0.0.1" : window.location.hostname;
        return `http://${host}:8787`;
      }
      return "";
    }
    const meta = document.querySelector('meta[name="gc2-api-base"]');
    const content = meta ? (meta.getAttribute("content") || "").trim() : "";
    return content ? content.replace(/\/+$/, "") : "";
  }

  function apiUrl(path) {
    const base = getApiBase();
    let full = base ? `${base}${path}` : path;
    if (state.demoMode && !full.includes("officiality=")) {
      full += (full.includes("?") ? "&" : "?") + "officiality=demo";
    }
    return full;
  }

  function el(tag, text, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearNode(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  async function fetchJson(url) {
    const resp = await fetch(url, { headers: { Accept: "application/json" } });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
    return resp.json();
  }

  function openInspector(title, obj) {
    const dialog = document.getElementById("json-inspector-dialog");
    const titleEl = document.getElementById("inspector-title");
    const preEl = document.getElementById("json-inspector-pre");
    titleEl.textContent = title;
    preEl.textContent = JSON.stringify(obj, null, 2);
    dialog.showModal();
  }

  function setupDialogFallbacks() {
    const dialog = document.getElementById("json-inspector-dialog");
    if (!dialog) return;
    dialog.addEventListener("close", () => { dialog.returnValue = ""; });
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      let pressedOutside = false;
      const outside = (e) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      dialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e); });
      dialog.addEventListener("pointerup", (e) => { if (pressedOutside && outside(e)) dialog.close(); });
    }
  }

  function setupTabs() {
    const tabs = Array.from(document.querySelectorAll('.nav-tab[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('.view-panel[role="tabpanel"]'));
    tabs.forEach((tab) => {
      tab.tabIndex = tab.getAttribute("aria-selected") === "true" ? 0 : -1;
    });

    function activate(viewName) {
      tabs.forEach((tab) => {
        const match = tab.dataset.view === viewName;
        tab.setAttribute("aria-selected", match ? "true" : "false");
        tab.tabIndex = match ? 0 : -1;
      });
      panels.forEach((p) => {
        p.hidden = p.id !== `view-${viewName}`;
      });
      if (viewName === "statistics") renderStatisticsView();
      if (viewName === "3d") render3DView();
    }

    tabs.forEach((tab, idx) => {
      tab.addEventListener("click", () => activate(tab.dataset.view));
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          const next = tabs[(idx + 1) % tabs.length];
          next.focus();
          activate(next.dataset.view);
        } else if (e.key === "ArrowLeft") {
          const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
          prev.focus();
          activate(prev.dataset.view);
        }
      });
    });
  }

  function setupSortableTable() {
    const table = document.getElementById("leaderboard-table");
    const status = document.getElementById("leaderboard-status");
    const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });
    if (!table) return;

    function sortBy(button) {
      const th = button.closest("th");
      const tbody = table.tBodies[0];
      if (!th || !tbody) return;
      const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
      for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
      th.setAttribute("aria-sort", direction);

      const idx = th.cellIndex;
      const type = th.dataset.type || "text";
      const factor = direction === "ascending" ? 1 : -1;
      const rows = Array.from(tbody.rows).sort((a, b) => {
        const va = a.cells[idx].dataset.value ?? a.cells[idx].textContent.trim();
        const vb = b.cells[idx].dataset.value ?? b.cells[idx].textContent.trim();
        if (type === "number") return factor * (Number(va) - Number(vb));
        return factor * collator.compare(va, vb);
      });
      for (const row of rows) {
        if (typeof tbody.moveBefore === "function") tbody.moveBefore(row, null);
        else tbody.appendChild(row);
      }
      status.textContent = `Sorted by ${button.textContent.trim()}, ${direction}, ${rows.length} rows`;
    }

    table.addEventListener("command", (e) => {
      if (e.command === "--sort") sortBy(e.source);
    });
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      table.tHead.querySelectorAll('button[command="--sort"]').forEach((btn) => {
        btn.addEventListener("click", () => sortBy(btn));
      });
    }
  }

  function renderOverview() {
    const ov = state.overview || {};
    const banner = document.getElementById("officiality-banner");
    const badge = document.getElementById("officiality-badge");
    const bText = document.getElementById("officiality-text");
    const off = ov.officiality || "DEMO_NON_OFFICIAL";
    if (state.snapshotFallback) {
      badge.textContent = "OFFLINE — STATIC DEMO SNAPSHOT";
      bText.textContent = "Live backend API unreachable. Showing cached static DEMO snapshot only (not live competition telemetry).";
    } else if (off === "OFFICIAL_SANDBOXED") {
      const st = ov.campaign_status || "RUNNING";
      badge.textContent = `OFFICIAL_SANDBOXED — ${st}`;
      bText.textContent = st === "RUNNING"
        ? "OFFICIAL_SANDBOXED competition is RUNNING. Verified standings update from trusted Referee evaluations."
        : "OFFICIAL_SANDBOXED competition is OFFICIALLY_OPENED. Waiting for initial task execution.";
    } else if (off === "NO_OFFICIAL_RUNS_RECORDED") {
      badge.textContent = "OFFICIAL MODE — AWAITING RUNS";
      bText.textContent = "Official mode active. No official sandboxed runs have been recorded yet.";
    } else {
      badge.textContent = "DEMO — NON-OFFICIAL";
      bText.textContent = "Viewing development qualification slice. Demo records never enter official Global Championship II standings.";
    }
    banner.dataset.officiality = off;

    document.getElementById("kpi-eligible").textContent = String(ov.eligible_systems ?? "—");
    const execEntrants = new Set(
      state.runs.filter((r) => ["INITIALIZING", "RUNNING", "EVALUATING", "QUEUED"].includes(r.state)).map((r) => r.entrant_id)
    );
    const scoredEntrants = new Set(
      state.runs.filter((r) => r.state === "COMPLETED" && r.referee_evaluated !== false).map((r) => r.entrant_id)
    );
    const execCount = typeof ov.executing_entrants === "number" ? ov.executing_entrants : execEntrants.size;
    const scoredCount = typeof ov.scored_entrants === "number" ? ov.scored_entrants : scoredEntrants.size;
    const elSub = document.getElementById("kpi-eligible-sub");
    if (elSub) {
      elSub.textContent = `${ov.total_registered_systems ?? 22} registered · ${execCount} running · ${scoredCount} scored`;
    }
    document.getElementById("kpi-running").textContent = String(ov.running_jobs ?? "—");
    document.getElementById("kpi-queued").textContent = String(ov.queued_jobs ?? "—");
    document.getElementById("kpi-completed").textContent = String(ov.completed_jobs ?? "—");
    document.getElementById("kpi-failed").textContent = String(ov.failed_jobs ?? "—");
    document.getElementById("kpi-budget").textContent = `${ov.total_recorded_runs ?? 0} / ${ov.max_budget ?? 1367}`;
    document.getElementById("last-update-label").textContent = `Campaign: ${ov.campaign_id || "none"} · Last update: ${ov.last_update_utc || "—"}`;

    const lb = state.leaderboards || {};
    const overallRows = (lb.leaderboards && lb.leaderboards.overall_complete_automl) || [];
    const pqRows = (lb.leaderboards && lb.leaderboards.predictive_quality) || [];
    const isProvisional = (lb.verdict || "INCOMPLETE") === "INCOMPLETE"
      || Boolean(lb.provisional)
      || Boolean(lb.provisional_ranking_mode)
      || overallRows.some((r) => r && r.composite_complete === false);
    const provBadge = document.getElementById("provisional-status-badge");
    if (provBadge) {
      provBadge.hidden = !isProvisional;
      provBadge.textContent = "PROVISIONAL — NOT FINAL";
    }
    const overallOpt = document.getElementById("opt-overall-board");
    if (overallOpt) {
      overallOpt.textContent = isProvisional
        ? "Overall Composite — Provisional / Incomplete"
        : "Overall Complete AutoML";
    }
    const pqOpt = document.querySelector("#board-select option[value='predictive_quality']");
    if (pqOpt) {
      pqOpt.textContent = isProvisional
        ? "Predictive Quality (Provisional — Common Cohort)"
        : "Predictive Quality";
    }
    const verdictBox = document.getElementById("overview-verdict-box");
    const analysisStatus = lb.analysis_status ? ` [${lb.analysis_status}]` : "";
    const provPrefix = isProvisional ? "PROVISIONAL — NOT FINAL · " : "";
    verdictBox.textContent = `${provPrefix}${lb.verdict || "INCOMPLETE"}${analysisStatus} — ${lb.reason || "Awaiting runs"}`;

    const cc = lb.common_cohort || {};
    const ovTitle = document.getElementById("ov-standings-title");
    if (ovTitle) {
      ovTitle.textContent = isProvisional
        ? "Provisional Predictive Quality Standings (Common Cohort — NOT FINAL)"
        : "Final Overall Complete AutoML Standings";
    }
    const ovCohortSum = document.getElementById("ov-cohort-summary");
    if (ovCohortSum) {
      const dsCnt = cc.common_dataset_count ?? 0;
      const sdCnt = cc.common_seed_count ?? 0;
      const cStatus = cc.statistical_status || (isProvisional ? "EXPLORATORY_INSUFFICIENT_COHORT" : "SUFFICIENT_CONFIRMATORY");
      const excl = cc.excluded_partial_runs ?? 0;
      ovCohortSum.textContent = isProvisional
        ? `PROVISIONAL — NOT FINAL · Common Cohort: ${dsCnt} dataset(s) × ${sdCnt} seed(s) (${cStatus}) · Partial runs excluded from rank: ${excl}`
        : `FINAL CONFIRMATORY · All ${dsCnt} datasets verified (${cStatus})`;
    }

    const tbody = document.getElementById("overview-standings-tbody");
    clearNode(tbody);
    const displayRows = isProvisional ? (pqRows.length ? pqRows : overallRows) : overallRows;
    displayRows.forEach((row) => {
      const tr = document.createElement("tr");
      const entRuns = state.runs.filter((r) => r.entrant_id === row.entrant_id);
      const isExec = entRuns.some((r) => ["INITIALIZING", "RUNNING", "EVALUATING", "QUEUED"].includes(r.state));
      const validTotal = Number(row.valid_completed_runs ?? row.valid_runs ?? 0);
      const commonValid = Number(row.common_valid_runs ?? row.valid_runs ?? 0);
      const failCnt = Number(row.failures ?? 0);
      const pendCnt = Number(row.pending_executions ?? row.pending_datasets ?? 0);
      const statusBadge = isExec
        ? `EXECUTING (${validTotal} total)`
        : row.status === "NO_COMMON_COHORT"
          ? `PARTIAL ONLY (${validTotal})`
          : validTotal > 0
            ? `SCORED (${validTotal})`
            : (failCnt > 0 ? `FAILED (${failCnt})` : "QUEUED (0)");
      tr.appendChild(el("td", row.rank));
      tr.appendChild(el("td", row.entrant_id));
      tr.appendChild(el("td", statusBadge));
      tr.appendChild(el("td", typeof row.mean_score === "number" ? row.mean_score.toFixed(4) : "—"));
      const cohortText = `${row.common_dataset_count ?? 0}d × ${row.common_seed_count ?? 0}s (${commonValid} ok)`;
      tr.appendChild(el("td", cohortText));
      const partialScore = typeof row.partial_coverage_mean_score === "number"
        ? row.partial_coverage_mean_score.toFixed(3)
        : "—";
      const partialText = `${row.partial_coverage_valid_runs ?? validTotal} ok (${row.partial_coverage_datasets ?? 0}d, ${partialScore}) / ${pendCnt} pend`;
      tr.appendChild(el("td", partialText));
      tr.appendChild(el("td", typeof row.mean_rank === "number" ? row.mean_rank.toFixed(2) : "—"));
      const covPct = typeof row.coverage_pct === "number" ? `${row.coverage_pct.toFixed(1)}%` : `${((row.completion_rate || 0) * 100).toFixed(1)}%`;
      tr.appendChild(el("td", covPct));
      tbody.appendChild(tr);
    });
  }

  function renderLiveCenter() {
    const clusterBox = document.getElementById("live-cluster-box");
    const workersGrid = document.getElementById("live-workers-grid");
    if (clusterBox && workersGrid) {
      clearNode(workersGrid);
      const cl = state.cluster;
      if (!cl) {
        clusterBox.textContent = "Cluster telemetry unavailable in static snapshot mode.";
      } else {
        const tc = cl.task_counts || {};
        const d1Limit = cl.d1_free_tier_limit_bytes || 524288000;
        const d1Kb = ((cl.evidence_blobs_bytes || 0) / 1024).toFixed(1);
        clusterBox.textContent =
          `Officiality: ${cl.officiality || "OFFICIAL_SANDBOXED"} · Workers: ${(cl.workers || []).length} · ` +
          `Tasks: Q=${tc.QUEUED ?? 0} L=${tc.LEASED ?? 0} R=${tc.RUNNING ?? 0} C=${tc.COMPLETED ?? 0} F=${tc.FAILED ?? 0} · ` +
          `Throughput: ${cl.measured_tasks_per_hour ?? 0} tasks/hr · D1 Blobs: ${d1Kb} KiB / 512,000 KiB`;
        const wList = cl.workers || [];
        if (!wList.length) {
          workersGrid.appendChild(el("p", "No federated workers registered yet.", "muted"));
        } else {
          wList.forEach((w) => {
            const card = el("article", null, "card");
            card.appendChild(el("strong", `${w.worker_id} (${w.provider})`));
            card.appendChild(el("div", `Runtime: ${w.runtime_qualification} · Auth: ${w.official_auth}`, "muted"));
            card.appendChild(el("div", `Slots: ${w.max_concurrency} (${w.vcpu_count} vCPU / ${w.available_ram_gb} GiB) · Status: ${w.status}`, "muted"));
            card.appendChild(el("div", `Last heartbeat: ${w.last_heartbeat_utc}`, "muted"));
            workersGrid.appendChild(card);
          });
        }
      }
    }

    const grid = document.getElementById("live-jobs-grid");
    clearNode(grid);
    const active = state.runs.filter((r) => ["QUEUED", "INITIALIZING", "RUNNING", "EVALUATING"].includes(r.state));
    if (!active.length) {
      grid.appendChild(el("p", "No currently active or queued jobs.", "muted"));
    } else {
      active.forEach((r) => {
        const card = el("article", null, "card");
        card.appendChild(el("strong", `${r.entrant_id} · ${r.dataset_id}`));
        card.appendChild(el("div", `State: ${r.execution_stage_label} (seed ${r.seed})`, "muted"));
        card.appendChild(el("div", `Worker: ${r.worker_id} · CPU: ${r.cpu_pct}% · RAM: ${r.peak_rss_mb} MiB · Elapsed: ${r.train_time_s}s / ${r.budget_s}s`, "muted"));
        grid.appendChild(card);
      });
    }

    const feed = document.getElementById("live-event-feed");
    clearNode(feed);
    const q = (document.getElementById("event-search").value || "").toLowerCase();
    const st = document.getElementById("event-state-filter").value;
    const filtered = state.events.filter((ev) => {
      if (st && ev.state !== st) return false;
      if (q) {
        const hay = `${ev.timestamp_utc} ${ev.run_id} ${ev.entrant_id} ${ev.dataset_id} ${ev.event_type} ${ev.state}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    filtered.slice(-100).reverse().forEach((ev) => {
      const line = `[${ev.timestamp_utc}] [${ev.run_id}] [${ev.entrant_id}] [${ev.dataset_id}] [${ev.event_type}] [${ev.state}] (${ev.officiality})`;
      feed.appendChild(el("li", line));
    });
  }

  function renderLeaderboard() {
    const boardKey = document.getElementById("board-select").value;
    const lb = state.leaderboards || {};
    const rows = (lb.leaderboards && lb.leaderboards[boardKey]) || [];
    const tbody = document.getElementById("leaderboard-tbody");
    clearNode(tbody);
    const verLabel = lb.officiality === "OFFICIAL_SANDBOXED" ? "OFFICIAL_SANDBOXED" : "DEMO — NON-OFFICIAL";

    const isProvisional = (lb.verdict || "INCOMPLETE") === "INCOMPLETE"
      || Boolean(lb.provisional)
      || Boolean(lb.provisional_ranking_mode);
    const cohortBanner = document.getElementById("leaderboard-cohort-banner");
    if (cohortBanner) {
      const cc = lb.common_cohort || {};
      const ver = lb.ranking_implementation_version || cc.ranking_implementation_version || "2.1.0-common-cohort";
      const dsCnt = cc.common_dataset_count ?? 0;
      const sdCnt = cc.common_seed_count ?? 0;
      const cellCnt = cc.common_cell_count ?? 0;
      const excl = cc.excluded_partial_runs ?? 0;
      const statStatus = cc.statistical_status || (isProvisional ? "EXPLORATORY_INSUFFICIENT_COHORT" : "SUFFICIENT_CONFIRMATORY");
      cohortBanner.textContent = isProvisional
        ? `PROVISIONAL — NOT FINAL (Impl: ${ver}) · Common Cohort: ${dsCnt} dataset(s) × ${sdCnt} seed(s) = ${cellCnt} shared cells (${statStatus}) · Queued/unscheduled runs excluded from failure & pairwise losses · Partial runs excluded from rank: ${excl}`
        : `FINAL OFFICIAL STANDINGS (Impl: ${ver}) · ${statStatus} · Common Cohort: ${dsCnt} dataset(s) × ${sdCnt} seed(s)`;
    }

    const sumEl = document.getElementById("leaderboard-summary");
    if (sumEl) {
      const compStatus = (rows[0] && rows[0].composite_status) ? ` · Composite: ${rows[0].composite_status}` : "";
      const miss = (rows[0] && Array.isArray(rows[0].missing_components) && rows[0].missing_components.length)
        ? ` (missing: ${rows[0].missing_components.join(", ")})`
        : "";
      const provTag = isProvisional ? "PROVISIONAL — NOT FINAL · " : "";
      sumEl.textContent = `${provTag}Board: ${boardKey} · Verdict: ${lb.verdict || "UNKNOWN"}${compStatus}${miss} · Common-cohort ranked (cohort percentile viz-only)`;
    }

    rows.forEach((r) => {
      const tr = document.createElement("tr");
      const scoreVal = r.composite_score !== undefined ? r.composite_score : r.mean_score;
      const skillVal = typeof r.mean_score === "number" ? r.mean_score : null;
      const cRank = el("td", r.rank); cRank.dataset.value = String(r.rank);
      const cEnt = el("td", r.entrant_id); cEnt.dataset.value = r.entrant_id;
      const cMR = el("td", typeof r.mean_rank === "number" ? r.mean_rank.toFixed(3) : "—"); cMR.dataset.value = String(r.mean_rank ?? 99);
      const provContribText = typeof r.provisional_weighted_contribution === "number"
        ? `partial composite ${r.provisional_weighted_contribution.toFixed(4)} @ ${Math.round((r.available_weight_coverage || 0) * 100)}% · `
        : "";
      const scoreText = typeof scoreVal === "number"
        ? (typeof r.viz_cohort_percentile === "number" ? `${scoreVal.toFixed(4)} (viz p${Math.round(r.viz_cohort_percentile * 100)})` : scoreVal.toFixed(4))
        : (skillVal !== null
          ? `Composite N/A (skill ${skillVal.toFixed(4)} · ${provContribText}${r.composite_status || "INCOMPLETE_COMPONENTS"})`
          : `— (${provContribText}${r.composite_status || r.status || "INCOMPLETE"})`);
      const sortScore = typeof scoreVal === "number"
        ? scoreVal
        : (skillVal !== null ? skillVal : (typeof r.provisional_weighted_contribution === "number" ? r.provisional_weighted_contribution : -999));
      const cSc = el("td", scoreText); cSc.dataset.value = String(sortScore);
      const ciText = typeof r.ci_low === "number" ? `[${r.ci_low.toFixed(3)}, ${r.ci_high.toFixed(3)}]` : "—";
      const cCi = el("td", ciText);
      const bt = r.bradley_terry_rating ?? 1500;
      const cBt = el("td", Number(bt).toFixed(1)); cBt.dataset.value = String(bt);
      const compPct = ((r.completion_rate ?? 0) * 100).toFixed(1);
      const pendText = r.pending_executions !== undefined ? `, ${r.pending_executions} pend` : "";
      const cComp = el("td", `${compPct}% (${r.failures ?? 0} fail${pendText})`); cComp.dataset.value = String(r.completion_rate ?? 0);
      const covVal = typeof r.all_stage_coverage_pct === "number"
        ? r.all_stage_coverage_pct
        : (typeof r.coverage_pct === "number" ? r.coverage_pct : ((r.dataset_coverage ?? 0) * 100));
      const partMean = typeof r.partial_coverage_mean_score === "number" ? r.partial_coverage_mean_score.toFixed(3) : "—";
      const allStageValid = r.valid_completed_runs ?? r.valid_runs ?? 0;
      const stageBDatasets = r.partial_coverage_datasets ?? r.valid_datasets ?? 0;
      const covText = `${covVal.toFixed(1)}% (${allStageValid} all-stage valid; Stage B ${stageBDatasets}d, mean ${partMean})`;
      const cCov = el("td", covText); cCov.dataset.value = String(covVal);
      const tMean = r.mean_train_time_s ?? 0;
      const cTime = el("td", Number(tMean).toFixed(2)); cTime.dataset.value = String(tMean);
      const basisTag = r.ranking_basis || (isProvisional ? "COMMON_EXECUTED_COHORT" : "FINAL_CONFIRMATORY");
      const labelOut = isProvisional
        ? `${verLabel} · PROVISIONAL (${basisTag})`
        : (r.composite_status ? `${verLabel} · ${r.composite_status}` : verLabel);
      const cVer = el("td", labelOut);

      tr.append(cRank, cEnt, cMR, cSc, cCi, cBt, cComp, cCov, cTime, cVer);
      tbody.appendChild(tr);
    });
  }

  function renderCompetitors() {
    const grid = document.getElementById("competitors-grid");
    clearNode(grid);
    const track = document.getElementById("track-filter").value;
    const list = state.competitors.filter((c) => !track || c.track === track);
    list.forEach((c) => {
      const card = el("article", null, "card");
      card.appendChild(el("h3", `${c.display_name} (${c.entrant_id})`));
      card.appendChild(el("div", `Track: ${c.track} · Eligibility: ${c.eligibility_status}`, "muted"));
      const entRuns = state.runs.filter((r) => r.entrant_id === c.entrant_id);
      const activeRun = entRuns.find((r) => ["INITIALIZING", "RUNNING", "EVALUATING", "QUEUED"].includes(r.state));
      const scoredCount = entRuns.filter((r) => r.state === "COMPLETED" && r.referee_evaluated !== false).length;
      const liveState = c.eligibility_status !== "ELIGIBLE"
        ? `EXCLUDED (${c.eligibility_status})`
        : activeRun
          ? `EXECUTING (${activeRun.dataset_id}) · ${scoredCount} Referee-scored`
          : scoredCount > 0
            ? `SCORED (${scoredCount} official Referee runs)`
            : "ELIGIBLE / QUEUED (awaiting execution slot)";
      card.appendChild(el("div", `Execution State: ${liveState}`, "muted"));
      card.appendChild(el("div", `Version: ${c.pinned_version} · License: ${c.license_spdx} · Python: ${c.python_requires}`, "muted"));
      card.appendChild(el("p", c.eligibility_rationale));
      const btn = el("button", "Inspect JSON", "btn btn-sm");
      btn.type = "button";
      btn.addEventListener("click", () => openInspector(`Competitor: ${c.entrant_id}`, c));
      card.appendChild(btn);
      grid.appendChild(card);
    });
  }

  function renderDatasets() {
    const tbody = document.getElementById("datasets-tbody");
    clearNode(tbody);
    const st = document.getElementById("dataset-stage-filter").value;
    state.datasets.filter((d) => !st || d.stage === st).forEach((d) => {
      const tr = document.createElement("tr");
      tr.append(
        el("td", d.dataset_id),
        el("td", d.stage),
        el("td", d.category),
        el("td", d.task_type),
        el("td", d.primary_metric),
        el("td", d.split_kind || "iid"),
        el("td", d.tier || "medium"),
        el("td", `${d.source_suite || d.source || "OpenML"} (${d.external_id})`)
      );
      tbody.appendChild(tr);
    });
  }

  function renderRuns() {
    const tbody = document.getElementById("runs-tbody");
    clearNode(tbody);
    const st = document.getElementById("run-state-filter").value;
    state.runs.filter((r) => !st || st === "ALL" || r.state === st).slice(0, 100).forEach((r) => {
      const tr = document.createElement("tr");
      const btnCell = document.createElement("td");
      const btn = el("button", "Inspect JSON", "btn btn-sm");
      btn.type = "button";
      btn.addEventListener("click", () => openInspector(`Run: ${r.run_id}`, r));
      btnCell.appendChild(btn);

      tr.append(
        el("td", r.run_id),
        el("td", r.entrant_id),
        el("td", r.dataset_id),
        el("td", r.stage),
        el("td", r.seed),
        el("td", r.state),
        el("td", typeof r.score === "number" ? r.score.toFixed(4) : "—"),
        el("td", typeof r.train_time_s === "number" ? r.train_time_s.toFixed(2) : "—"),
        btnCell
      );
      tbody.appendChild(tr);
    });
  }

  function renderStatisticsView() {
    const lb = state.leaderboards || {};
    const pq = (lb.leaderboards && lb.leaderboards.predictive_quality) || [];
    const tooltipEl = document.getElementById("pareto-tooltip");
    if (window.GC2Viz2D) {
      window.GC2Viz2D.renderPareto2D(document.getElementById("canvas-pareto-2d"), pq, (row) => {
        tooltipEl.textContent = `${row.entrant_id}: Norm.Score=${Number(row.mean_score).toFixed(4)}, MeanTime=${Number(row.mean_train_time_s).toFixed(2)}s, BT=${row.bradley_terry_rating}`;
      });
      window.GC2Viz2D.renderCIChart2D(document.getElementById("canvas-ci-2d"), pq, state.viz2dMode);
    }

    const tbody = document.getElementById("stats-tbody");
    clearNode(tbody);
    const pw = lb.pairwise_vs_leader || {};
    Object.entries(pw).forEach(([opp, d]) => {
      const tr = document.createElement("tr");
      tr.append(
        el("td", opp),
        el("td", d.n_units),
        el("td", typeof d.mean_diff === "number" ? d.mean_diff.toFixed(4) : "—"),
        el("td", typeof d.ci_low === "number" ? `[${d.ci_low.toFixed(3)}, ${d.ci_high.toFixed(3)}]` : "—"),
        el("td", typeof d.p_value === "number" ? d.p_value.toFixed(4) : "—"),
        el("td", typeof d.p_adjusted === "number" ? d.p_adjusted.toFixed(4) : "—"),
        el("td", typeof d.wilcoxon_p === "number" ? d.wilcoxon_p.toFixed(4) : "—"),
        el("td", typeof d.rank_gap === "number" ? d.rank_gap.toFixed(3) : "—"),
        el("td", d.significant ? "YES" : "NO")
      );
      tbody.appendChild(tr);
    });
  }

  function render3DView() {
    const lb = state.leaderboards || {};
    const overall = (lb.leaderboards && lb.leaderboards.overall_complete_automl) || [];
    const points = overall.map((r) => {
      const comps = r.components || {};
      const xRaw = comps.predictive_quality ?? r.mean_score ?? null;
      const yRaw = comps.compute_efficiency ?? null;
      const zRaw = comps.generalization ?? null;
      const relRaw = comps.reliability ?? r.completion_rate ?? null;
      return {
        entrant_id: r.entrant_id,
        xRaw: typeof xRaw === "number" && Number.isFinite(xRaw) ? xRaw : null,
        yRaw: typeof yRaw === "number" && Number.isFinite(yRaw) ? yRaw : null,
        zRaw: typeof zRaw === "number" && Number.isFinite(zRaw) ? zRaw : null,
        relRaw: typeof relRaw === "number" && Number.isFinite(relRaw) ? relRaw : null,
        x: typeof xRaw === "number" && Number.isFinite(xRaw) ? xRaw : null,
        y: typeof yRaw === "number" && Number.isFinite(yRaw) ? yRaw : null,
        z: typeof zRaw === "number" && Number.isFinite(zRaw) ? zRaw : null,
      };
    });
    const plottable = points.filter((p) => p.x !== null && p.y !== null && p.z !== null);

    const sel = document.getElementById("universe-select");
    if (sel.options.length <= 1 && plottable.length) {
      plottable.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.entrant_id;
        opt.textContent = p.entrant_id;
        sel.appendChild(opt);
      });
    }

    if (!state.universeCtrl && window.GC2Viz3D) {
      state.universeCtrl = window.GC2Viz3D.initUniverse3D(
        document.getElementById("canvas-universe-3d"),
        plottable,
        document.getElementById("universe-readout")
      );
      state.activityCtrl = window.GC2Viz3D.initActivity3D(
        document.getElementById("canvas-activity-3d"),
        document.getElementById("activity-readout")
      );
    }
    if (state.universeCtrl) {
      state.universeCtrl.update(plottable, sel.value);
      const omitted = points.length - plottable.length;
      if (omitted > 0 && !sel.value) {
        const ro = document.getElementById("universe-readout");
        if (ro) ro.textContent = `Showing ${plottable.length} systems with complete 3D coordinates (${omitted} omitted due to missing components).`;
      }
    }
    if (state.activityCtrl) state.activityCtrl.update(state.runs);

    const tbody = document.getElementById("viz3d-tbody");
    clearNode(tbody);
    points.forEach((p) => {
      const tr = document.createElement("tr");
      tr.append(
        el("td", p.entrant_id),
        el("td", p.xRaw !== null ? p.xRaw.toFixed(4) : "—"),
        el("td", p.yRaw !== null ? p.yRaw.toFixed(4) : "—"),
        el("td", p.zRaw !== null ? p.zRaw.toFixed(4) : "—"),
        el("td", p.relRaw !== null ? `${(p.relRaw * 100).toFixed(1)}%` : "—")
      );
      tbody.appendChild(tr);
    });
  }

  function renderEvidence() {
    const ev = state.evidence || {};
    const chainBox = document.getElementById("evidence-chain-box");
    const chain = ev.event_chain || {};
    chainBox.textContent = `Event Hash Chain: ${chain.valid ? "VERIFIED" : "UNVERIFIED"} · Events: ${chain.checked_events ?? 0} · Head: ${(chain.head_hash || "").slice(0, 16)}...`;

    const container = document.getElementById("evidence-bundles-list");
    clearNode(container);
    (ev.bundles || []).forEach((b) => {
      const card = el("article", null, "card mt-md");
      card.appendChild(el("strong", `${b.bundle_id} (${b.officiality})`));
      card.appendChild(el("div", `Verified: ${b.verified} · Result SHA-256: ${b.result_hash}`, "muted"));
      const btnRow = el("div", null, "btn-row mt-md");
      const btnInspect = el("button", "Inspect Bundle JSON", "btn btn-sm");
      btnInspect.type = "button";
      btnInspect.addEventListener("click", () => openInspector(`Evidence Bundle: ${b.bundle_id}`, b));
      const btnVerify = el("button", "Verify Integrity", "btn btn-sm");
      btnVerify.type = "button";
      btnVerify.addEventListener("click", async () => {
        try {
          const rep = await fetchJson(apiUrl(`/api/v2/evidence/${encodeURIComponent(b.bundle_id)}/verify`));
          openInspector(`Live Verification: ${b.bundle_id}`, rep);
        } catch (err) {
          openInspector(`Static Verification Metadata: ${b.bundle_id}`, b.verification || { note: String(err) });
        }
      });
      btnRow.append(btnInspect, btnVerify);
      card.appendChild(btnRow);
      container.appendChild(card);
    });
  }

  function renderGovernanceExtras() {
    const panel = document.getElementById("historical-releases-panel");
    if (!panel) return;
    clearNode(panel);
    const hist = state.historical;
    const rel = state.releases;
    if (!hist && !rel) {
      panel.textContent = "Historical baseline: v7.1.1 (commit 7b033ec7e48f) · Read-only snapshot mode.";
      return;
    }
    const items = [];
    if (rel) {
      items.push(`Manifest SHA-256 entries: ${rel.sha256sums_entry_count ?? "N/A"}`);
      if (rel.baseline_release) {
        items.push(`Baseline: ${rel.baseline_release.tag} (${String(rel.baseline_release.commit || "").slice(0, 12)})`);
      }
    }
    if (hist && Array.isArray(hist.official_archives)) {
      items.push(`Immutable V1/V2/V2.1 archives: ${hist.official_archives.length}`);
    }
    panel.textContent = items.join(" · ");
  }

  function renderAll() {
    renderOverview();
    renderLiveCenter();
    renderLeaderboard();
    renderCompetitors();
    renderDatasets();
    renderRuns();
    renderStatisticsView();
    render3DView();
    renderEvidence();
    renderGovernanceExtras();
  }

  function connectSSE() {
    const pill = document.getElementById("sse-status-pill");
    if (typeof EventSource === "undefined") {
      pill.textContent = "Snapshot Mode";
      return;
    }
    const es = new EventSource(apiUrl(`/api/v2/events/stream?since_seq=${state.lastSeq}`));
    let reconnectTimer = null;
    es.onopen = () => {
      if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
      state.lastApiSuccessMs = Date.now();
      pill.textContent = "SSE Live";
      pill.className = "pill pill-ok";
    };
    const handleEvent = (e) => {
      if (state.streamPaused) return;
      try {
        const ev = JSON.parse(e.data);
        if (!state.events.some((x) => x.event_id === ev.event_id)) {
          state.events.push(ev);
          state.lastSeq = Math.max(state.lastSeq, ev.seq || 0);
          const idx = state.runs.findIndex((r) => r.run_id === ev.run_id);
          if (idx >= 0) {
            state.runs[idx] = {
              ...state.runs[idx],
              state: ev.state,
              execution_stage_label: ev.execution_stage_label || ev.state,
              updated_utc: ev.timestamp_utc,
            };
          } else {
            state.runs.unshift({
              run_id: ev.run_id,
              campaign_id: ev.campaign_id,
              officiality: ev.officiality,
              stage: ev.stage,
              entrant_id: ev.entrant_id,
              dataset_id: ev.dataset_id,
              task_type: ev.task_type,
              seed: ev.seed,
              state: ev.state,
              execution_stage_label: ev.execution_stage_label || ev.state,
              worker_id: ev.worker_id,
              train_time_s: ev.telemetry ? ev.telemetry.elapsed_s : 0,
              budget_s: ev.telemetry ? ev.telemetry.budget_s : 60,
              peak_rss_mb: ev.telemetry ? ev.telemetry.ram_mb : 0,
              cpu_pct: ev.telemetry ? ev.telemetry.cpu_pct : 0,
              updated_utc: ev.timestamp_utc,
            });
          }
          if (state.overview) {
            let running = 0, completed = 0, failed = 0;
            for (const r of state.runs) {
              if (r.state === "RUNNING" || r.state === "INITIALIZING" || r.state === "EVALUATING" || r.state === "QUEUED") running += 1;
              else if (r.state === "COMPLETED") completed += 1;
              else if (r.state === "FAILED" || r.state === "CANCELLED") failed += 1;
            }
            if (!state.cluster || !state.overview.scheduled_tasks_total) {
              state.overview.running_jobs = running;
              state.overview.completed_jobs = completed;
              state.overview.failed_jobs = failed;
              state.overview.total_recorded_runs = state.runs.length;
            }
            if (ev.timestamp_utc) state.overview.last_update_utc = ev.timestamp_utc;
          }
          renderLiveCenter();
          renderOverview();
          renderCompetitors();
          if (state.activityCtrl) state.activityCtrl.update(state.runs);
          if (["RUN_COMPLETED", "RUN_FAILED", "RUN_CANCELLED", "FIT_STARTED"].includes(ev.event_type)) {
            refreshLiveTelemetry();
          }
        }
      } catch (_) {}
    };
    ["RUN_QUEUED", "CONTAINER_INIT", "FIT_STARTED", "EVALUATION_STARTED", "RUN_COMPLETED", "RUN_FAILED", "RUN_CANCELLED", "HEARTBEAT"].forEach((t) => {
      es.addEventListener(t, handleEvent);
    });
    es.onerror = () => {
      if (!reconnectTimer) {
        reconnectTimer = setTimeout(() => {
          reconnectTimer = null;
          if (Date.now() - state.lastApiSuccessMs > 6000) {
            pill.textContent = "SSE Reconnecting";
            pill.className = "pill pill-warn";
          }
        }, 4500);
      }
    };
  }

  async function bootstrap() {
    setupDialogFallbacks();
    setupTabs();
    setupSortableTable();

    const boardSelect = document.getElementById("board-select");
    const initCsvLink = document.getElementById("export-csv-link");
    if (boardSelect && initCsvLink) {
      initCsvLink.href = apiUrl(`/api/v2/export/${encodeURIComponent(boardSelect.value)}.csv`);
      initCsvLink.download = `gc2_${boardSelect.value}.csv`;
    }
    boardSelect.addEventListener("change", () => {
      const bkey = document.getElementById("board-select").value;
      const csvLink = document.getElementById("export-csv-link");
      if (csvLink) {
        csvLink.href = apiUrl(`/api/v2/export/${encodeURIComponent(bkey)}.csv`);
        csvLink.download = `gc2_${bkey}.csv`;
      }
      renderLeaderboard();
    });
    const exportJsonBtn = document.getElementById("export-json-btn");
    if (exportJsonBtn) {
      exportJsonBtn.addEventListener("click", () => {
        const bkey = document.getElementById("board-select").value;
        const rows = (state.leaderboards && state.leaderboards.leaderboards && state.leaderboards.leaderboards[bkey]) || [];
        openInspector(`Leaderboard JSON: ${bkey}`, {
          board: bkey,
          officiality: state.leaderboards && state.leaderboards.officiality,
          verdict: state.leaderboards && state.leaderboards.verdict,
          standings: rows,
        });
      });
    }
    document.getElementById("track-filter").addEventListener("change", renderCompetitors);
    document.getElementById("dataset-stage-filter").addEventListener("change", renderDatasets);
    document.getElementById("run-state-filter").addEventListener("change", renderRuns);
    document.getElementById("event-search").addEventListener("input", renderLiveCenter);
    document.getElementById("event-state-filter").addEventListener("change", renderLiveCenter);
    document.getElementById("universe-select").addEventListener("change", render3DView);

    document.getElementById("live-pause-btn").addEventListener("click", (e) => {
      state.streamPaused = !state.streamPaused;
      e.target.textContent = state.streamPaused ? "Resume Stream" : "Pause Stream";
    });
    document.getElementById("viz2d-mode-btn").addEventListener("click", (e) => {
      state.viz2dMode = state.viz2dMode === "ci" ? "reliability" : "ci";
      e.target.textContent = state.viz2dMode === "ci" ? "Switch to Reliability vs Quality" : "Switch to 95% Bootstrap CIs";
      document.getElementById("viz2d-right-title").textContent =
        state.viz2dMode === "ci" ? "95% Clustered Bootstrap Confidence Intervals" : "Reliability vs Predictive Quality";
      renderStatisticsView();
    });
    document.getElementById("universe-fallback-btn").addEventListener("click", (e) => {
      const pressed = e.target.getAttribute("aria-pressed") === "true";
      e.target.setAttribute("aria-pressed", pressed ? "false" : "true");
      if (state.universeCtrl) state.universeCtrl.setFallback2D(!pressed);
    });
    document.getElementById("activity-fallback-btn").addEventListener("click", (e) => {
      const pressed = e.target.getAttribute("aria-pressed") === "true";
      e.target.setAttribute("aria-pressed", pressed ? "false" : "true");
      if (state.activityCtrl) state.activityCtrl.setFallback2D(!pressed);
    });
    document.getElementById("universe-reset-btn").addEventListener("click", () => {
      if (state.universeCtrl) state.universeCtrl.reset();
    });
    const motionBtn = document.getElementById("motion-toggle-btn");
    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reducedMotion && motionBtn) {
      motionBtn.setAttribute("aria-pressed", "true");
      motionBtn.textContent = "Resume Motion";
    }
    motionBtn.addEventListener("click", (e) => {
      const pressed = e.target.getAttribute("aria-pressed") === "true";
      e.target.setAttribute("aria-pressed", pressed ? "false" : "true");
      e.target.textContent = pressed ? "Pause Motion" : "Resume Motion";
      if (state.universeCtrl) state.universeCtrl.setMotionPaused(!pressed);
    });

    const modeBtn = document.getElementById("officiality-toggle-btn");
    if (modeBtn) {
      modeBtn.textContent = state.demoMode ? "Switch to Official Mode" : "View Demo Pilot";
      modeBtn.addEventListener("click", () => {
        const nextUrl = new URL(window.location.href);
        if (state.demoMode) nextUrl.searchParams.delete("officiality");
        else nextUrl.searchParams.set("officiality", "demo");
        window.location.assign(nextUrl.toString());
      });
    }

    const pill = document.getElementById("sse-status-pill");
    try {
      const [ov, lb, comp, ds, runs, evs, evid, hist, rel, cl] = await Promise.all([
        fetchJson(apiUrl("/api/v2/overview")),
        fetchJson(apiUrl("/api/v2/leaderboards")),
        fetchJson(apiUrl("/api/v2/competitors")),
        fetchJson(apiUrl("/api/v2/datasets")),
        fetchJson(apiUrl("/api/v2/runs?limit=200")),
        fetchJson(apiUrl("/api/v2/events?limit=200")),
        fetchJson(apiUrl("/api/v2/evidence")),
        fetchJson(apiUrl("/api/v2/historical")).catch(() => null),
        fetchJson(apiUrl("/api/v2/releases")).catch(() => null),
        fetchJson(apiUrl("/api/v2/cluster/status")).catch(() => null),
      ]);
      state.snapshotFallback = false;
      state.lastApiSuccessMs = Date.now();
      state.overview = ov;
      state.leaderboards = lb;
      state.competitors = comp.entrants || [];
      state.datasets = ds.datasets || [];
      state.runs = runs.runs || [];
      state.events = evs.events || [];
      state.evidence = evid;
      state.historical = hist;
      state.releases = rel;
      state.cluster = cl;
      state.lastSeq = state.events.reduce((m, x) => Math.max(m, x.seq || 0), 0);
      renderAll();
      connectSSE();
      setInterval(refreshLiveTelemetry, 15000);
    } catch (_) {
      // A demo snapshot must never be presented in official mode. When the
      // official API is unavailable, show an explicit empty INCOMPLETE view.
      state.snapshotFallback = true;
      if (state.demoMode) {
        const snap = await fetchJson("./data/demo_snapshot.json");
        state.overview = snap.overview;
        state.leaderboards = snap.leaderboards;
        state.competitors = snap.competitors || [];
        state.datasets = snap.datasets || [];
        state.runs = (snap.runs && snap.runs.runs) || [];
        state.events = snap.events || [];
        state.evidence = { bundles: snap.evidence || [], event_chain: snap.chain || {} };
        pill.textContent = "Disconnected — Demo Snapshot (Non-Official)";
      } else {
        state.overview = { officiality: "OFFICIAL_SANDBOXED", officiality_label: "OFFICIAL MODE — LIVE DATA UNAVAILABLE", campaign_id: "none", state_counts: {} };
        state.leaderboards = { officiality: "OFFICIAL_SANDBOXED", campaign_id: null, stage: "StageB", verdict: "INCOMPLETE", reason: "Live official control-plane data is unavailable.", leaderboards: { overall_complete_automl: [] } };
        state.competitors = [];
        state.datasets = [];
        state.runs = [];
        state.events = [];
        state.evidence = { bundles: [], event_chain: { valid: false, complete: false, checked_events: 0 } };
        pill.textContent = "Disconnected — Official Data Unavailable";
      }
      pill.className = "pill pill-warn";
      renderAll();
    }
  }

  let refreshInFlight = false;
  async function refreshLiveTelemetry() {
    if (refreshInFlight || state.snapshotFallback) return;
    refreshInFlight = true;
    try {
      const [ov, lb, runs, cl] = await Promise.all([
        fetchJson(apiUrl("/api/v2/overview")),
        fetchJson(apiUrl("/api/v2/leaderboards")),
        fetchJson(apiUrl("/api/v2/runs?limit=200")),
        fetchJson(apiUrl("/api/v2/cluster/status")).catch(() => null),
      ]);
      state.overview = ov;
      state.leaderboards = lb;
      state.runs = runs.runs || [];
      if (cl) state.cluster = cl;
      state.lastApiSuccessMs = Date.now();
      renderAll();
    } catch (_) {
    } finally {
      refreshInFlight = false;
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
