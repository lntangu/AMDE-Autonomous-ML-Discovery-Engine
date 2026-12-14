(function () {
  "use strict";

  let deferredInstallPrompt = null;
  const installBtn = document.getElementById("pwa-install-btn");
  const updateBanner = document.getElementById("sw-update-banner");
  const reloadBtn = document.getElementById("sw-reload-btn");

  window.addEventListener("beforeinstallprompt", function (e) {
    e.preventDefault();
    deferredInstallPrompt = e;
    if (installBtn) {
      installBtn.hidden = false;
    }
  });

  if (installBtn) {
    installBtn.addEventListener("click", async function () {
      if (!deferredInstallPrompt) return;
      deferredInstallPrompt.prompt();
      await deferredInstallPrompt.userChoice;
      deferredInstallPrompt = null;
      installBtn.hidden = true;
    });
  }

  let swReg = null;
  let reloading = false;
  if ("serviceWorker" in navigator) {
    let hadController = Boolean(navigator.serviceWorker.controller);
    navigator.serviceWorker.addEventListener("controllerchange", function () {
      if (!hadController) {
        hadController = true;
        return;
      }
      if (reloading) return;
      reloading = true;
      window.location.reload();
    });
    window.addEventListener("load", function () {
      navigator.serviceWorker.register("./sw.js").then(function (reg) {
        swReg = reg;
        if (reg.waiting && navigator.serviceWorker.controller && updateBanner) {
          updateBanner.hidden = false;
        }
        reg.addEventListener("updatefound", function () {
          const worker = reg.installing;
          if (!worker) return;
          worker.addEventListener("statechange", function () {
            if (worker.state === "installed" && navigator.serviceWorker.controller && updateBanner) {
              updateBanner.hidden = false;
            }
          });
        });
      }).catch(function () {
        /* Safe degradation if SW blocked by browser settings */
      });
    });
  }

  if (reloadBtn) {
    reloadBtn.addEventListener("click", function () {
      if (swReg && swReg.waiting) {
        swReg.waiting.postMessage({ type: "SKIP_WAITING" });
      } else {
        window.location.reload();
      }
    });
  }

  function legacyCopyText(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_) {
      ok = false;
    }
    document.body.removeChild(ta);
    return ok;
  }

  document.querySelectorAll(".copy-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      const text = btn.getAttribute("data-copy") || "";
      const orig = btn.getAttribute("data-orig-label") || btn.textContent;
      btn.setAttribute("data-orig-label", orig);
      function showStatus(label) {
        btn.textContent = label;
        setTimeout(function () { btn.textContent = orig; }, 1800);
      }
      if (!text) return;
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(function () {
          showStatus("Copied!");
        }).catch(function () {
          showStatus(legacyCopyText(text) ? "Copied!" : "Copy failed — select manually");
        });
      } else {
        showStatus(legacyCopyText(text) ? "Copied!" : "Copy failed — select manually");
      }
    });
  });

  function cell(text) {
    const td = document.createElement("td");
    td.textContent = String(text);
    return td;
  }

  function makeRow(values) {
    const tr = document.createElement("tr");
    values.forEach(function (v) {
      tr.appendChild(cell(v));
    });
    return tr;
  }

  function renderDashboard(data) {
    const prov = data.data_provenance || {};
    const exp1 = data.experiment1 || { methods: [] };
    const exp2 = data.experiment2 || {};
    const statusEl = document.getElementById("data-status");

    if (statusEl) {
      statusEl.textContent =
        "Loaded Campaign 2 verified data · Ledger: " +
        (prov.ledger_verified ? "VERIFIED (" + prov.ledger_message + ")" : "UNVERIFIED") +
        " · Budget=" + prov.budget_per_seed +
        " · Seeds=" + JSON.stringify(prov.preregistered_seeds) +
        " · Wall=" + prov.campaign_wall_time_s + "s.";
    }

    const full = (exp1.methods || []).find(function (m) { return m.method === "AMDE_V6_Full"; });
    const kpiRuns = document.getElementById("kpi-runs");
    const kpiLedger = document.getElementById("kpi-ledger");
    const kpiDisc = document.getElementById("kpi-disc");
    const kpiDiscSub = document.getElementById("kpi-disc-sub");
    const kpiOod = document.getElementById("kpi-ood");
    const kpiOodSub = document.getElementById("kpi-ood-sub");

    if (kpiRuns) kpiRuns.textContent = "40 / 40 runs";
    if (kpiLedger) {
      const manifestHash = (prov.artifact_sha256 && prov.artifact_sha256["exp2_sealed_ood_results.json"]) || "";
      kpiLedger.textContent = "exp2 SHA-256: " + manifestHash.slice(0, 12) + "...";
    }
    if (full && kpiDisc) {
      kpiDisc.textContent = full.discovery_median.toFixed(4);
      kpiDiscSub.textContent =
        "Mean " + full.discovery_mean.toFixed(4) + " +/- " + full.discovery_sd.toFixed(4) +
        " | Val median " + full.validation_median.toFixed(4);
    }
    if (exp2.selected_champion && kpiOod) {
      const perSeed = exp2.per_seed_champions_ood || [];
      const bestSeed = perSeed.reduce(function (a, b) {
        return (b.ood_mean_fitness > a.ood_mean_fitness) ? b : a;
      }, perSeed[0] || exp2.selected_champion);
      kpiOod.textContent =
        exp2.selected_champion.ood_mean_fitness.toFixed(4) +
        " / " + bestSeed.ood_mean_fitness.toFixed(4);
      kpiOodSub.textContent =
        "Selected seed " + exp2.selected_champion.seed +
        " | Best seed " + bestSeed.seed + " (OOD)";
    }

    const exp1Body = document.getElementById("exp1-tbody");
    if (exp1Body && exp1.methods) {
      exp1Body.replaceChildren();
      exp1.methods.forEach(function (m) {
        const tr = document.createElement("tr");
        const wlt = m.method === "AMDE_V6_Full" ? "—" : m.full_vs_method_disc_wlt.join("/");
        tr.appendChild(cell(m.method));
        tr.appendChild(cell(m.discovery_median.toFixed(4) + " (" + m.discovery_iqr.toFixed(4) + ")"));
        tr.appendChild(cell(m.discovery_mean.toFixed(4) + " +/- " + m.discovery_sd.toFixed(4)));
        tr.appendChild(cell(m.validation_median.toFixed(4) + " (" + m.validation_iqr.toFixed(4) + ")"));
        tr.appendChild(cell(m.validation_mean.toFixed(4) + " +/- " + m.validation_sd.toFixed(4)));
        tr.appendChild(cell(String(prov.budget_per_seed)));
        tr.appendChild(cell(wlt));
        tr.appendChild(cell(m.mean_wall_time_s.toFixed(2)));
        exp1Body.appendChild(tr);
      });
    }

    const exp2Body = document.getElementById("exp2-tbody");
    if (exp2Body && exp2.baselines_ood) {
      exp2Body.replaceChildren();
      exp2.baselines_ood.forEach(function (b) {
        const tr = document.createElement("tr");
        tr.appendChild(cell(b.name));
        tr.appendChild(cell(b.validation_fitness.toFixed(4) + " (lr=" + b.frozen_val_lr + ")"));
        tr.appendChild(cell(b.ood_mean_fitness.toFixed(4)));
        tr.appendChild(cell(
          b.champ_minus_baseline.toFixed(4) +
          " [" + b.ci95[0].toFixed(3) + ", " + b.ci95[1].toFixed(3) + "]"
        ));
        tr.appendChild(cell(b.holm_adjusted_p.toFixed(4) + (b.holm_significant ? " *" : "")));
        tr.appendChild(cell(b.wins_losses_ties_for_champ.join("/")));
        exp2Body.appendChild(tr);
      });
    }

    const samples = (data.synthetic_preview && data.synthetic_preview.sample_demos) || [];
    const sel = document.getElementById("sample-select");
    const badgesEl = document.getElementById("sample-badges");
    const formulaEl = document.getElementById("sample-formula");
    const metaEl = document.getElementById("sample-meta");

    function showSample(idx) {
      const item = samples[idx];
      if (!item) return;
      if (badgesEl) {
        badgesEl.replaceChildren();
        const b1 = document.createElement("span");
        b1.className = "badge badge-warn";
        b1.textContent = "Precomputed Safe Sample (Zero Server Eval)";
        const b2 = document.createElement("span");
        b2.className = "badge";
        b2.textContent = "Seed=" + item.seed + " · Budget=" + item.budget;
        const b3 = document.createElement("span");
        b3.className = "badge badge-ok";
        b3.textContent = "Disc=" + item.discovery_fitness +
          (item.ood_mean_fitness !== undefined ? " · OOD=" + item.ood_mean_fitness : "");
        badgesEl.append(b1, b2, b3);
      }
      if (formulaEl) formulaEl.textContent = item.program_pretty || "";
      if (metaEl) metaEl.textContent = "AlgIR SHA-256: " + item.program_hash + " | Frozen lr=" + item.best_lr;
    }

    if (sel && samples.length) {
      sel.replaceChildren();
      samples.forEach(function (s, idx) {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = s.label;
        sel.appendChild(opt);
      });
      sel.addEventListener("change", function () {
        showSample(Number(sel.value) || 0);
      });
      showSample(0);
    } else if (sel) {
      sel.replaceChildren();
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "No precomputed samples available";
      emptyOpt.disabled = true;
      emptyOpt.selected = true;
      sel.appendChild(emptyOpt);
      if (formulaEl) formulaEl.textContent = "No precomputed AlgIR traces are present in the static artifact.";
      if (metaEl) metaEl.textContent = "";
    }
  }

  function renderArenaLeaderboard(lb) {
    const statusEl = document.getElementById("arena-status");
    const gridEl = document.getElementById("arena-official-grid");
    const smokeBody = document.getElementById("arena-smoke-tbody");
    const entEl = document.getElementById("arena-entrants-summary");

    const provMeta = document.getElementById("arena-provenance-meta");
    if (provMeta && lb.source_provenance) {
      const sp = lb.source_provenance;
      const bCount = Array.isArray(sp.official_bundles) ? sp.official_bundles.length : 0;
      const shaPrefix = String(sp.arena_leaderboard_sha256 || "").slice(0, 12);
      provMeta.textContent =
        "Derived display bundle (SHA-256 of arena_leaderboard.json: " + shaPrefix +
        "... · " + bCount + " verified official bundles).";
    }

    if (statusEl) {
      const audit = lb.verification_audit || {};
      statusEl.textContent =
        "Protocol " + (lb.protocol_version || "1.0.0") +
        " · Verified bundles: " + (audit.verified_count || 0) +
        " · Rejected bundles: " + (audit.rejected_count || 0) +
        " · " + (lb.official_notice || "");
    }

    if (gridEl && lb.official_championships) {
      const titles = {
        automl: "01. AutoML Championship",
        discovery: "02. Discovery Championship",
        novelty: "03. Novelty & Generalization"
      };
      gridEl.replaceChildren();
      ["automl", "discovery", "novelty"].forEach(function (key) {
        const sec = lb.official_championships[key] || {};
        const v2Runs = Array.isArray(sec.v2_runs) ? sec.v2_runs : [];
        const v1Runs = Array.isArray(sec.v1_historical_runs) ? sec.v1_historical_runs : [];
        const card = document.createElement("article");
        card.className = "card";
        const h3 = document.createElement("h3");
        h3.textContent = titles[key] || key;
        const badges = document.createElement("div");
        badges.className = "badges";
        const badge = document.createElement("span");
        const count = Number(sec.official_run_count || 0);
        badge.className = count > 0 ? "badge badge-ok" : "badge badge-warn";
        const verdictLabel = sec.verdict && count > 0 ? (" · " + sec.verdict) : "";
        badge.textContent = (sec.status || "NO OFFICIAL CHAMPIONSHIP RESULTS YET") + verdictLabel;
        badges.appendChild(badge);
        if (v2Runs.length > 0 || v1Runs.length > 0) {
          const tierBadge = document.createElement("span");
          tierBadge.className = v2Runs.length > 0 ? "badge badge-ok" : "badge badge-warn";
          tierBadge.textContent = "V2: " + v2Runs.length + " · V1 archive: " + v1Runs.length;
          badges.appendChild(tierBadge);
        }
        const note = document.createElement("p");
        note.className = "muted";
        const detail = sec.verdict_detail || {};
        let noteText = detail.reason || sec.note || ("Official verified runs: " + count);
        if (key === "automl" && sec.verdicts_by_category) {
          const catParts = [];
          Object.keys(sec.verdicts_by_category).sort().forEach(function (cat) {
            const catScopes = sec.verdicts_by_category[cat] || {};
            const iidV = (catScopes.iid || catScopes.all_scopes || {}).verdict;
            if (iidV) catParts.push(cat + ": " + iidV);
          });
          if (catParts.length) {
            noteText = "Per-category (no cross-category mixing) — " + catParts.join(" | ") + ". " + noteText;
          }
        }
        note.textContent = noteText;
        card.append(h3, badges, note);
        gridEl.appendChild(card);
      });
    }

    const autoIidBody = document.getElementById("arena-official-automl-iid-tbody");
    const autoBeyondBody = document.getElementById("arena-official-automl-beyond-tbody");
    const autoSec = lb.official_championships && lb.official_championships.automl;
    const autoV2 = (autoSec && Array.isArray(autoSec.v2_runs) && autoSec.v2_runs) || [];
    const autoRun = autoV2.length
      ? autoV2[0]
      : (autoSec && Array.isArray(autoSec.official_runs) && autoSec.official_runs.length ? autoSec.official_runs[0] : null);

    if (autoIidBody) {
      autoIidBody.replaceChildren();
      const iidCats = (autoRun && autoRun.by_track_scope && autoRun.by_track_scope.iid && autoRun.by_track_scope.iid.by_category) || {};
      const fails = (autoRun && autoRun.failure_summary) || {};
      let iidCount = 0;
      Object.keys(iidCats).sort().forEach(function (cat) {
        ((iidCats[cat] || {}).ranking || []).forEach(function (row) {
          const f = fails[row.entrant_id] || {};
          const over = Number(f.budget_overrun || 0);
          const failTxt = (Number(f.failure_rate || 0) * 100).toFixed(0) + "% (" + (f.ok || 0) + "/" + (f.total || 0) + " ok" + (over ? ", " + over + " overrun" : "") + ")";
          autoIidBody.appendChild(
            makeRow([
              cat,
              row.entrant_id,
              row.mean_rank,
              Array.isArray(row.pairwise_wlt) ? row.pairwise_wlt.join("-") : "-",
              Number(row.pairwise_win_rate || 0).toFixed(4),
              failTxt
            ])
          );
          iidCount += 1;
        });
      });
      if (iidCount === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 6;
        td.className = "muted";
        td.textContent = "No verified official IID AutoML standings yet.";
        tr.appendChild(td);
        autoIidBody.appendChild(tr);
      }
    }

    if (autoBeyondBody) {
      autoBeyondBody.replaceChildren();
      const bCats = (autoRun && autoRun.by_track_scope && autoRun.by_track_scope.beyond_iid && autoRun.by_track_scope.beyond_iid.by_category) || {};
      let bCount = 0;
      Object.keys(bCats).sort().forEach(function (cat) {
        ((bCats[cat] || {}).ranking || []).forEach(function (row) {
          autoBeyondBody.appendChild(
            makeRow([
              cat,
              row.entrant_id,
              row.mean_rank,
              Array.isArray(row.pairwise_wlt) ? row.pairwise_wlt.join("-") : "-",
              Number(row.pairwise_win_rate || 0).toFixed(4),
              row.elo_secondary
            ])
          );
          bCount += 1;
        });
      });
      if (bCount === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 6;
        td.className = "muted";
        td.textContent = "No verified official Beyond-IID AutoML standings yet.";
        tr.appendChild(td);
        autoBeyondBody.appendChild(tr);
      }
    }

    const discBody = document.getElementById("arena-official-discovery-tbody");
    const discSec = lb.official_championships && lb.official_championships.discovery;
    const discRuns = (discSec && Array.isArray(discSec.v2_runs) && discSec.v2_runs.length)
      ? discSec.v2_runs
      : ((discSec && discSec.official_runs) || []);
    if (discBody) {
      discBody.replaceChildren();
      let dCount = 0;
      discRuns.forEach(function (run) {
        const repro = run.reproduction_rates || {};
        const nUnits = run.n_independent_units ? ("n=" + run.n_independent_units + " tasks · ") : "";
        const telem = run.search_telemetry_summary || {};
        (run.standings_overall || []).forEach(function (row) {
          const rr = repro[row.entrant_id];
          const tInfo = telem[row.entrant_id] || {};
          const evalStr = tInfo.mean_unique_evaluated !== undefined ? (" · evals=" + Number(tInfo.mean_unique_evaluated).toFixed(1)) : "";
          discBody.appendChild(
            makeRow([
              (run.budget_protocol || run.run_id) + (run.version_tier === "v2_current" ? " [V2]" : ""),
              row.entrant_id,
              row.mean_rank,
              Array.isArray(row.pairwise_wlt) ? row.pairwise_wlt.join("-") : "-",
              nUnits + Number(row.pairwise_win_rate || 0).toFixed(4),
              (rr !== undefined ? (Number(rr) * 100).toFixed(0) + "%" : "-") + evalStr
            ])
          );
          dCount += 1;
        });
      });
      if (dCount === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 6;
        td.className = "muted";
        td.textContent = "No verified official Discovery runs yet.";
        tr.appendChild(td);
        discBody.appendChild(tr);
      }
    }

    const novBody = document.getElementById("arena-official-novelty-tbody");
    const novSummary = document.getElementById("arena-novelty-summary");
    const novSec = lb.official_championships && lb.official_championships.novelty;
    const novV2 = (novSec && Array.isArray(novSec.v2_runs) && novSec.v2_runs) || [];
    const novRun = novV2.length
      ? novV2[0]
      : (novSec && Array.isArray(novSec.official_runs) && novSec.official_runs.length ? novSec.official_runs[0] : null);
    if (novSummary && novRun) {
      const cc = novRun.novelty_class_counts || {};
      const ev = novRun.replication_evidence_summary || {};
      const hb = Array.isArray(novRun.human_baselines_standings) ? novRun.human_baselines_standings : [];
      const topHb = hb.length ? (hb[0].entrant_id + " rank=" + hb[0].mean_rank) : "baseline_adamw #1";
      novSummary.textContent =
        "Novelty V2.1 (105 candidates): " +
        (cc.REDISCOVERY || 0) + " REDISCOVERY · " +
        (cc.CANDIDATE_NOVEL || 0) + " CANDIDATE_NOVEL · " +
        (ev.independently_validated_novel_count || 0) + " INDEPENDENTLY_VALIDATED_NOVEL · " +
        "Process repro: " + (ev.independent_process_reproduced_count || 0) + "/105 · " +
        "External runner verified: " + (ev.independent_runner_verified_count || 0) + "/105 · " +
        "Human baseline leader: " + topHb + ".";
    }
    if (novBody) {
      novBody.replaceChildren();
      let entries = [];
      if (novRun && Array.isArray(novRun.top_candidates)) {
        entries = novRun.top_candidates.slice(0, 12);
      } else {
        const assessments = (novRun && novRun.novelty_assessments) || {};
        entries = Object.keys(assessments).map(function (cid) {
          return assessments[cid];
        }).sort(function (a, b) {
          return Number((b.fresh_referee_ood_mean !== undefined ? b.fresh_referee_ood_mean : b.mean_ood_score) || 0) -
            Number((a.fresh_referee_ood_mean !== undefined ? a.fresh_referee_ood_mean : a.mean_ood_score) || 0);
        }).slice(0, 12);
      }
      entries.forEach(function (info) {
        const nm = info.nearest_match || {};
        const rep = info.replication_statuses || {};
        const procOk = rep.INDEPENDENT_PROCESS_REPRODUCED === true ? " · proc-ok" : "";
        const runnerTag = rep.INDEPENDENT_RUNNER_REPRODUCED === true ? " · runner-ok" : " · runner-pending";
        const freshScore = info.fresh_referee_ood_mean !== undefined ? info.fresh_referee_ood_mean : info.mean_ood_score;
        const reusedScore = info.reused_discovery_sealed_ood_mean !== undefined ? info.reused_discovery_sealed_ood_mean : info.unseen_shifted_mean_score;
        novBody.appendChild(
          makeRow([
            info.algorithm_id,
            info.novelty_class + procOk + runnerTag,
            Number(freshScore || 0).toFixed(4),
            reusedScore !== null && reusedScore !== undefined ? Number(reusedScore).toFixed(4) : "-",
            (nm.reference_id || "-") + " (" + Number(nm.combined_similarity || 0).toFixed(3) + ")"
          ])
        );
      });
      if (entries.length === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 5;
        td.className = "muted";
        td.textContent = "No verified official Novelty candidate assessments yet.";
        tr.appendChild(td);
        novBody.appendChild(tr);
      }
    }

    const v1Body = document.getElementById("arena-v1-historical-tbody");
    if (v1Body && lb.official_championships) {
      v1Body.replaceChildren();
      let v1Count = 0;
      ["automl", "discovery", "novelty"].forEach(function (champ) {
        const sec = lb.official_championships[champ] || {};
        (sec.v1_historical_runs || []).forEach(function (run) {
          const nUnits = run.n_independent_units ? (", n_units=" + run.n_independent_units) : "";
          const topList = run.standings_overall || [];
          const topStr = topList.length ? (topList[0].entrant_id + " (rank=" + topList[0].mean_rank + ")") : "-";
          v1Body.appendChild(
            makeRow([
              champ,
              run.run_id || "",
              "v1_superseded_historical",
              (run.suite || "") + " / " + (run.budget_protocol || run.track_scope || "-"),
              "seeds=" + JSON.stringify(run.seeds || []) + nUnits,
              "Preserved immutable V1 archive · verdict=" + ((run.verdict || {}).verdict || "-") + " · top=" + topStr
            ])
          );
          v1Count += 1;
        });
      });
      if (v1Count === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 6;
        td.className = "muted";
        td.textContent = "No V1 historical bundles archived.";
        tr.appendChild(td);
        v1Body.appendChild(tr);
      }
    }

    if (smokeBody && lb.unofficial_community_runs) {
      smokeBody.replaceChildren();
      let rowCount = 0;
      ["automl", "discovery", "novelty"].forEach(function (champ) {
        const runs = lb.unofficial_community_runs[champ] || [];
        runs.forEach(function (run) {
          const standings = run.standings_overall || [];
          const top = standings.length ? standings[0] : null;
          const topText = top
            ? top.entrant_id + " (mean_rank=" + top.mean_rank + ")"
            : "—";
          smokeBody.appendChild(
            makeRow([
              champ,
              run.run_id || "",
              run.officiality || "SMOKE_NON_OFFICIAL",
              (run.suite || "smoke") + (run.track_scope ? " / " + run.track_scope : ""),
              JSON.stringify(run.seeds || []),
              topText
            ])
          );
          rowCount += 1;
        });
      });
      if (rowCount === 0) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 6;
        td.className = "muted";
        td.textContent = "No non-official smoke bundles indexed yet.";
        tr.appendChild(td);
        smokeBody.appendChild(tr);
      }
    }

    if (entEl && lb.entrants_summary) {
      const es = lb.entrants_summary;
      const counts = es.counts_by_status || {};
      const summaryParts = Object.keys(counts).sort().map(function (k) {
        return k + ": " + counts[k];
      });
      entEl.textContent =
        "Total registered entrants: " + es.total +
        " (" + summaryParts.join(" · ") + "). Run `amde-arena entrants list --json` for host-specific details.";
    } else if (entEl && Array.isArray(lb.entrants_inventory)) {
      const counts = {};
      lb.entrants_inventory.forEach(function (e) {
        const st = e.status || "UNKNOWN";
        counts[st] = (counts[st] || 0) + 1;
      });
      const summaryParts = Object.keys(counts).sort().map(function (k) {
        return k + ": " + counts[k];
      });
      entEl.textContent =
        "Total registered entrants: " + lb.entrants_inventory.length +
        " (" + summaryParts.join(" · ") + "). Run `amde-arena entrants list --json` for host-specific details.";
    }
  }

  fetch("./data/research_results.json")
    .then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    })
    .then(renderDashboard)
    .catch(function (err) {
      const statusEl = document.getElementById("data-status");
      if (statusEl) {
        statusEl.textContent = "Failed to load static research artifact JSON (" + err.message + ").";
      }
    });

  fetch("./data/arena_display.json")
    .then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    })
    .then(renderArenaLeaderboard)
    .catch(function (err) {
      const arenaEl = document.getElementById("arena-status");
      if (arenaEl) {
        arenaEl.textContent = "Failed to load Championship Arena display JSON (" + err.message + ").";
      }
    });

  // Demo track tabs & saved AMDEClassifier / AMDERegressor quickstart run renderer
  const tabTabular = document.getElementById("demo-tab-tabular");
  const tabRegression = document.getElementById("demo-tab-regression");
  const tabSymbolic = document.getElementById("demo-tab-symbolic");
  const panelTabular = document.getElementById("demo-panel-tabular");
  const panelRegression = document.getElementById("demo-panel-regression");
  const panelSymbolic = document.getElementById("demo-panel-symbolic");

  function activateDemoTab(mode) {
    const isTab = mode === "tabular";
    const isReg = mode === "regression";
    const isSym = mode === "symbolic";
    if (tabTabular) tabTabular.setAttribute("aria-selected", isTab ? "true" : "false");
    if (tabRegression) tabRegression.setAttribute("aria-selected", isReg ? "true" : "false");
    if (tabSymbolic) tabSymbolic.setAttribute("aria-selected", isSym ? "true" : "false");
    if (panelTabular) panelTabular.hidden = !isTab;
    if (panelRegression) panelRegression.hidden = !isReg;
    if (panelSymbolic) panelSymbolic.hidden = !isSym;
  }

  if (tabTabular) {
    tabTabular.addEventListener("click", function () {
      activateDemoTab("tabular");
    });
  }
  if (tabRegression) {
    tabRegression.addEventListener("click", function () {
      activateDemoTab("regression");
    });
  }
  if (tabSymbolic) {
    tabSymbolic.addEventListener("click", function () {
      activateDemoTab("symbolic");
    });
  }

  function renderDemoTrialsAndPareto(runObj, trialsBodyId, paretoBodyId) {
    const trialsBody = document.getElementById(trialsBodyId);
    if (trialsBody) {
      trialsBody.replaceChildren();
      const rows = runObj.trials_preview || [];
      if (!rows.length) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 6;
        td.className = "muted";
        td.textContent = "No saved trial rows available.";
        tr.appendChild(td);
        trialsBody.appendChild(tr);
      } else {
        rows.forEach(function (r) {
          const valStr = r.val_score === null || r.val_score === undefined || !Number.isFinite(Number(r.val_score))
            ? "—"
            : Number(r.val_score).toFixed(4);
          trialsBody.appendChild(
            makeRow([
              r.trial_id,
              r.family,
              r.strategy,
              valStr,
              Number(r.inf_latency_ms || 0).toFixed(2),
              r.candidate_hash || ""
            ])
          );
        });
      }
    }

    const paretoBody = document.getElementById(paretoBodyId);
    if (paretoBody) {
      paretoBody.replaceChildren();
      const rawPareto = Array.isArray(runObj.pareto_frontier_preview) ? runObj.pareto_frontier_preview : [];
      const pRows = rawPareto.filter(function (p) {
        if (!p || typeof p !== "object") return false;
        const fam = String(p.family || "").trim().toLowerCase();
        const vs = Number(p.val_score);
        const lat = Number(p.latency_ms);
        const mem = Number(p.memory_mb);
        return Boolean(fam) && fam !== "unknown" && fam !== "none" &&
          Number.isFinite(vs) && Number.isFinite(lat) && Number.isFinite(mem) &&
          lat > 0 && mem > 0;
      });
      if (!pRows.length) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 4;
        td.className = "muted";
        td.textContent = "No validated Pareto frontier measurements available for this run.";
        tr.appendChild(td);
        paretoBody.appendChild(tr);
      } else {
        pRows.forEach(function (p) {
          paretoBody.appendChild(
            makeRow([
              p.family,
              Number(p.val_score).toFixed(4),
              Number(p.latency_ms).toFixed(2),
              Number(p.memory_mb).toFixed(1)
            ])
          );
        });
      }
    }
  }

  function renderDemoRuns(demo) {
    const tRun = demo.tabular_quickstart_run || {};
    const cfg = tRun.config || {};
    const m = tRun.metrics || {};
    const rt = tRun.runtime || {};
    const prov = tRun.provenance || {};

    const dsStatus = document.getElementById("demo-tabular-status");
    if (dsStatus) {
      dsStatus.textContent =
        "Loaded precomputed local quickstart run (AMDE v" +
        (demo.version || "7.1.0") + " · " +
        (demo.execution_disclosure || "STATIC_PRECOMPUTED") +
        ") · Reproduce via: " +
        (demo.reproduce_command || "python examples/quickstart.py");
    }

    const setEl = function (id, txt) {
      const el = document.getElementById(id);
      if (el) el.textContent = String(txt);
    };
    setEl("demo-tab-dataset", (tRun.train_samples || 0) + "+" + (tRun.test_samples || 0) + " rows");
    setEl("demo-tab-config", "breast_cancer (" + (tRun.n_features || 30) + " feats) · budget=" + (cfg.time_budget_s || 10) + "s");
    setEl("demo-tab-acc", Number(m.test_accuracy || 0).toFixed(4) + " / " + Number(m.test_roc_auc || 0).toFixed(4));
    setEl("demo-tab-f1", "F1=" + Number(m.test_f1 || 0).toFixed(4) + " · Val=" + Number(m.best_val_score || 0).toFixed(4));
    setEl("demo-tab-wall", Number(rt.total_wallclock_duration_s || 0).toFixed(2) + "s wall");
    setEl("demo-tab-stack", "Stacking=" + (m.stacking_active ? "active" : "single") + " (" + (m.stacking_models_count || 1) + ") · evals=" + (rt.evaluations_completed || 0));
    setEl("demo-tab-ledger-status", prov.ledger_verified ? "VERIFIED" : "UNVERIFIED");
    setEl("demo-tab-ledger-hash", String(prov.ledger_sha256 || "").slice(0, 14) + "... (" + (prov.ledger_message || "") + ")");
    renderDemoTrialsAndPareto(tRun, "demo-trials-tbody", "demo-pareto-tbody");

    const rRun = demo.tabular_regression_quickstart_run || {};
    const rCfg = rRun.config || {};
    const rM = rRun.metrics || {};
    const rRt = rRun.runtime || {};
    const rProv = rRun.provenance || {};
    const regStatus = document.getElementById("demo-reg-status");
    if (regStatus) {
      regStatus.textContent =
        "Loaded precomputed AMDERegressor Diabetes run (AMDE v" +
        (demo.version || "7.1.0") + " · " +
        (demo.execution_disclosure || "STATIC_PRECOMPUTED") + ").";
    }
    setEl("demo-reg-dataset", (rRun.train_samples || 0) + "+" + (rRun.test_samples || 0) + " rows");
    setEl("demo-reg-config", "diabetes (" + (rRun.n_features || 10) + " feats) · budget=" + (rCfg.time_budget_s || 10) + "s");
    setEl("demo-reg-r2", "R2=" + Number(rM.test_r2 || 0).toFixed(4));
    setEl("demo-reg-mae", "MAE=" + Number(rM.test_mae || 0).toFixed(2) + " · RMSE=" + Number(rM.test_rmse || 0).toFixed(2));
    setEl("demo-reg-wall", Number(rRt.total_wallclock_duration_s || 0).toFixed(2) + "s wall");
    setEl("demo-reg-stack", "Stacking=" + (rM.stacking_active ? "active" : "single") + " (" + (rM.stacking_models_count || 1) + ") · evals=" + (rRt.evaluations_completed || 0));
    setEl("demo-reg-ledger-status", rProv.ledger_verified ? "VERIFIED" : "UNVERIFIED");
    setEl("demo-reg-ledger-hash", String(rProv.ledger_sha256 || "").slice(0, 14) + "... (" + (rProv.ledger_message || "") + ")");
    renderDemoTrialsAndPareto(rRun, "demo-reg-trials-tbody", "demo-reg-pareto-tbody");
  }

  function renderV71Confirmatory(v71) {
    const statusEl = document.getElementById("v7-1-status");
    const prov = v71.source_provenance || {};
    if (statusEl) {
      statusEl.textContent =
        "Loaded AMDE V" + (v71.version || "7.1.0") +
        " · Protocol: " + (v71.ood_lr_protocol || "validation_frozen_fixed_lr_all_methods_and_baselines") +
        " · cuda_used=" + String(Boolean(v71.cuda_used)) +
        " · native_rust=" + String(Boolean(v71.native_rust_available)) +
        " · source SHA-256: " + String(prov.source_sha256 || "").slice(0, 12) + "...";
    }

    const protoABody = document.getElementById("v7-1-protocol-a-tbody");
    if (protoABody) {
      protoABody.replaceChildren();
      const rows = (v71.protocol_a_eval_budget && v71.protocol_a_eval_budget.methods) || [];
      rows.forEach(function (m) {
        const p = m.paired_vs_v7_omega_ood;
        const pStr = m.method === "V7_Omega"
          ? "Reference"
          : (p ? ("p_holm=" + Number(p.p_holm).toFixed(3) + " (" + p.verdict + ")") : "—");
        protoABody.appendChild(
          makeRow([
            m.method,
            Number(m.mean_discovery || 0).toFixed(4),
            Number(m.mean_validation || 0).toFixed(4),
            Number(m.mean_confirmatory_ood || 0).toFixed(4),
            Number(m.mean_evals_per_sec || 0).toFixed(1),
            pStr
          ])
        );
      });
    }

    const hbBody = document.getElementById("v7-1-baselines-tbody");
    if (hbBody) {
      hbBody.replaceChildren();
      (v71.human_baselines || []).forEach(function (b) {
        hbBody.appendChild(
          makeRow([
            b.name,
            String(b.frozen_lr),
            Number(b.validation_fitness || 0).toFixed(4),
            Number(b.confirmatory_ood_fitness || 0).toFixed(4),
            String(b.nodes || 0)
          ])
        );
      });
    }

    const protoBBody = document.getElementById("v7-1-protocol-b-tbody");
    if (protoBBody) {
      protoBBody.replaceChildren();
      const bRows = (v71.protocol_b_compute_budget && v71.protocol_b_compute_budget.methods) || [];
      bRows.forEach(function (m) {
        protoBBody.appendChild(
          makeRow([
            m.method,
            Number(m.mean_evals || 0).toFixed(1),
            Number(m.mean_evals_per_sec || 0).toFixed(1),
            Number(m.mean_validation || 0).toFixed(4),
            Number(m.mean_confirmatory_ood || 0).toFixed(4)
          ])
        );
      });
    }
  }

  fetch("./data/demo_runs.json")
    .then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    })
    .then(renderDemoRuns)
    .catch(function (err) {
      const dsStatus = document.getElementById("demo-tabular-status");
      if (dsStatus) {
        dsStatus.textContent = "Failed to load saved demo runs JSON (" + err.message + ").";
      }
    });

  fetch("./data/v7_1_confirmatory.json")
    .then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    })
    .then(renderV71Confirmatory)
    .catch(function (err) {
      const v71Status = document.getElementById("v7-1-status");
      if (v71Status) {
        v71Status.textContent = "Failed to load V7.1 confirmatory OOD JSON (" + err.message + ").";
      }
    });
})();
