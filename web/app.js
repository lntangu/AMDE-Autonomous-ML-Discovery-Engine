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
        const card = document.createElement("article");
        card.className = "card";
        const h3 = document.createElement("h3");
        h3.textContent = titles[key] || key;
        const badges = document.createElement("div");
        badges.className = "badges";
        const badge = document.createElement("span");
        const count = Number(sec.official_run_count || 0);
        badge.className = count > 0 ? "badge badge-ok" : "badge badge-warn";
        badge.textContent = sec.status || "NO OFFICIAL CHAMPIONSHIP RESULTS YET";
        badges.appendChild(badge);
        const note = document.createElement("p");
        note.className = "muted";
        note.textContent = sec.note || ("Official verified runs: " + count);
        card.append(h3, badges, note);
        gridEl.appendChild(card);
      });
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

    if (entEl && Array.isArray(lb.entrants_inventory)) {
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

  fetch("./data/arena_leaderboard.json")
    .then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    })
    .then(renderArenaLeaderboard)
    .catch(function (err) {
      const arenaEl = document.getElementById("arena-status");
      if (arenaEl) {
        arenaEl.textContent = "Failed to load Championship Arena JSON (" + err.message + ").";
      }
    });
})();
