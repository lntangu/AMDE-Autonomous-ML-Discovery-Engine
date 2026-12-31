(function () {
  "use strict";

  var MAX_BYTES = 5 * 1024 * 1024;
  var REQUIRED_FIELDS = [
    "schema_version",
    "actn_runner_version",
    "amde_version",
    "benchmark_suite",
    "benchmark_suite_version",
    "run_id",
    "started_at",
    "duration",
    "execution_status",
    "verification_status",
    "environment",
    "resource_measurements",
    "task_results",
    "failure_details",
    "reproducibility_metadata"
  ];
  var VALID_EXEC = { PASSED: true, FAILED: true, PARTIAL: true, CANCELLED: true };
  var VALID_VERIF = {
    LOCAL_ONLY: true,
    SCHEMA_VALIDATED: true,
    REPRODUCED: true,
    UNVERIFIED: true,
    QUARANTINED: true
  };

  function show(statusEl, outEl, message, payload) {
    statusEl.hidden = false;
    statusEl.textContent = message;
    if (payload === null) {
      outEl.hidden = true;
      outEl.textContent = "";
    } else {
      outEl.hidden = false;
      outEl.textContent = JSON.stringify(payload, null, 2);
    }
  }

  document.addEventListener("DOMContentLoaded", function () {
    var input = document.getElementById("actn-report-file");
    var statusEl = document.getElementById("actn-inspector-status");
    var outEl = document.getElementById("actn-inspector-output");
    if (!input || !statusEl || !outEl) return;

    input.addEventListener("change", function () {
      var file = input.files && input.files[0];
      if (!file) return;
      if (file.size > MAX_BYTES) {
        show(statusEl, outEl, "Rejected: file exceeds 5 MiB limit.", null);
        return;
      }
      var reader = new FileReader();
      reader.onload = function () {
        var data;
        try {
          data = JSON.parse(String(reader.result || ""));
        } catch (err) {
          show(statusEl, outEl, "Invalid JSON: " + err.message, null);
          return;
        }
        if (!data || typeof data !== "object" || Array.isArray(data)) {
          show(statusEl, outEl, "Invalid report: root must be a JSON object.", null);
          return;
        }
        var errors = [];
        REQUIRED_FIELDS.forEach(function (k) {
          if (!(k in data)) errors.push("Missing required field: " + k);
        });
        if (data.schema_version !== "1.0.0") {
          errors.push("Unsupported schema_version: " + String(data.schema_version));
        }
        if (!VALID_EXEC[data.execution_status]) {
          errors.push("Invalid execution_status: " + String(data.execution_status));
        }
        if (!VALID_VERIF[data.verification_status]) {
          errors.push("Invalid verification_status: " + String(data.verification_status));
        }
        if (data.reproducibility_metadata && data.reproducibility_metadata.automatic_upload !== false) {
          errors.push("automatic_upload must be false");
        }
        var counts = {};
        (Array.isArray(data.task_results) ? data.task_results : []).forEach(function (tr) {
          var st = tr && tr.status ? String(tr.status) : "UNKNOWN";
          counts[st] = (counts[st] || 0) + 1;
        });
        var summary = {
          valid_client_check: errors.length === 0,
          errors: errors,
          schema_version: data.schema_version,
          actn_runner_version: data.actn_runner_version,
          amde_version: data.amde_version,
          benchmark_suite: data.benchmark_suite,
          run_id: data.run_id,
          execution_status: data.execution_status,
          verification_status: data.verification_status,
          duration_s: data.duration,
          task_status_counts: counts,
          failure_count: Array.isArray(data.failure_details) ? data.failure_details.length : 0,
          privacy_sanitized: Boolean(data.privacy && data.privacy.sanitized),
          note: "Inspected strictly in local browser memory. Zero uploads performed. Use `amde-actn report verify-rerun` for independent reproduction."
        };
        show(
          statusEl,
          outEl,
          errors.length === 0
            ? "Client-side schema check passed (local only — not independently reproduced)."
            : "Schema check failed (" + errors.length + " error(s)).",
          summary
        );
      };
      reader.onerror = function () {
        show(statusEl, outEl, "Failed to read local file.", null);
      };
      reader.readAsText(file, "utf-8");
    });
  });
})();
