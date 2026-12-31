(function () {
  "use strict";

  var MAX_BYTES = 5 * 1024 * 1024;
  var SHA256_RE = /^[0-9a-f]{64}$/;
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
  var VALID_TASK_STATUS = { PASSED: true, FAILED: true, SKIPPED: true, CANCELLED: true };
  var VALID_VERIF = {
    LOCAL_ONLY: true,
    SCHEMA_VALIDATED: true,
    REPRODUCED: true,
    UNVERIFIED: true,
    QUARANTINED: true
  };
  var PROB_METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"];
  var NONNEG_METRICS = ["rmse", "log_loss", "brier"];

  function isFiniteNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function inspectActnReportObject(data, byteLength) {
    if (typeof byteLength === "number" && byteLength > MAX_BYTES) {
      return {
        basic_structure_check_passed: false,
        authoritative_full_validation: false,
        independent_reproduction_established: false,
        errors: ["File exceeds 5 MiB limit."],
        message: "Rejected: file exceeds 5 MiB limit."
      };
    }
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      return {
        basic_structure_check_passed: false,
        authoritative_full_validation: false,
        independent_reproduction_established: false,
        errors: ["Root must be a JSON object."],
        message: "Basic structure check failed: root must be a JSON object."
      };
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
    if (!data.reproducibility_metadata || typeof data.reproducibility_metadata !== "object") {
      errors.push("reproducibility_metadata must be an object");
    } else if (data.reproducibility_metadata.automatic_upload !== false) {
      errors.push("reproducibility_metadata.automatic_upload must be false");
    }

    var counts = {};
    var failedCount = 0;
    var cancelledCount = 0;
    if (!Array.isArray(data.task_results)) {
      errors.push("task_results must be an array");
    } else {
      data.task_results.forEach(function (tr, idx) {
        if (!tr || typeof tr !== "object" || Array.isArray(tr)) {
          errors.push("task_results[" + idx + "] must be an object");
          return;
        }
        if (typeof tr.task_id !== "string" || !tr.task_id) {
          errors.push("task_results[" + idx + "].task_id must be a non-empty string");
        }
        if (!VALID_TASK_STATUS[tr.status]) {
          errors.push("task_results[" + idx + "].status invalid: " + String(tr.status));
        } else {
          counts[tr.status] = (counts[tr.status] || 0) + 1;
          if (tr.status === "FAILED") failedCount += 1;
          if (tr.status === "CANCELLED") cancelledCount += 1;
        }
        if (!isFiniteNum(tr.duration_s) || tr.duration_s < 0) {
          errors.push("task_results[" + idx + "].duration_s must be finite >= 0");
        }
        if (!tr.metrics || typeof tr.metrics !== "object" || Array.isArray(tr.metrics)) {
          errors.push("task_results[" + idx + "].metrics must be an object");
        } else {
          PROB_METRICS.forEach(function (mk) {
            var mv = tr.metrics[mk];
            if (mv !== undefined && mv !== null && (!isFiniteNum(mv) || mv < 0 || mv > 1)) {
              errors.push("task_results[" + idx + "].metrics." + mk + " out of [0, 1]");
            }
          });
          NONNEG_METRICS.forEach(function (mk) {
            var mv = tr.metrics[mk];
            if (mv !== undefined && mv !== null && (!isFiniteNum(mv) || mv < 0)) {
              errors.push("task_results[" + idx + "].metrics." + mk + " must be finite >= 0");
            }
          });
        }
      });
    }

    if (data.execution_status === "PASSED" && (failedCount > 0 || cancelledCount > 0)) {
      errors.push("execution_status=PASSED contradicts FAILED or CANCELLED task results");
    }

    if (data.verification_status === "REPRODUCED") {
      var ev = data.reproduction_evidence;
      if (
        !ev ||
        typeof ev !== "object" ||
        typeof ev.rerun_id !== "string" ||
        !ev.rerun_id ||
        typeof ev.matched_digest !== "string" ||
        !SHA256_RE.test(ev.matched_digest) ||
        typeof ev.claimed_result_digest !== "string" ||
        !SHA256_RE.test(ev.claimed_result_digest) ||
        typeof ev.rerun_result_digest !== "string" ||
        !SHA256_RE.test(ev.rerun_result_digest)
      ) {
        errors.push("Claimed REPRODUCED lacks required reproduction_evidence fields (rerun_id and SHA-256 digests)");
      }
    }

    var passed = errors.length === 0;
    return {
      basic_structure_check_passed: passed,
      authoritative_full_validation: false,
      independent_reproduction_established: false,
      errors: errors,
      schema_version: data.schema_version,
      actn_runner_version: data.actn_runner_version,
      amde_version: data.amde_version,
      benchmark_suite: data.benchmark_suite,
      run_id: data.run_id,
      execution_status: data.execution_status,
      claimed_verification_status: data.verification_status,
      duration_s: data.duration,
      task_status_counts: counts,
      failure_count: Array.isArray(data.failure_details) ? data.failure_details.length : 0,
      privacy_sanitized: Boolean(data.privacy && data.privacy.sanitized),
      message: passed
        ? "Basic structure check passed — NOT authoritative full schema validation and NOT independent reproduction."
        : "Basic structure check failed (" + errors.length + " issue(s)).",
      note: "Run `amde-actn report validate <file>` for full validation and `amde-actn report verify-rerun <file>` for independent reproduction. Zero uploads performed."
    };
  }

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

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { inspectActnReportObject: inspectActnReportObject };
  }

  if (typeof document !== "undefined") {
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
          var summary = inspectActnReportObject(data, file.size);
          show(statusEl, outEl, summary.message, summary);
        };
        reader.onerror = function () {
          show(statusEl, outEl, "Failed to read local file.", null);
        };
        reader.readAsText(file, "utf-8");
      });
    });
  }
})();
