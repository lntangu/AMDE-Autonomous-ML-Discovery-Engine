"use strict";

const FEATURE_BRANCH = "release/amde-v7-1-stable";
const FEATURE_BRANCHES = [
  "release/amde-v7-1-stable",
  "release/amde-v7-1-publication-polish",
];
const RELEASE_BRANCH = "release-amde-automl";
const RELEASE_TAG = "v7.1.1";
const REQUIRED_WORKFLOWS = ["ci.yml", "v7-rust-acr.yml"];

function fail(message) {
  throw new Error(message);
}

function hasPassingPushRun(runs, sha, branch) {
  return (runs || []).some((run) =>
    run.head_sha === sha &&
    run.head_branch === branch &&
    run.event === "push" &&
    run.status === "completed" &&
    run.conclusion === "success"
  );
}

function requirePassingRuns(runsByWorkflow, sha, branch, description) {
  for (const workflow of REQUIRED_WORKFLOWS) {
    const runs = runsByWorkflow?.[workflow] || [];
    if (!hasPassingPushRun(runs, sha, branch)) {
      fail(`Missing successful ${workflow} push CI for ${description} ${sha} on ${branch}.`);
    }
  }
}

function validateCandidate(evidence) {
  const { eventName, ref, sha } = evidence;
  if (eventName !== "push") {
    fail(`Unsupported release event ${eventName}; only exact branch or release-tag pushes are accepted.`);
  }

  for (const featureBranch of FEATURE_BRANCHES) {
    if (ref === `refs/heads/${featureBranch}`) {
      if (evidence.featureBranchTip !== sha) {
        fail(`Feature candidate ${sha} is not the current ${featureBranch} tip.`);
      }
      requirePassingRuns(evidence.workflowRuns, sha, featureBranch, "feature candidate");
      return { kind: "feature-branch", candidateSha: sha, releaseSha: null };
    }
  }

  if (ref === `refs/tags/${RELEASE_TAG}`) {
    const pr = evidence.pullRequest;
    if (!pr || !Number.isInteger(pr.number) || pr.number <= 0 || pr.merged !== true) {
      fail("Merged release PR is not confirmed.");
    }
    if (!FEATURE_BRANCHES.includes(pr.headRef) || pr.baseRef !== RELEASE_BRANCH) {
      fail("Release PR source or target branch does not match the approved release branches.");
    }
    if (!pr.headSha || !/^[0-9a-f]{40}$/.test(pr.headSha)) {
      fail("Release PR does not identify a valid merged feature candidate SHA.");
    }
    if (pr.mergeCommitSha !== sha) {
      fail(`Tag target ${sha} does not equal PR #${pr.number} merge commit ${pr.mergeCommitSha}.`);
    }
    if (!(evidence.mergeCommitParents || []).includes(pr.headSha)) {
      fail(`PR #${pr.number} candidate ${pr.headSha} is not a parent of merge commit ${sha}.`);
    }
    if (evidence.releaseBranchReachable !== true) {
      fail(`Tag target ${sha} is not verified reachable from ${RELEASE_BRANCH}.`);
    }

    requirePassingRuns(evidence.featureWorkflowRuns, pr.headSha, pr.headRef, "merged feature candidate");
    requirePassingRuns(evidence.releaseWorkflowRuns, sha, RELEASE_BRANCH, "release merge commit");
    return { kind: "release-tag", candidateSha: pr.headSha, releaseSha: sha };
  }

  fail(`Unexpected ref ${ref}; expected ${FEATURE_BRANCHES.join(" or ")} or tag ${RELEASE_TAG}.`);
}

module.exports = {
  FEATURE_BRANCH,
  FEATURE_BRANCHES,
  RELEASE_BRANCH,
  RELEASE_TAG,
  REQUIRED_WORKFLOWS,
  validateCandidate,
};
