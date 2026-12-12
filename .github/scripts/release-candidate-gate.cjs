"use strict";

const FEATURE_BRANCH = "research/amde-v7-rust-native-acr";
const RELEASE_BRANCH = "release-amde-automl";
const RELEASE_TAG = "v7.0.0a1";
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

  if (ref === `refs/heads/${FEATURE_BRANCH}`) {
    if (evidence.featureBranchTip !== sha) {
      fail(`Feature candidate ${sha} is not the current ${FEATURE_BRANCH} tip.`);
    }
    requirePassingRuns(evidence.workflowRuns, sha, FEATURE_BRANCH, "feature candidate");
    return { kind: "feature-branch", candidateSha: sha, releaseSha: null };
  }

  if (ref === `refs/tags/${RELEASE_TAG}`) {
    const pr = evidence.pullRequest;
    if (!pr || pr.number !== 21 || pr.merged !== true) {
      fail("PR #21 is not confirmed merged.");
    }
    if (pr.headRef !== FEATURE_BRANCH || pr.baseRef !== RELEASE_BRANCH) {
      fail("PR #21 source or target branch does not match the approved release branches.");
    }
    if (!pr.headSha || !/^[0-9a-f]{40}$/.test(pr.headSha)) {
      fail("PR #21 does not identify a valid merged feature candidate SHA.");
    }
    if (pr.mergeCommitSha !== sha) {
      fail(`Tag target ${sha} does not equal PR #21 merge commit ${pr.mergeCommitSha}.`);
    }
    if (!(evidence.mergeCommitParents || []).includes(pr.headSha)) {
      fail(`PR #21 candidate ${pr.headSha} is not a parent of merge commit ${sha}.`);
    }
    if (evidence.releaseBranchReachable !== true) {
      fail(`Tag target ${sha} is not verified reachable from ${RELEASE_BRANCH}.`);
    }

    requirePassingRuns(evidence.featureWorkflowRuns, pr.headSha, FEATURE_BRANCH, "merged feature candidate");
    requirePassingRuns(evidence.releaseWorkflowRuns, sha, RELEASE_BRANCH, "release merge commit");
    return { kind: "release-tag", candidateSha: pr.headSha, releaseSha: sha };
  }

  fail(`Unexpected ref ${ref}; expected ${FEATURE_BRANCH} or tag ${RELEASE_TAG}.`);
}

module.exports = {
  FEATURE_BRANCH,
  RELEASE_BRANCH,
  RELEASE_TAG,
  REQUIRED_WORKFLOWS,
  validateCandidate,
};
