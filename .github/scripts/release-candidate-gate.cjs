"use strict";

const FEATURE_BRANCH = "release/amde-v7-1-stable";
const FEATURE_BRANCHES = [
  "release/amde-v7-1-stable",
  "release/amde-v7-1-publication-polish",
];
const RELEASE_BRANCH = "release-amde-automl";
const RELEASE_TAG = "v7.1.1";
const REQUIRED_WORKFLOWS = ["ci.yml", "v7-rust-acr.yml"];

const RELEASE_POLICIES = {
  "v7.1.1": {
    featureBranches: FEATURE_BRANCHES,
    releaseBranch: RELEASE_BRANCH,
    releaseTag: RELEASE_TAG,
    requiredWorkflows: REQUIRED_WORKFLOWS,
    requireQual003External: false,
  },
  "v7.5": {
    featureBranches: ["amde/v7.5-foundation"],
    releaseBranch: RELEASE_BRANCH,
    releaseTag: null,
    releaseTagPattern: /^v7\.5\.\d+(?:-[0-9A-Za-z.-]+)?$/,
    requiredWorkflows: [
      "ci.yml",
      "v7-rust-acr.yml",
      "aim-ultra-foundation.yml",
      "qual003-replay.yml",
    ],
    requireQual003External: true,
  },
};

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

function requirePassingRuns(runsByWorkflow, sha, branch, description, requiredWorkflows) {
  for (const workflow of requiredWorkflows) {
    const runs = runsByWorkflow?.[workflow] || [];
    if (!hasPassingPushRun(runs, sha, branch)) {
      fail(`Missing successful ${workflow} push CI for ${description} ${sha} on ${branch}.`);
    }
  }
}

function validateCandidate(evidence, policy = RELEASE_POLICIES["v7.1.1"]) {
  const { eventName, ref, sha } = evidence;
  const featureBranches = policy.featureBranches || FEATURE_BRANCHES;
  const releaseBranch = policy.releaseBranch || RELEASE_BRANCH;
  const requiredWorkflows = policy.requiredWorkflows || REQUIRED_WORKFLOWS;
  const expectedTag = policy.releaseTag || evidence.expectedTag;
  if (!policy.releaseTag && policy.releaseTagPattern && expectedTag && !policy.releaseTagPattern.test(expectedTag)) {
    fail(`Tag ${expectedTag} does not match allowed policy pattern ${policy.releaseTagPattern}.`);
  }

  if (eventName !== "push") {
    fail(`Unsupported release event ${eventName}; only exact branch or release-tag pushes are accepted.`);
  }

  for (const featureBranch of featureBranches) {
    if (ref === `refs/heads/${featureBranch}`) {
      if (evidence.featureBranchTip !== sha) {
        fail(`Feature candidate ${sha} is not the current ${featureBranch} tip.`);
      }
      requirePassingRuns(evidence.workflowRuns, sha, featureBranch, "feature candidate", requiredWorkflows);
      return { kind: "feature-branch", candidateSha: sha, releaseSha: null };
    }
  }

  if (expectedTag && ref === `refs/tags/${expectedTag}`) {
    const pr = evidence.pullRequest;
    if (!pr || !Number.isInteger(pr.number) || pr.number <= 0 || pr.merged !== true) {
      fail("Merged release PR is not confirmed.");
    }
    if (!featureBranches.includes(pr.headRef) || pr.baseRef !== releaseBranch) {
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
      fail(`Tag target ${sha} is not verified reachable from ${releaseBranch}.`);
    }
    if (policy.requireQual003External === true && evidence.qual003ExternalVerified !== true) {
      fail("QUAL-003 (Q-10) independent third-party operator receipt is not verified.");
    }

    requirePassingRuns(evidence.featureWorkflowRuns, pr.headSha, pr.headRef, "merged feature candidate", requiredWorkflows);
    requirePassingRuns(evidence.releaseWorkflowRuns, sha, releaseBranch, "release merge commit", requiredWorkflows);
    return { kind: "release-tag", candidateSha: pr.headSha, releaseSha: sha };
  }

  fail(`Unexpected ref ${ref}; expected ${featureBranches.join(" or ")} or tag ${expectedTag || "<unconfigured>"}.`);
}

module.exports = {
  FEATURE_BRANCH,
  FEATURE_BRANCHES,
  RELEASE_BRANCH,
  RELEASE_TAG,
  REQUIRED_WORKFLOWS,
  RELEASE_POLICIES,
  validateCandidate,
};