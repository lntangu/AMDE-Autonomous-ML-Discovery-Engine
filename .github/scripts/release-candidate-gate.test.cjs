"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { RELEASE_POLICIES, validateCandidate } = require("./release-candidate-gate.cjs");

const candidateSha = "c".repeat(40);
const mergeSha = "a".repeat(40);
const feature = "release/amde-v7-1-stable";
const release = "release-amde-automl";
const workflows = ["ci.yml", "v7-rust-acr.yml"];

function passingRuns(sha, branch) {
  return Object.fromEntries(workflows.map((workflow) => [workflow, [{
    workflow,
    head_sha: sha,
    head_branch: branch,
    event: "push",
    status: "completed",
    conclusion: "success",
  }]]));
}

function tagEvidence(overrides = {}) {
  return {
    eventName: "push",
    ref: "refs/tags/v7.1.1",
    sha: mergeSha,
    pullRequest: {
      number: 25,
      merged: true,
      headRef: feature,
      headSha: candidateSha,
      baseRef: release,
      mergeCommitSha: mergeSha,
    },
    mergeCommitParents: ["d".repeat(40), candidateSha],
    releaseBranchReachable: true,
    featureWorkflowRuns: passingRuns(candidateSha, feature),
    releaseWorkflowRuns: passingRuns(mergeSha, release),
    ...overrides,
  };
}

test("accepts a feature branch candidate only at its exact tip with both push workflows", () => {
  const result = validateCandidate({
    eventName: "push",
    ref: `refs/heads/${feature}`,
    sha: candidateSha,
    featureBranchTip: candidateSha,
    workflowRuns: passingRuns(candidateSha, feature),
  });
  assert.equal(result.kind, "feature-branch");
  assert.equal(result.candidateSha, candidateSha);
});

test("accepts a tag for a merged PR after source and merge commit CI pass", () => {
  const result = validateCandidate(tagEvidence());
  assert.equal(result.kind, "release-tag");
  assert.equal(result.candidateSha, candidateSha);
  assert.equal(result.releaseSha, mergeSha);
});

test("rejects a tag that points to a SHA other than the PR merge commit", () => {
  assert.throws(() => validateCandidate(tagEvidence({ sha: "b".repeat(40) })), /does not equal PR #25 merge commit/);
});

test("rejects a tag when release PR is not merged", () => {
  assert.throws(() => validateCandidate(tagEvidence({
    pullRequest: { ...tagEvidence().pullRequest, merged: false },
  })), /Merged release PR is not confirmed/);
});

test("rejects a merge commit that does not contain the verified PR head", () => {
  assert.throws(() => validateCandidate(tagEvidence({ mergeCommitParents: ["d".repeat(40)] })), /not a parent of merge commit/);
});

test("rejects missing exact-SHA AMDE CI", () => {
  const runs = passingRuns(mergeSha, release);
  runs["ci.yml"] = [];
  assert.throws(() => validateCandidate(tagEvidence({ releaseWorkflowRuns: runs })), /Missing successful ci\.yml push CI/);
});

test("rejects missing exact-SHA native ACR push CI", () => {
  const runs = passingRuns(mergeSha, release);
  runs["v7-rust-acr.yml"] = [];
  assert.throws(() => validateCandidate(tagEvidence({ releaseWorkflowRuns: runs })), /Missing successful v7-rust-acr\.yml push CI/);
});

test("rejects a merge commit that is not reachable from the release branch", () => {
  assert.throws(() => validateCandidate(tagEvidence({ releaseBranchReachable: false })), /not verified reachable/);
});

test("accepts release/amde-v7-1-publication-polish branch-gate and tag-gate", () => {
  const polish = "release/amde-v7-1-publication-polish";
  const branchRes = validateCandidate({
    eventName: "push",
    ref: `refs/heads/${polish}`,
    sha: candidateSha,
    featureBranchTip: candidateSha,
    workflowRuns: passingRuns(candidateSha, polish),
  });
  assert.equal(branchRes.kind, "feature-branch");
  const tagRes = validateCandidate(tagEvidence({
    pullRequest: { ...tagEvidence().pullRequest, number: 26, headRef: polish },
    featureWorkflowRuns: passingRuns(candidateSha, polish),
  }));
  assert.equal(tagRes.kind, "release-tag");
  assert.equal(tagRes.candidateSha, candidateSha);
});

test("rejects an unapproved source branch PR on release tag", () => {
  assert.throws(() => validateCandidate(tagEvidence({
    pullRequest: { ...tagEvidence().pullRequest, headRef: "feature/random-branch" },
  })), /does not match the approved release branches/);
});

test("v7.5 policy enforces AIM ULTRA workflows and QUAL-003 external operator gate", () => {
  const v75 = RELEASE_POLICIES["v7.5"];
  const v75Branch = "amde/v7.5-foundation";
  const v75Wfs = v75.requiredWorkflows;
  const makeV75Runs = (sha, branch) => Object.fromEntries(v75Wfs.map((wf) => [wf, [{
    workflow: wf,
    head_sha: sha,
    head_branch: branch,
    event: "push",
    status: "completed",
    conclusion: "success",
  }]]));
  const baseEv = {
    eventName: "push",
    ref: "refs/tags/v7.5.0",
    expectedTag: "v7.5.0",
    sha: mergeSha,
    pullRequest: {
      number: 44,
      merged: true,
      headRef: v75Branch,
      headSha: candidateSha,
      baseRef: release,
      mergeCommitSha: mergeSha,
    },
    mergeCommitParents: ["d".repeat(40), candidateSha],
    releaseBranchReachable: true,
    qual003ExternalVerified: true,
    featureWorkflowRuns: makeV75Runs(candidateSha, v75Branch),
    releaseWorkflowRuns: makeV75Runs(mergeSha, release),
  };

  assert.equal(validateCandidate(baseEv, v75).kind, "release-tag");
  assert.throws(
    () => validateCandidate({ ...baseEv, qual003ExternalVerified: false }, v75),
    /QUAL-003 \(Q-10\) independent third-party operator receipt is not verified/
  );
  const missingQual = makeV75Runs(candidateSha, v75Branch);
  missingQual["qual003-replay.yml"] = [];
  assert.throws(
    () => validateCandidate({ ...baseEv, featureWorkflowRuns: missingQual }, v75),
    /Missing successful qual003-replay\.yml push CI/
  );
});

test("publish-pypi.yml keeps default dispatch build-only and never triggers on v7.x/v8.x/aim-ultra tags", () => {
  const wfPath = path.join(__dirname, "..", "workflows", "publish-pypi.yml");
  const wf = fs.readFileSync(wfPath, "utf8");
  assert.match(wf, /publish_to_pypi:/);
  assert.match(wf, /default:\s*false/);
  assert.match(wf, /inputs\.publish_to_pypi\s*==\s*true/);
  assert.match(wf, /tags:\s*\n\s*-\s*'v6\.\*'/);
  assert.doesNotMatch(wf, /refs\/tags\/v7|refs\/tags\/v8|refs\/tags\/aim-ultra/);
  assert.match(wf, /environment:\s*\n\s*name:\s*pypi/);
});
