# AMDE V8 Branching Strategy

## Five Long-Lived Branches

`lntangu/amde-v8-foundation` maintains exactly five permanent long-lived branches:

| Branch | Purpose | Default PR Target | Direct Feature Dev? |
|---|---|---|---|
| `main` | Official stable product source, release-ready docs, reproducible builds, release manifests | — (default branch) | **NO** |
| `develop` | Active integration, cross-module development, regression verification, RC preparation | `main` (after qualification) | Short-lived branches merge here |
| `experiment` | Experimental algorithms, discovery hypotheses, benchmarks, negative results | Explicit reviewed PR after evidence + tests | `research/*`, `experiment/*`, `benchmark/*` |
| `docs` | Consolidated documentation taxonomy, internal non-secret engineering notes | `main` (reviewed PR) | Documentation PRs only |
| `failure-knowledge` | Permanent structured engineering failure database and prevention-rule candidates | Reviewed prevention/knowledge promotion to AGKTI | Evidence-backed records only |

## Short-Lived Branch Naming

Allowed short-lived prefixes:
- `feature/<slug>` → targets `develop`
- `fix/<slug>` → targets `develop`
- `hotfix/<slug>` → targets `main` (then explicitly cherry-picked/merged to `develop`)
- `maintenance/<slug>` → targets `develop`
- `research/<slug>` → targets `experiment`
- `experiment/<slug>` → targets `experiment`
- `benchmark/<slug>` → targets `experiment`

`<slug>` uses lowercase ASCII letters, digits, and hyphens (`[a-z0-9-]+`).

## Confidentiality Boundary

A Git branch is **not** a security boundary. Never commit secrets, tokens, private keys, personal data, or material requiring narrower ACLs than the repository itself. Store sensitive material only in an authorized secret store and keep safe pointers only.

## Immutable References

- Existing release tags (`v7.5.0-foundation-freeze`, `v8.0.0rc1`, `v8.0.0rc1-classic`, `v8.0.0rc1-aim`, `v8.0.0rc1-full`) are permanent and immutable.
- External workstreams (V7.5, AGKTI, upstream, AIM ULTRA GA) remain untouched and isolated.
