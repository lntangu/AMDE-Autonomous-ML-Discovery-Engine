# FK-SEC-SYMLINK-PACK — domain_packs.py called .resolve() before .is_symlink(), weakening symlink rejection check

- **Category:** `security-findings`
- **Evidence Class:** `REAL_DEFECT`
- **Lifecycle State:** `REGRESSION_VERIFIED`
- **Root-Cause Confidence:** `VERIFIED`
- **Affected Component / Version:** `src/amde_v8/domain_packs.py` / `pre-f93126e`
- **First Known Commit / Run:** `f93126e1e646d61d9f5f185cb5ef6164c18a16d0`
- **Environment:** POSIX/Windows domain pack loader
- **Last Reviewed:** `2026-12-25`

## Expected vs. Observed
- **Expected:** Reject symlinked paths before canonicalizing them.
- **Observed:** Calling Path.resolve() prior to is_symlink() dereferenced the link, hiding the symlink from the subsequent guard.

## Root Cause
Check-order inversion between path canonicalization (.resolve()) and symlink detection (.is_symlink()).

## Resolution
Checked raw path.is_symlink() before resolve() in f93126e1e646d61d9f5f185cb5ef6164c18a16d0 with regression test.

## Regression Test & Prevention Rule
- **Regression Test:** `tests/test_v8_domain_packs.py::test_domain_pack_rejects_disallowed_op_untrusted_entrypoint_and_symlink`
- **Prevention Rule:** `RULE-CHECK-SYMLINK-BEFORE-RESOLVE`
- **AGKTI Reference:** `null`
