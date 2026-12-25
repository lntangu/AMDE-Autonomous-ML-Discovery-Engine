# Git History and Tag Preservation Report

- Primary repo `release-amde-automl` (`1c7b138`), `amde/v7.5-foundation` (`8122a335`), all `14` primary tags (incl. `v6.0.0`, `v7.1.1`, `aim-ultra-ga-20261224`), and all `14` GitHub Releases remain untouched.
- Private V8 commit graph (`45` commits, `5` branches, `4` RC tags peeling to `22183207`) preserved offline in `AMDE_V8_PRE_UNIFICATION_20261225_104654Z.bundle` (`c04182c0...`); sanitized content imported cleanly into public `main` so zero private local paths leak via historical private commits.
- `main`, `develop`, `experiment`, `docs`, and `failure-knowledge` established as the 5 synchronized long-lived branches.
