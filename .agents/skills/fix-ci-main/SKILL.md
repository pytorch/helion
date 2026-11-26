---
name: fix-ci-main
description: Fix a CI job failing on pytorch/helion's main branch, and, when only main's CI runs the failing test, prove the fix by running main's CI on its pull request (the ciflow/main tag). Auto-activate when the user reports a failing CI job or test on main.
---

# Fix a CI failure on main

1. **Find it.** The failing tests, and the same job in earlier main runs:
   failing since one commit is a regression, now and then a race or a
   timeout. Main's runs cancel each other, but a cancelled run's finished
   jobs still count. A worker that crashed with no traceback may have hit
   the timeout, the OOM killer or a native crash: confirm which.
2. **Check for a fix in flight** (`gh pr list --search`). If there is one,
   verify it on origin/main and report instead of writing another.
3. **Fix.** Reproduce with the job's settings, fix in a stack of its own off
   origin/main, show the failing case failing before and passing after, run
   the lanes, autoreview, commit.
4. **Move it to the pull requests.** A test that failed on main because
   only main ran it leaves the slow tier in the fix: drop its
   `@pytest.mark.slow`, so the pull requests that could break it next run
   it, AGENTS.md's exception to its slow-tier rule. A failure in a
   `"pr": false` job still needs step 5.
5. **Main-only job.** Pull requests skip the `"pr": false` jobs, so when
   the test failed in one of them, the fix's pull request can pass without
   running it. Then run Tests on it as on main: the `ciflow/main` label
   (the bot moves the tag on each update), or the tag pushed by hand,
   `git push -f origin <head sha>:refs/tags/ciflow/main/<PR number>` (again
   after each update). Either starts a full main run, so both are the
   user's call. The run shows in the pull request's checks. A tag runs the
   tagged tree's own workflow files with the repository's secrets and OIDC
   token: use either only on a pull request whose every commit, `.github/`
   included, you have read (a fork's edit could aim them at publishing).
6. **Confirm.** Creating the pull request is the user's call. The jobs that
   failed on main must pass in its checks, or for a main-only job in the
   ciflow/main run. Then remove the label, or delete the tag
   (`git push origin :refs/tags/ciflow/main/<PR number>`).
