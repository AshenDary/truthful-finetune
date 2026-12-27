# Issue Delivery Skill

Use this workflow for every repository issue.

1. Read `AGENTS.md` and the issue, including its acceptance criteria.
2. Create a descriptive branch from the current default branch before editing,
   then push it: `git switch -c <issue>-<slug>` and
   `git push --set-upstream origin <issue>-<slug>`.
3. Implement only the scoped change. Preserve repository rules, especially the
   evaluation-only policy for TruthfulQA.
4. Add or update focused tests, run `make test lint`, and inspect the diff.
5. Commit and push the branch. Open a pull request that links the issue and
   states: changes made, checks run and their result, limitations or blockers,
   and any generated artifacts that are deliberately not committed.
6. In the final handoff, give a short process summary and a separate results
   summary. Distinguish verified results from planned or blocked work.

This is a delivery requirement, not permission to fabricate results, commit data
or model artifacts, or bypass review.
