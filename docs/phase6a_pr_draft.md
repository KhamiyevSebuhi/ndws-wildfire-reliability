# Draft pull request: audited NDWS model studies and final reporting

## Scope

Integrate Ferid's additions to the shared NDWS trainer and 25 verified
validation experiments. Include architecture and transfer configurations,
focused regression tests, experiment tooling and small metadata, Phase 6A
results, and IEEE fragments. The review should preserve original run
provenance. The PR excludes NDWS arrays, caches, checkpoints, and handoff ZIPs.

The main roster proposal preserves three seeds of each replicated
configuration. Seven seed-42 observations remain exploratory. Standard
U-Net has the highest replicated AP; shared-LR ImageNet SegFormer improved
against its matched scratch seeds. The weighted-loss, hybrid, and
differential-LR screens do not justify a primary roster promotion under
their prespecified criteria. The Sentinel-2 study remains provenance-blocked.

## Review and integration

1. Senan and Sebuhi review model dispatch, optimizer groups, validity masks,
   train/validation guards, export ordering, checkpoint restore, and baseline
   interface. Yaqub verifies the bundle and specifies calibration inputs
   and scorer alignment. The report owner integrates the small TeX fragments.
2. Use the frozen commit and compare against the current remote. If its
   history changes, review the merge bases again. Keep the optional Huot
   benchmark in a separate review.
3. After team approval, use a clean integration checkout. Example commands
   for a local review rehearsal, with no remote branch writes:

~~~powershell
git fetch origin --no-tags --no-prune
git merge-base origin/main feat/ferid-performance-improvement
git diff --stat origin/main...feat/ferid-performance-improvement
git switch -c review/ferid-phase6a origin/main
git merge --no-ff --no-commit feat/ferid-performance-improvement
git diff --cached --check
~~~

4. Inspect staged files, run safe focused tests, and confirm required
   historical provenance commits remain reachable. Keep test authorization
   as a separate team decision. Open a PR only through the team's approved
   process.
