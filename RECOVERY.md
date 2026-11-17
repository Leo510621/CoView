# CoView recovery copy

Prepared on 2026-11-17 from separately retained project material. The original GPU host could not be inspected over SSH. This is recovery history. The original repository history and the final contents of the damaged disk are unknown.

- The branch recovery/2026-11-09 contains the 89 files in the saved source release from November 9.
- The branch recovery/2026-11-13 preserves the November 11 R6 source tree from graduation-jp at /home/graduate/tools/coview/r6/tree. At the repository root, its 105 Python and three YAML files include 66 project src files, 36 tests, four files under verl/, and two experiment configs. The R6 snapshot is stored as found. The partial verl/ directory holds only the files present in the backup.
- recovery-materials/server-tools/ contains separately preserved CoView scripts from the prod, q27, valbs, mmfix, selaudit, supfix and hygiene directories. These are supplemental development files. Their presence does not establish which patches were deployed.
- recovery-materials/local-selector/ contains six local 32B selector scripts saved in the DeepSeek workspace.
- The separately located rescue-20261113/run backup on graduation-jp contains training records and checkpoint files under global_step_115. These are not included in this code bundle. Checkpoint resumption was not tested.
