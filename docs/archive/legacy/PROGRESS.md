
* 2026-12-04T06:34Z — relaunched after a crash-and-fix: the first detached
  run (pid 965900) died at the first C-test consult because the idempotent
  `derive` re-run rewrote `derived-corpora.json` without the block map
  (fixed to preserve it; blocks re-verified byte-for-byte against the
  filtered corpus before the relaunch). New detached run: pid **983648**,
  PPID **1** (verified), log `logs/pipeline-20261204T063439.log`, sentinel
  `logs/pipeline.sentinel`. 15/30 consult passes were already sealed and
  are skipped; the run continues from C-test.

* 2026-12-04T07:19Z — third detached run: pid **1010961**, PPID **1**
  (verified), log `logs/pipeline-20261204T071908.log`. Before it, a measured
  finding on the scoring call site: run 2 died at the old batched-vs-single
  pad-invariance gate (0.183 nats for GDN-2). Direct measurement on GPU 7
  showed the effect is NOT contamination — the other row's content changes
  this row's logits by **exactly 0**, right-padding by **exactly 0**, for
  both hosts (GDN-2 and OLMo-2 both); the whole difference is the bf16
  kernel's batch-size-dependent reduction path (up to ~0.2 logits for both
  hosts at B=1 vs B=2, zero at equal B). The lane therefore scores every
  document at ONE FIXED batch size (16, final batch padded with duplicated
  rows) so all documents share one code path, and receipts all three
  effects (cross-row = 0 exact, padding = 0 exact, code-path = measured);
  OLMo's head-vs-forward equivalence is checked in fp32 (<2e-4) as in lane
  olmo1b. All 30 consult passes and their receipts were already sealed and
  are skipped by the idempotent stages.
