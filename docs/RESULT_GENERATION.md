# Emended Generation: Result Note

**Question.** The archive improves bits/byte (Olmicro ladder: 15.5–18.3 %) and the
model's choices (top-1 +1–2 pp, argmax flips net-right ~2:1). Does generation
improve, and if not, why not, and what fixes it?

**Answer, in four measured steps.**

## 1. Decisions improve (gentest)

On held-out positions, the gated mixture moves the argmax on 6.4–9.6 % of
positions; 43–50 % of flips are host-wrong→mix-right against 21–30 % right→wrong.
Top-1 accuracy rises +1.08/+1.13/+2.05 pp (Olmicro-1.4B/2.7B/Qwen3-8B).
Lower bpb is genuinely better argmax, not just calibration.

## 2. Naive generation does not improve — the tokenisation mismatch (charbyte)

Copy fidelity is exactly 0.00. Decomposition of the first divergent step (18
known trajectories): the archive is still **perfect** there (depth 1024,
width 1, predicted byte == true byte), but in 12/18 cases the byte-consistent
token sits at vocabulary rank 15–9,202 — outside the host's top-8; in 4/18 the
shortlist offers only wrong-tail tokens; in 2/18 a confident-wrong host outvotes
the archive at full weight. After one divergence, support never returns to
depth 1024 (0 of ~610 post-divergence steps). The often-quoted "byte in
shortlist 84–88 %, followed 75–76 %" rates are frequent-byte noise — the
negative control (prompts the archive cannot extend) shows the same rates.
Widening the shortlist does not fix it: fidelity peaks at k=64 (5.5–10.9 %)
and declines beyond, as renormalisation divides λ among more consistent tokens
(z: 1.5→5.5; λ/z: 0.26→0.07).

## 3. Hard byte-consistency fixes it (tokfix)

Masking the distribution to tokens consistent with the archive's predicted
byte (full-vocabulary construction, not within top-k) restores copy fidelity
from 0.00 to **1.000** exact@64 and exact@120 on every long-extension prompt,
every host, greedy and sampled. Degeneration reverses: greedy loop rate falls
*below* archive-off (0.288→0.153 on Olmicro-1.4B). Blinded pairwise judges
(DeepSeek deepseek-4.1-flash, GLM glm-5.3, temperature 0, both orders, 98.2 %
inter-judge agreement) flip from preferring archive-off 75–78 % to preferring
the fixed arm **96.2 % / 95.6 %**. The fixed path also improves bpb over both
archive-off and the unfixed mixture. The full-vocabulary construction is
load-bearing: 74–112 emitted tokens per host sat outside the host top-8; in
31–57 steps the shortlist could not express the archive's byte at all.

## 4. Continuation-space sampling does not; copy-mode does (confsamp)

- Sampling top-k/top-p over the archive's continuation fanout (candidates from
  the vocabulary, not the host shortlist) lengthens divergence-free runs
  2.8–8× but reaches exact@120 on 0/108 known items and *fails the lane rule*
  on decision metrics (Δtop-1 −0.03, CIs below zero). Mixing cannot cross the
  ~0.9³⁰ wall: per-step consistency is high, but the product is not.
- Copy-mode generation (emit the verified-LCP continuation's bytes directly
  while the gate's own confidence λ ≥ ½, re-sync the carried node, host samples
  elsewhere) achieves exact replay 54/54 at 150/150 bytes, copy-byte accuracy
  0.92 vs host 0.64 at triggered positions, and judge preference 92.8 %
  (DeepSeek) / 97.8 % (GLM) on long-extension prompts — but 0.16/0.19 on
  short-extension prompts, where it must stay off.

## 5. Head-to-head and the boundary that is still wrong (genpath)

Five arms, three hosts, 1,890 items, 1,512 blinded judgments. On long-extension
prompts every byte-consistent arm reaches exact@64 = exact@120 = 1.000 and
judges ratify: hybrid 93.1 % (DeepSeek) / 95.9 % (GLM), matching copy-mode.
Two amendments to the earlier picture:

1. **The mask's token-interface copy equals byte-splice copy on LONG** — the
   tokenizer no longer matters once consistency is enforced; masking,
   copy-mode, and the hybrid are equivalent at 1.000 fidelity.
2. **The λ ≥ ½ gate boundary is NOT a verbatim-support detector.** On
   short-support text it fires on a third of the bytes (copy share 0.33), and
   every archive arm is then judged *worse* than the host (hybrid 6.8 %/11.3 %
   vs archive-off). The 16-byte LCP commitment collapses copy events 5.2 → 1.1
   per item but not total copy share (0.30 → 0.33): the failure is the switch
   firing at all, not span length. The learned gate knows *how confident to
   be*, not *whether the archive verbatim holds the continuation* — those are
   different functions, and the second one is still open.

The shipped path (frozen λ, silent outside verbatim support) needs an explicit
support detector; the data says neither the LCP commitment nor support depth
alone suffices. The packaged `LogitsProcessor` is bit-for-bit identical to the
host when disabled (greedy and sampled), carries the node at one archive call
per byte, and verifies frozen-gate sha256 at load.

## Conclusion

The archive's **generation** value is verbatim retrieval of what it uniquely
holds — not a distributional prior over tokens. The mixture (four-scalar gate)
is the right mechanism for scoring and decisions; the surface text wants the
copy. The generation path is two-regime: byte-consistent (masked sampling or
LCP copy) where the archive verbatim holds the continuation, the host's own
distribution everywhere else. The regime switch is the remaining open design
question: the gate's confidence is not a support detector.

Judging discipline: blinded rubric, both orders, temperature 0, exact model
ids recorded; raw responses retained. Known confound, disclosed: archive-on
text is cheaper under its own arm and *more* expensive under the frozen host,
so likelihood-based judging is invalid — the rubric is pairwise and blinded.
Population label for all scoring tables: in-container Pile; host exposure
likely and unverified.

Receipts: `/mnt/nvme2n1/erikg/emend/{gentest,charbyte,tokfix,confsamp}/RECEIPT.md`.
