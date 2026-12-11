# Generating Emender
## Exact sequence memory, learned integration, and verified action — a research program

Status: 2026-12-11. Name: **Generating Emender**. This document is the
working roadmap. It is a plan, not a claim that the later rungs are done.

---

## 1. The thesis

A language model has two very different kinds of knowledge available to it.

- **Parametric knowledge** is broad, lossy, and compositional. It supports
  translation, analogy, abstraction, and action in novel situations, but it
  can be wrong with complete confidence.
- **Exact sequence memory** is narrow, faithful, and silent outside its own
  coverage. A corpus index can return the exact continuation, the exact
  document, or the exact state of a file, but it cannot synthesize a fact that
  is not there.

The program is to make these two knowledge systems cooperate without averaging
them into a blur. The archive proposes and cites; the model judges and acts;
the integration policy decides when each is entitled to speak.

The strongest version of the claim is not “retrieval improves language
models.” It is:

> Exact sequence memory can be turned into a reliable source of generation and
> action when possession is proved, matches are represented in the right
> units, delivery is learned rather than assumed, and silence is a trained
> action. The research object is the integration policy, not the index alone.

The name **Generating Emender** is deliberate. Emendation is not amendment by
weight update; it is correction against an explicit source. “Generating” is
where the project is going: from compression and grounded generation to
verified action. The archive does not replace generation. It constrains it.

## 2. The four claims that must not be conflated

The program has repeatedly confused itself by sliding between four different
claims. They have different rules for self-matches, different metrics, and
different failure modes.

| claim | self/corpus rule | proper evidence |
|---|---|---|
| **C1. Compression** | in-index; the indexed corpus is the data being modeled | bits/byte, sign tests, latency |
| **C2. Grounded generation** | source may be in-index; every answer must still be checked for claim support | pairwise judged quality + claim verification |
| **C3. Held-out memory** | document-disjoint or otherwise answer-free retrieval | possession, EM/F1/containment, measured external redundancy |
| **C4. Action** | task state and evidence rules explicit per task; execution is the verifier | verified success, subgoals, invalid-action rate, compute/latency budget |

A result in one row is not evidence for another row. In particular:

- A compression result is not weakened by the fact that the index contains
  the corpus. That is the compression setting.
- A grounded-generation win does not establish held-out generalization.
- A held-out QA null does not refute the in-index mechanism.
- A terminal solve-rate null does not refute memory when the host is at the
  floor of the task distribution.

The first rule of the program is to name the row before designing the test.

## 3. What the existing evidence actually establishes

The roadmap starts from measured assets, not aspiration. Each is stated with
its limiting condition.

1. **The channel is open for learned maps.** An oracle writer improved bpb by
   −0.143 with a 200/200 sign test. Fixed wiring with the same perfect input
   did almost nothing. Integration must be learnable; it cannot be assumed.
2. **Corpus evidence is much narrower than channel capacity.** The real-corpus
   writer effect was about −0.00112 bpb, shuffle-controlled. The gap between
   capacity and evidence is the research problem.
3. **Representation is a first-order variable.** Match-local ±750 B blocks
   turned “the host reads but does not use” into +0.708 bpb on the frozen host.
   The issue was the units of memory, not merely its existence.
4. **Grounded generation can be better and truer at once.** In the judged
   document-work tournament, gated SHOW beat no-store 181:3, and unsupported
   claims fell by 20.8–45.3pp. This is a real generation effect, not a
   compression-only artifact.
5. **Silence is a capability.** Trained silence replaced the hand gate in the
   reader experiments; mismatch and absence harm fell toward zero. A memory
   system that cannot abstain is not deployable.
6. **Agreement is far more precise than uniqueness.** Requiring two places and
   identical continuations gave 99.14% precision at 3.32% coverage, versus
   0.70% coverage at 73.5% precision for uniqueness. Most positions should be
   silent.
7. **Refresh positioning is a distinct mechanism from volume.** The trained
   loop beat single consult, and the volume-matched control isolated placement
   as the variable. A later causal control was required; an early draft that
   moved future-derived blocks to the front was caught as leakage and
   discarded.
8. **The terminal experiments did not test the system.** A stock 14B with a
   toy task-local file index is not the Emender mechanism, and a host at 0/10
   on hard tasks is out of band. The resulting “thinking is closed” statement
   is retracted as a general claim. It remains a local result about those
   cells only.

These are the assets. None licenses a general claim about action. They do
justify a focused program to make exact memory usable by a policy.

## 4. The two similarity spaces

The bioinformatics analogy is useful if taken seriously.

Sequence alignment does not begin by comparing whole genomes conceptually.
It finds **seeds**: exact or near-exact local matches. It then extends them,
allows gaps and mismatches, scores them with a substitution model, and only
then assembles a global relationship.

The analogue here is:

- **Exact sequence space**: maximal exact matches, mismatch-tolerant seeds,
  spaced seeds, gapped extension, document-aware alignment. This space is
  discrete, checkable, and citable.
- **Conceptual similarity space**: what the model has learned through
  compression and training. It is continuous, lossy, and capable of mapping
  paraphrase, intent, code, entities, and one language into another.

The program needs both. Exact matching is the seed; conceptual similarity is
not a substitute for it, and exact matching is not a substitute for
conceptual reach.

Three consequences follow:

1. **Exact-only kernels will be brittle.** They fail under paraphrase,
   reordering, translation, and code-equivalent rewrites. The answer is not to
   abandon them; it is to add mismatch-tolerant and semantic query kernels
   that land back in exact, verifiable regions.
2. **Conceptual matching can be a “translation guide.”** A paraphrase, a
   cross-lingual gloss, a code/NL pair, a claim/evidence pair, and a
   task-state/command mapping are all guides from one representation to
   another. They should be explicit, logged artifacts, not invisible magic.
3. **Multi-hop is a graph traversal across these spaces.** An exact match
   leads to a document; an entity leads to a second document; a paraphrase
   leads to an exact span; a command schema leads to a file state. The query
   policy chooses the next edge.

The program should study language dependence explicitly. Models do not have
uniform competence across languages, code, and formal notations. A query
kernel or translation guide that works in English may fail in another
language. Every task family must state its language coverage and measure
per-language effects; “the corpus contains it” is not enough if neither the
query kernel nor the host can reach it.

## 5. The integration architecture

### 5.1 Offline representation

- Immutable corpus/source texts with sha256 receipts and document boundaries.
- Exact index (SXI2) with embedded document starts and `docstarts probe`
  provenance.
- Position-to-document mapping for document-disjoint evaluation and exact
  self-exclusion.
- Optional dense/BM25 index for semantic and lexical reach.
- A document/translation graph when one exists: links, citations, parallel
  texts, entity coreference, code/test pairs.

No task is admitted until its evidence can be located and its possession
status measured without the answer.

### 5.2 Query compiler

At refresh time, compile the live context into several query forms:

| kernel | purpose | failure mode |
|---|---|---|
| exact suffix / MEM | high-precision citation and continuation | paraphrase, reordering |
| shorter suffix/phrase | recall when the full suffix is absent | generic matches |
| spaced/gapped seeds | mismatch tolerance, alignment-like reach | false seeds |
| BM25 / entity | lexical/semantic reach over documents | topical but non-evidentiary matches |
| dense retrieval | conceptual reach | plausible but unfaithful neighbors |
| pointer/graph hop | follow a document/entity/claim link | drift from the task |
| generated query | model-proposed search action | hallucinated query, reward hacking |

Every candidate carries its kernel, score, document, span, and query text.
The harness must be able to answer: which kernel found this, and what did it
cost?

### 5.3 Match clustering

Do not treat retrieved positions as independent votes. Cluster them by:

- document id;
- maximal exact match length;
- continuation signature (e.g. next 16–32 bytes);
- local context similarity;
- query kernel/provenance.

Each cluster exposes: size, document diversity, MEM length, continuation
entropy/agreement, representative match-local blocks, and a next-byte or
next-chunk count distribution. Distinct continuations are represented as
distinct hypotheses, not collapsed into a false consensus.

### 5.4 Sparse memory set

Select K clusters (K small, typically 1–4). A cluster is admitted only if it
passes the current gate. The memory set may be empty. Each entry carries a
representative block, pointer, continuation distribution, and provenance.
This is the sparse attention target; the rest of the corpus is not in the
model’s context.

### 5.5 Consumers, in increasing capacity

- **A0 — analytic prior.** Convert continuation counts into a next-byte
  distribution and interpolate with the host distribution. This is the
  kNN-LM/Infini-gram baseline. The interpolation must be a function of host
  entropy and evidence agreement, not a constant.
- **A1 — learned gate.** A small classifier over host and cluster features
  decides silence, prior-only, SHOW, or write. It is trained on whether
  opening improves held-out NLL, not on retrieval confidence.
- **A2 — learned writer.** A small network consumes cluster features and the
  host hidden state and emits a logit correction or a few memory key/value
  vectors. Host frozen. This is the smallest adapter expected to learn the
  integration map that fixed wiring could not.
- **A3 — sparse memory attention.** Compress K clusters into K memory tokens
  and add one cross-attention adapter in upper host layers, with LoRA on host
  projections if needed.
- **A4 — query/refresh policy.** The controller chooses kernels, hops,
  refresh points, and stop/abstain actions. Train it only after the one-hop
  consumers work.

The adapter ladder is deliberate. We do not begin with RL, and we do not
pretend that a hand-set logit boost is a learned integration.

### 5.6 Rolling execution

At a refresh point:

1. compile queries from the current state;
2. retrieve from exact and conceptual kernels;
3. cluster and gate;
4. pay for positions/blocks only for admitted clusters;
5. deliver through the selected consumer;
6. continue decoding/acting while the next query is in flight when possible;
7. log every admission, refusal, byte, position, and latency.

The position path is not allowed to block decode by default. The budget
controller may reduce K, increase the refresh interval, or fall back to
prior-only mode. Silence is always available.

### 5.7 The gate

The gate is a policy, not a threshold on similarity. Its inputs include:

- host entropy and top-token margin;
- MEM length and cluster agreement;
- document diversity and provenance;
- coverage and answer-free possession evidence;
- query kernel identity;
- expected bytes/latency cost;
- task phase (planning, execution, verification).

It has four actions: silence, prior-only, SHOW, and write. It is trained with
calibration loss and counterfactual evidence: shuffled continuations,
wrong-document blocks, and mismatched queries must not produce an open gate.
Fresh-material false opens are the primary safety metric.

## 6. The adapter ladder in detail

The program should build the simplest thing that can succeed, in order.

### A0 — analytic continuation prior (days)

Input: exact MEM/branch histogram. Output: a distribution over next bytes.
Interpolation weight is a function of host entropy and agreement. No host
training. This is the baseline that proves whether exact sequence statistics
are useful at all on the task.

### A1 — learned gate (small)

Frozen host. Logistic regression or a 2-layer MLP. Target: whether opening
the candidate improves held-out NLL. Metrics: open rate, harmful-open rate,
precision, coverage, calibration, and bpb on both sides of the gate.

### A2 — learned writer (small)

Frozen host. A small network maps cluster features and the final hidden state
to either a logit correction or a few memory vectors. Train with NLL, gate
calibration, evidence-shuffle penalties, and a byte/latency cost. This is the
first serious test of whether integration is learnable at small scale.

### A3 — sparse memory attention (medium)

One cross-attention adapter in upper layers; LoRA on q/k/v/out. The host can
now attend to memory tokens directly rather than reading them as text. Train
with the same controls and with host weights initially frozen, then unfreeze
LoRA only.

### A4 — query/refresh policy (only after A2/A3 wins)

Actions: issue kernel query, follow pointer, read cluster, refresh, stop,
abstain. Train from execution-verified traces and then RL or DAgger-style
aggregation. The policy gets a query/byte/latency budget.

The ladder is a stopping rule, not a formality. If A1 cannot learn a safe
gate, A3 will not rescue it.

## 7. The benchmark contract

Every experiment must satisfy this contract before results are interpreted.

1. **Name the claim row (C1–C4) in the first line.**
2. **Prove memory necessity.** An oracle/necessity control must show that the
   task is memory-limited. If removing memory does not change success, the
   task is not a memory task.
3. **Prove possession.** Report the fraction of the test set for which the
   store could contain the answer, computed without the answer.
4. **Report the self-match rule.** In-index compression and document-disjoint
   QA must never share a fixture silently.
5. **Use positive controls that must work.** Self-included match-local blocks,
   oracle writer, or direct placement of the needed bytes. If the positive
   control fails, the harness is invalid.
6. **Use negative controls that must fail.** Shuffled blocks, wrong-document
   blocks, and mismatched queries must not improve the result.
7. **Use host-relative difficulty.** Select items where the host has partial
   success (roughly 10–30% for solve-rate metrics), or use dense subgoal
   metrics. Never claim a null from a floor or ceiling.
8. **Keep paired ids and exact tests.** Paired bootstrap CIs, exact sign tests
   for headline means, per-document/per-task sign tests where required, and
   EM beside containment/F1 when spans are involved.
9. **Keep a holdout.** Thresholds and templates are chosen on dev only, frozen
   in a constants file, and the test split is generated only after the dev
   bars are met.
10. **Measure the device and the latency.** Device printed, GPU-only model
    forwards, bf16 compute, no CPU inference, latency measured uncontended.
11. **Keep raw responses and provenance.** A reviewer must be able to recompute
    every number without re-calling the model.
12. **One writer per worktree; adversarial review before synthesis.** The
    reviewer is explicitly asked to find circularity, leakage, flattering
    comparators, and out-of-band controls.

The freeze rule is already in force: if the development host misses a
pre-registered bar, the test split is not run. The miss is recorded and the
next host is evaluated on development only.

## 8. The task ladder

The ladder is designed to make a null informative. Each rung has a
pre-registered pass condition and a reason to stop.

### R0 — planted sequence redundancy

Synthetic documents with controlled occurrence counts, continuation agreement,
MEM length, and hop structure, embedded in the 10 GB corpus as distractor
background.

- **Question:** can the policy recover and use exact sequence evidence?
- **Controls:** self-exclusion, document-disjoint, shuffled continuations,
  wrong-document blocks, oracle blocks.
- **Pass:** reproducible bpb/task improvement at the gate, with zero
  CI-excluded harm on fresh material and valid latency.

### R1 — external redundancy and paraphrase

The same evidence expressed with mismatch, reorder, paraphrase, translation,
or code-equivalent surface forms.

- **Question:** can gapped/conceptual query kernels land back in exact
  evidence?
- **Pass:** improvement over exact-only kernels, with provenance for every
  bridge. If exact-only is enough, the extra kernels are not justified.

### R2 — memory-necessary executable micro-tasks

Randomized file/data/command tasks whose required facts are in planted
corpus documents, verified by execution and subgoal checks.

- **Question:** does memory improve verified action, not just text?
- **Controls:** oracle memory and necessity ablation must move success in
  opposite directions. Difficulty is calibrated per host to the 10–30% band.
- **Pass:** memory-on improves verified success over no-memory at the same
  host and budget, with the oracle and necessity controls behaving correctly.

This is the first rung allowed to make an action claim.

### R3 — multi-hop document/action tasks

Tasks requiring one exact or conceptual hop to a bridge document/entity, then
to the evidence, with execution-verified answers.

- **Question:** can the query policy traverse the similarity graph without
  drifting?
- **Pass:** hop budget respected, each hop logged, and improvement over
  single-hop retrieval at equal byte/latency budget.

### R4 — real terminal/code tasks in band

Real tasks admitted only if they pass the oracle-memory and necessity screens
and the host is in band.

- **Question:** does the result transfer to naturally occurring task state?
- **Pass:** verified success improvement, subgoal/invalid-action improvement,
  and no reliance on an out-of-band host.

### R5 — target-host replication

Repeat the frozen pipeline on the target host after the driver/stack upgrade.
No threshold changes on the target test set.

The ladder is a stopping rule. A null at R2 does not license a claim about
R4; it localizes the failure to the memory-necessary action regime.

## 9. Hosts and the thinking axis

Hosts are chosen for the question, not for convenience.

| host | role |
|---|---|
| Qwen3-4B (hybrid) | smallest switchable-thinking host for rapid policy/adapter iteration |
| Qwen3-4B-Thinking-2507 | specialist upper bound only; not a clean on/off control |
| Qwen3-8B | continuity host already instrumented; switchable thinking |
| Qwen3-30B-A3B-FP8 | current development host and realistic agentic cadence |
| Qwen3-Coder-30B-A3B-Instruct-FP8 | non-thinking coding capability baseline |
| Qwen3-14B | continuity and floor/ceiling calibration only |
| Qwen/Qwen4-35B-A3B-FP8 | target host once the CUDA-13 / driver path is available |

Qwen3.5-2B/4B/9B are candidates for a faster ladder, but their reasoning-control
semantics must be verified before they become experimental hosts.

Thinking is a separate factor, not a property to be declared closed:

- run thinking on/off on the same host, in the same in-band task family;
- match token/compute budgets (thinking tokens are not free relative to extra
  retrieval/action steps);
- measure whether thinking changes query quality, gate decisions, subgoals,
  and verified success — not just whether final solve rate moves;
- only test thinking where the host has partial competence and a memory/action
  interface it can use.

The earlier extraction/easy-terminal cells do not meet those conditions and
remain local results.

## 10. Multilingual and cross-representation memory

The sequence-similarity/conceptual-similarity distinction is sharpest across
languages. The program should include:

- parallel and near-parallel documents with explicit provenance;
- cross-lingual query kernels (dictionary, transliteration, translation,
  multilingual dense retrieval, model-generated query);
- code/natural-language and schema/state translation guides;
- per-language possession, gate, and success metrics;
- a test that a bridge retrieves the same evidence in two languages, and a
  test that a bridge does not invent evidence where the corpus lacks it.

Language coverage is a claim to measure, not a property to assume.

## 11. Phased execution plan

### Phase 0 — freeze the measurement substrate

- Freeze corpus/container/source hashes and document maps.
- Land the match-cluster featurizer and cached cluster features.
- Land the benchmark contract tests: self-exclusion, positive controls,
  negative controls, answer-free possession, bit-identical silence.
- Deliverable: a fixture/receipt bundle that an independent reviewer can
  recompute.

### Phase 1 — A0/A1/A2 on the 10 GB slice

- Build planted-redundancy R0/R1 fixtures.
- Implement analytic prior, learned gate, learned writer.
- Compare against no-store, shuffled evidence, and always-open.
- Go/no-go: a gate with zero CI-excluded fresh harm and a writer that beats
  the analytic prior on dev, at measured latency.

### Phase 0 status (2026-12-11)

Built and tested: match clustering and cache, planted R0/R1 corpus (10/10
mechanism checks), R2 executable micro-tasks with oracle/necessity controls,
and the confined Docker action runner. Full 24-task dev run on Qwen3-4B
(thinking off): oracle 24/24, no-memory 0/24, retrieved 17/24. Every
kv_config and log_repair task was solved; **multihop_endpoint was 1/8**. The
multihop trace showed the exact query-construction failure this program is
about: natural-language query suffixes select the wrong exact span, while
identifier kernels reach both the alias and endpoint documents. A query
compiler with identifier/suffix kernels is in smoke test. No test split has
been touched and no action claim is made.

### Phase 2 — memory-necessary executable tasks

- Build the R2 task generator with oracle and necessity controls.
- Calibrate difficulty per host.
- Train the policy on execution-verified traces.
- Go/no-go: a 4B host improves verified success with memory on, with the
  intended mechanism visible in the traces.

### Phase 3 — sparse attention and multi-hop

- Add A3 memory attention and pointer queries.
- Test on R1/R3 with hop budgets and provenance.
- Go/no-go: improvement over the best one-hop consumer at equal bytes/latency.

### Phase 4 — real task transfer

- Admit real terminal/code tasks only after the necessity and in-band screens.
- Run the thinking × memory factorial at matched budget.
- Replication on 8B and 30B-A3B before any broad claim.

### Phase 5 — target host and scale

- Serve Qwen4 on the official stack after the driver/system upgrade.
- Repeat dev on the target host; lock thresholds; run the test split once.
- Scale corpus size and task horizon independently, so possession and
  difficulty are never confounded.

## 12. Failure modes this program is designed to prevent

| failure | symptom | guard |
|---|---|---|
| possession error | “the method failed” on questions the store could not answer | answer-free possession report, oracle control |
| regime confusion | compression evaluated with QA self-exclusion, or vice versa | claim row named in the first line |
| wrong representation | “the host cannot use it” with head-1500 blocks | match-local blocks, representation ablation |
| out-of-band null | 0% or 100% solve rates | host-relative difficulty, dense subgoal metrics |
| mechanism substitution | stock host + toy index reported as the archive | mechanism checklist in the receipt |
| answer-key leakage | coverage/gates computed from gold | answer-free gate tests, unit tests for self-exclusion |
| flattering comparator | best arm hidden by a weak baseline | reviewer recomputes all arms; no-store always present |
| false confidence | fresh opens, always-show harm | agreement gate, hard negatives, silence action |
| latency theater | fast empty answers, unbounded LF tails | valid-offset checks, tail percentiles, async refresh |
| premature scaling | more parameters/corpus before a positive small result | phase gates and stop rules |
| unmeasured language transfer | English result assumed everywhere | per-language possession and effect tables |

The reviewer’s job is to find these, and the roadmap is written so that a
negative result usually identifies which row to fix next.

## 13. What the first real success looks like

The immediate target is not “10 GB improves Terminal-Bench.” It is:

> On a task family where memory is provably necessary, a 4B host improves
> execution-verified success with memory on, using a trainable exact-memory
> policy, with oracle and no-memory controls, an in-band difficulty estimate,
> honest latency, and an independent reproduction.

Then the same artifact must transfer to 8B, 30B-A3B, and Qwen4 without
changing the test set or thresholds. If it does not transfer, the host
interaction is itself a result and the policy must be conditioned on host
uncertainty or recalibrated.

If that first result cannot be obtained, the program will have localized the
failure to a specific kernel, gate, adapter, or task condition. That is
progress. What is not acceptable is another broad null from a harness that
never proved its memory was necessary.

## 14. Immediate next actions

1. Land the match-cluster featurizer and cached cluster features (kernel,
   document, continuation signature, branch histogram, agreement, provenance).
2. Build the R0/R1 planted-redundancy fixtures with exact and paraphrase
   bridges, and R2 executable micro-tasks with oracle/necessity controls.
3. Implement A0 analytic prior and A1 gate before any learned writer.
4. Implement A2 writer with shuffled-evidence and mismatch penalties; compare
   against fixed wiring and the oracle writer.
5. Verify Qwen3-4B reasoning-control semantics; keep Qwen3-8B as the
   continuity host; keep Qwen3-30B-A3B-FP8 as the development host.
6. Benchmark the 1/32 and 1/16 XSA companions when they land; choose the
   serving position path by measured tail and yield, not by promise.
7. Keep the test split untouched until the freeze rule is satisfied on the
   target host.

The program is not “add retrieval and hope.” It is a sequence of controlled
steps from exact sequence access to learned, sparse, verifiable memory use.
The first step is small and buildable now.

---

## Selected references and prior art

- Khandelwal et al., *Generalization through Memorization: Nearest Neighbor
  Language Models* (kNN-LM).
- Borgeaud et al., *Improving Language Models by Retrieving from Trillions of
  Tokens* (RETRO), https://proceedings.mlr.press/v162/borgeaud22a.html
- Wu et al., *Memorizing Transformers*, https://arxiv.org/abs/2203.08913
- Zhong et al., *Training Language Models with Memory Augmentation* (TRIME).
- Bertsch et al., *Unlimiformer: Long-Range Transformers with Unlimited
  Length Input* (arXiv:2305.01625).
- Liu et al., *Infini-gram: Scaling Unbounded n-gram Language Models to a
  Trillion Tokens*, https://arxiv.org/abs/2401.17377
- Jiang et al., *Active Retrieval Augmented Generation* (FLARE),
  https://aclanthology.org/2023.emnlp-main.495/
- Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through
  Self-Reflection*, https://arxiv.org/abs/2310.11511
- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*;
  Trivedi et al., *Interleaving Retrieval with Chain-of-Thought Reasoning*
  (IRCoT).
- Jin et al., *Search-R1: Training LLMs to Reason and Leverage Search Engines
  with Reinforcement Learning*, https://arxiv.org/abs/2503.09516
- Bioinformatics analogues: Smith–Waterman local alignment; BLAST
  seed-and-extend; profile HMMs/HMMER; multiple sequence alignment and
  sequence-similarity networks. These are design analogies, not claims that
  language and biological sequences share the same statistics.
