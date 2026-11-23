# The model chooses the memory program

**Interface decision after W3.** Fix the meaning of an instruction, not the pattern the model is supposed to find. A join combines two sets of bindings on a shared key. Neither set has to be a pair of child branches; either can be the result of an earlier search, a computation, a prior join, or a restored bookmark. An edge histogram is a useful first read, not the definition of memory.

W3's extractor selected a 4/2-byte address, an earlier occurrence, its second successor, and the two most frequent archive edges **before the network ran**. Its controller could change values, scores and trust; it could not change those requests. Its negative result is about that program only. Don't respond to it by designing another suffix/copy heuristic.

## Contract

- **The host provides** the actual observed byte tape, a causal LM state, a set of admitted versioned mounts, and an instruction/row/work budget. Each mount advertises input and output column types and an operation on keys. It may expose branch counts, eligible occurrences, aligned spans, or stored features. A new compatible archive needs a provider, not a new policy head. Queries can only see authorized data. Unsupported scope or exactness is a refusal; an unmaterialized index node isn't an empty relation. A locator returning a verified span is not implied by the ability to return a count.
- **A register holds a relation:** rows of named keys, log masses, and neural vectors. A byte string is comparable by content. A location includes source, version/session and document-relative coordinates; equality of two raw offsets is not a join. Keep duplicates and their masses unless an explicitly different operator aggregates them. The writable registers belong to this document/session, never to the shared archive.
- **The model issues instructions.** It chooses a visible byte span, the source and key column to look up, which returned row(s) to follow, the two input registers and key fields to join, what computed value to write and where to save it, which saved relation to recall, or whether to stop. Results become operands of the *next* instruction. A small workbench or recurrent controller can do this on top of a causal LM. The number of layers, registers, rounds, rows and admitted sources can be bounded without fixing their semantic roles. Registers can represent many occurrences without eagerly enumerating a large interval if the provider has an exact handle/aggregate for it.
- **Composition, not a menu of recipes.** For example, look up a selected old span in a mounted archive; save part of the result; later recall it and join it to a new lookup on a compatible field; use the surviving bindings to request values in another read. The same policy interface can instead emit immediately or do just one branch read. None of these *whole programs* is a special opcode. Swapping a mount, returning three edges instead of two, or choosing a different input register must not require a new trainer or feature extractor.
- **Learn values and decisions separately.** Gradients through a selected row can train its vector, the writer, and the attention over it. They do **not** train the integer address or opcode. For chosen-only sampling retain the conditional log probability of every operation **and operand**, and assign subsequent LM loss (including losses after recall) to the trajectory that incurred it, with a baseline and an explicit read price. Exact marginalization on small bounded alternatives is also valid, but merging states from different write histories isn't. Initialize a useful direct lookup/read path for greedy execution; leave competing choices legal and sampleable. A bias toward the word `JOIN` is not an initialized algorithm.

## Executable interface

[`ndm.memory_program`](../ndm/memory_program/) implements the reference machine. The controller is a small Transformer over a causal LM state and a rebuilt view of working registers and saved cells. Its trainable opcode head and conditional pointer head issue **one instruction and its operands** per round. A mask checks types, not whether a query would be profitable. There is no target argument to `policy(sessions, hidden, base_logits)`. Instruction results are first-class pages, not just numbers added to the current byte logits.

| Instruction | Chosen operands and effect |
|---|---|
| `SLICE` | Endpoint and length inside the visible tape window → bytes **and** a session/document-bound location. |
| `LOOKUP` | Register, key column, mounted capability → extend each row with all returned bindings, mass and optional value. The resulting extension, location or key can itself be looked up. |
| `FOCUS`, `PROJECT`, `CONCAT` | Select a row, keep a key column (without removing duplicates), or form a new byte key from two bound strings. None append to the observed tape. |
| `JOIN` | Two registers and one field in each: exact many-to-many equality join. Multiply masses (add log masses), preserve both bindings, fuse values. No fixed number of candidates. |
| `RELATE` | Two registers: score their bounded Cartesian product using learned query/key compatibility conditioned on current state. Preserve both bindings. This is learned pair weighting, **not** proof of equality. |
| `SAVE`, `RECALL` | Choose a result and writable cell; store the bindings, masses and newly computed vectors. Recall an entire page at a later byte. Overwriting a cell does not mutate an already read register. |
| `EMIT` | Stop with the base LM, or attend to a register's values and optionally vote from a chosen byte column. All 256 bytes stay in support. |

`MemoryPolicy(host_dim)` starts with a working direct program in its transition and operand weights: select the most recent single byte, look it up in a byte-edge reader, emit a half base / half empirical byte mixture on success. It is **not** a learned optimal starting strategy or W3's calibrated direct model. Registrations are capabilities, not per-dataset output neurons. A provider of verified positions or semantic feature records can return span keys and/or neural values through the same `Reader` contract. Current native adapters expose branches (and a separate structural-END projection), not general P100 position/value queries or partial document ACLs. A learnable hash embedding is used for some pointer features; exact key equality never uses a hash embedding.

For a natural byte LM, provide `causal_encode(x) -> (hidden, logits)`, verified raw document windows, and fresh sessions with their own live append callbacks. No join labels, preselected source addresses, task IDs, or synthetic tags:

```python
from ndm.memory_program import MemoryPolicy, Session, teacher_force

policy = MemoryPolicy(host_dim)  # instantiate once; optimize shared policy/value parameters
# Per batch: mount before constructing sessions; use a new live context for each window.
sessions = [Session([archive_reader, live_reader], advance=append, session_id=sid,
                    document=doc_id, start=offset)
            for live_reader, append, sid, doc_id, offset in bindings]
batch = teacher_force(policy, causal_encode, sessions, raw_windows, mode='sample',
                      key_price=key_cost, instruction_price=step_cost, baseline=prior_batch_baseline)
optimizer.zero_grad(); batch.objective.backward(); optimizer.step()
# Report batch.mean_nll, not the numerical value of the policy-gradient surrogate.
```

`teacher_force` groups equal-length windows for the causal backbone. At each real byte it executes sampled decisions, scores the next byte, **then** advances the corresponding sessions. Use fresh sessions at a window boundary/weight update. The in-graph writer gets ordinary gradients through later reads; each sampled instruction and operand also gets the **remaining** within-window loss and work cost as its score-function weight. Greedy and replay traces are not silently treated as on-policy samples. The sampled all-byte NLL is conditional on the sampled trajectories, not an exact marginal over every possible memory history. This estimator can have high variance; the interface isn't a claim that long programs train well.

**Efficiency boundary.** Across active examples, rebuild the Transformer view once per round; dispatch only chosen queries, grouped by reader object and row cap. Deduplicate equal keys in that round and restore every input binding, including duplicates. For the existing immutable m20 transport, the [adapter](../ndm/memory_program/m20.py) resolves a batch of arbitrary chosen keys depth by depth, with a bounded mount-local node cache. It distinguishes a positive edge without a child page from a proven absent edge; it doesn't open a new XSA process per instruction. Excess work returns an explicit refusal with no partial register. A select on an empty result can fall back to the base LM. The Python reference still synchronizes discrete operands and materializes bounded tables; it is **not** the high-throughput fused training or serial decode implementation. Millions of target bytes in W3's static cache do not price this machine.

## Engineering order and success criterion

Test dispatch and gradients as software contracts, not as an LM research result. Profile the actual chosen program (host, native serving, packing, device, and end-to-end clocks) before promoting the reference to a large trainer. Batch pointer sampling and replace page materialization/reduction with resident kernels where profiling warrants it. W3's cached two-child features cannot train dynamic addressing: they omit the outcomes of different requests. Caching immutable **answers to keys** is fine; caching which key the future controller will choose is not.

**Local qualification (CPU only).** The [API tests](../tests/test_memory_program.py) exercise chosen-only batching, model-issued dispatch, typed equality vs learned compatibility, multi-stage joins, noncontiguous composed keys, future credit to the writer and policy, and refusal rather than hidden truncation. Scripted bytecode is used as an executor oracle in some tests, **not** to supply actions to the trainer. There are separate gradient tests of an actual greedy mount switch after one sampled byte loss, of opcode choice, and of which fields to equate given the join. These are software checks, not a learned language result.

A [native integration check](../experiments/expressivity_tasks/x47_xsa_attention/memory_program_check.py) uses the frozen C14 Transformer, a warm P100 branch reader and separate live native sessions, only on prefixes of the first two already verified **training** windows. It checks the initialized program and full-byte probability parity against independent native suffix-ID frames. It doesn't train or select by outcome. No new development or confirmation panel.

The next natural-text comparison is **one platform with different policies**: initialized direct program frozen vs trainable, with the same mounts, byte LM, row/round budget, windows, all-byte loss and measured work. Log actual decisions and operands before and after training. Replay their requests, freeze or reassign operands, disable writes/joins independently, and compare the best cheap direct policy. A different gate value or more joins is not success. Success is a *changed executed memory program* that improves held-out prediction for its cost. Do not open a fresh panel until the dynamically routed batched path and credit across writes are qualified.
