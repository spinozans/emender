# SAL-7 wave 1 — four frozen hosts, one protocol

All numbers are test bits/byte over 128 held-out documents, paired bootstrap over
documents, consultation from SAL-5's registered ladder over the pinned 100 GB container.
**Population label applies to every row: in-container Pile text; host exposure to the
corpus is likely and unverified.** These are not results about unseen text.

| host | class | frozen | `end` | `every4` | `gate` (4 scalars) | verdict |
|---|---|---|---|---|---|---|
| OLMo-2-1B | full attention | 1.5127 | 1.3844 | 1.3488 | **0.9995** | gate |
| Qwen3-8B | full attention | 0.7062 | 0.6934 | 0.6545 | **0.6344** | gate |
| GLA-1.3B | fixed-state linear | 0.8923 | 0.8587 | 0.8377 | **0.7453** | gate |
| Falcon-H1-7B | hybrid attn+Mamba2 | 0.6442 | 0.6442 | 0.6361 | **0.5884** | gate |

## What replicated (4 of 4 hosts)

1. **The archive lifts every host, including competent ones.** Δ from −0.0081 (Falcon-H1)
   to −0.5132 (OLMo-2-1B), every CI excluding zero.
2. **The lift shrinks as the host improves.** Relative gain 33.9 % (1.51) → 16.5 % (0.89)
   → 10.2 % (0.71) → 8.7 % (0.64). Monotone in frozen bpb across four hosts and three
   architectures: per-byte consultation is worth most exactly where the host is weakest.
3. **The inserted identity block loses to a four-scalar logistic gate on all four hosts**,
   and by a CI-separated margin on all four. `every4 − gate` = +0.349, +0.020, +0.092,
   +0.048. Under PROTOCOL-SAL7's registered rule this is **CORRECTOR, not AMENDMENT**.
4. **Several sites beat one late site** (`every4` < `end` on all four). The direction of the
   block hypothesis is supported; the magnitude is not.
5. **The mechanism signature is present in all four**: lift concentrated in the top
   host-surprisal decile, ≈0 or slightly positive where the host is already certain.

## What this does and does not settle

Settled: per-byte consultation transfers across memory classes, and the *calibration* is
the mechanism — a 4-parameter logistic mixture beats 35k–592k trainable block parameters
every time.

NOT settled: whether the block is undertrained. 512 fit documents is ~700k token positions
against 140k–592k trainable parameters, i.e. 1–5 tokens per parameter. The registered
protocol cannot distinguish "the block cannot help" from "the block cannot be trained on
512 documents".

## Next, in order

1. **Fit-size learning curve** on the cheapest host (OLMo-2-1B, 9,051 tok/s eager): 32 /
   128 / 512 / 2048 documents at fixed steps. Steep ⇒ data, not architecture.
2. **A richer logistic gate** (~30 params: depth one-hot, margin, per-stratum intercepts,
   depth×width) before any bigger block. If that closes the gap the block is unnecessary.
3. **Rank-limited warm-started block** on top of the gate (arm `gate+block`, rank 8) —
   ask it to improve the gate, not to beat it from zero.

## Lane-level facts worth keeping

* `llama1b` stopped correctly: `meta-llama/Llama-3.2-1B` is `gated=manual`, 403 on all four
  files, no other credential on the machine, no substitution made. Two of six menu entries
  (this and Zyphra/Zamba2-7B) were gated; plan around gated repos.
* `hybrid7b` substituted Falcon-H1-7B-Base for the gated Zamba2-7B, receipted explicitly.
* Identity at step 0 was measured at exactly 0.0 on all four hosts (two code paths), and
  the frozen `state_dict` sha was identical before and after training on all four.
* `olmo1b` measured `torch.compile` and rejected it (inductor `KeyError:
  '_scaled_dot_product_flash_attention'`), keeping eager at 9,051 tok/s.
* `qwen7b` reported from the `is_causal` kernel path with mean |Δlogprob| 0.009–0.032 nats
  versus the library forward; deltas are paired, so the comparison stands.
* `olmo1b` limitation: 8 of 768 windows are the longest valid-UTF-8 prefix (1–2 bytes
  shorter). A byte host has no such limit; a token host cannot consume invalid UTF-8.
