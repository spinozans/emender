# PROTOCOL-SAL6: the domain swap — does the controller transfer, and where does the copy break?

**Registered before measurement.** Nothing in this file may be edited after the first
number is read; corrections go in an Amendment.

## Question

SAL-5 measured an in-container population, where the copy channel was wrong 7.29 % of
the time overall (0.21 % at depth 1024, 33.6 % at depth 4) and a single global escape
rate made the copy *worse* than not copying. Two questions follow, and they are the
ones the application actually rests on:

1. **Transfer.** With the host trained on a distribution the index does not contain,
   does per-byte consultation still pay, and does it pay more when the index is built
   from *that* corpus than when it is built from a different one?
2. **Failure.** On text the index does not contain, how often is the copy wrong, by
   depth, and what does the copy channel cost once its escape is priced per depth?

## Corpora

| role | corpus | provenance |
|---|---|---|
| A (familiar) | Pile head, first 100,000,000,000 bytes | pinned container `pile-head100.sxi2`, m15 document starts present (16,119,767 docs) |
| B (foreign) | CommaPile mainmix `comma_v0.1` | `/mnt/nvme1n1/erikg/comma_v0.1_training_dataset/commapile_mainmix_v0.1_1tb.txt.zst`, 1.000000725401 TB decompressed, 214,467,958 documents, 0x1E-framed with the separator *between* documents and no trailing separator (`embedded_separators_replaced = 0` for all 31 sources) |

B's documents are delimited by the corpus itself, so the boundary discipline is
satisfied without inferring anything from content bytes.

## Design: a 2x2 with the host held fixed

All arms are byte-level and every role is document-disjoint.

| cell | host trained on | consulted index | what it isolates |
|---|---|---|---|
| `dense_B` | B | none | the host alone on foreign text |
| `B/A` | B | A (Pile 100 GB) | a foreign index for foreign text |
| `B/B` | B | B (CommaPile) | a matched index for foreign text |
| `A/B` | A | A | the SAL-5 configuration, re-measured on B text as a cross-check |

Primary contrast: on held-out B documents, `gain(B/B) - gain(B/A)`, where
`gain = dense_B - gated`. This is the value of *the corpus* with the mechanism held
fixed — the claim the genomics/Evo use case makes.

Secondary: the copy error rate by depth under A and under B, and the per-depth escaped
bpb (§ below).

## The copy channel, priced properly

For each depth `d`, `eps_d` is the Laplace-smoothed copy error rate **measured on a
calibration split of the query distribution**, never on the index corpus and never on
test:

```
p(x) = (1 - eps_d) * 1[x == copy] + eps_d * p_mix(x)
```

Reported both as a per-depth `eps_d` (fitted on cal, applied once to test) and as the
degenerate single global `eps`, so the difference between "the copy needs a depth-aware
gate" and "the copy needs no gate" is visible in the numbers rather than asserted.

## Transport requirement (must land before any measurement)

The pinned container declares `population_text=in_index` and refuses any window at or
beyond byte 100,000,000,000. Consulting it about B's bytes therefore needs an explicit
**`out_of_index` query mode**: the query corpus is given separately from the container's
own corpus, positions index the query corpus, and the source-exclusion set is vacuous by
construction (nothing in the query corpus is in the index). The mode must:

* be required explicitly, never inferred, and name itself in the row journal;
* refuse to fall back to `in_index` semantics if the query corpus happens to *be* the
  container's corpus;
* carry its own exclusion statement into the receipt, so a reader can never mistake an
  out-of-index row stream for an in-index one.

The `outofindex` lane established that the refusal is a range guard on
`text_len = index_n - 1`, not a missing document map, so this is a change to which
population a query declares, not to the index.

## Budget and gates

* Indexes: A already exists. B at 1 GB exists (built and verified); B at 10 GB is one
  build at stride 6 (`XSA_SA_STRIDE=6`, `-m 64G`, `-j 64`), priced from the 1 GB rung at
  ~600 s/GB.
* Hosts: the SAL-5 host shape (128 wide, 4 blocks, CTX 2048, STRIDE 1024), fit on B's
  fit role only. CPU-trainable; no GPU lease unless the host is widened.
* Roles: fit 512 / cal 128 / test 128 documents, same as SAL-5, drawn from B by
  document, salt `sal6-domain-swap-v1:`.
* No result is read from `test` until `gate.json`, `eps_d` and the arm definitions are
  sealed. The SAL-5 lesson: a `np.where` that writes a literal zero cannot be audited by
  looking for infinities, so the copy's accuracy is measured directly and receipted.

## Decision rule (fixed now)

* **TRANSFER** — `gated` beats `dense_B` on B text with a paired document bootstrap CI
  excluding zero and both seeds agreeing, and the copy error rate at the depth the gate
  actually leans on is below the rate at which copying costs more than the mixture.
* **DOMAIN-BOUND** — `gated` beats `dense_B` but `gain(B/B) - gain(B/A)` has a CI
  excluding zero in favour of B/B: the mechanism transfers, the *corpus* is the product.
* **COLLAPSE** — `gated` fails to beat `dense_B`. Then per-byte consultation does not
  cross a domain boundary and the whole programme is a same-corpus codec, which must be
  said plainly.

All three outcomes are publishable. The one that must never be published is a
`DISTINCT-CORPUS` result measured with the evaluated text inside the index.
