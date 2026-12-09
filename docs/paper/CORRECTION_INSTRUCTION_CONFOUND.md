# A confound I did not vary: the closing instruction, not the reasoning prefix

## What I claimed

That the SQuAD gain came from **span delimitation by output shape** — "two
reasoning sentences before the span", worth +15 EM over one sentence — and that
*content* did not matter because a content-free dummy prefix (57.25) beat grounded
reasoning (53.25).

## What the diagnostic arms show (n=400, frozen scorer, same ids)

| arm | closing instruction | prefix content | EM | 95% CI | F1 |
|---|---|---|---:|---|---:|
| `len0` | "Reply with just the span, prefixed 'Answer:'." | none | 40.00 | [35.2, 44.8] | 62.21 |
| `len1` | "then give the answer as a short span copied from a passage…" | 1 reasoning sentence | 53.25 | [48.4, 58.1] | 71.85 |
| `len2` | same | **2 reasoning sentences** | 68.25 | [63.7, 72.8] | 80.06 |
| `dummy` | same | 1 content-free sentence | 57.25 | [52.4, 62.1] | 74.07 |
| `dummy2` | same | 2 content-free sentences | 56.50 | [51.6, 61.4] | 74.22 |
| **`dummy_tail`** | **"Reply with just the span, prefixed 'Answer:'."** | 1 content-free sentence | **71.00** | [66.6, 75.5] | 81.55 |

## Three decompositions

1. **Wording effect, prefix held constant** (`dummy` -> `dummy_tail`):
   **+13.75 EM** for changing only the closing sentence. The arms were never a
   single-variable ladder; they differ in the prefix *and* the closing sentence,
   and I attributed everything to the prefix.
2. **Count needs content** (`len1` -> `len2` = **+15.00**; `dummy` -> `dummy2` =
   **-0.75**). So "two lines" is not the mechanism on its own. The earlier
   "shape, not content" reading was half wrong: count and content interact.
3. **The best arm measured needs no reasoning at all**: `dummy_tail` = 71.00,
   above the two-sentence recipe's 68.25 — *statistically tied* (CIs overlap
   [66.6, 75.5] vs [63.7, 72.8]), and cheaper by an entire generated sentence.

## The 2x2, and which cell is actually empty

|  | closing: INSTR_TAIL ("then give the answer as a short span copied…") | closing: terse ("Reply with just the span…") |
|---|---|---|
| **no prefix** | **NOT RUN** | `len0` = 40.00 |
| **1 content-free prefix** | `dummy` = 57.25 | `dummy_tail` = 71.00 |

*(Correcting my own first reading of this document: I wrote that the missing cell
was "no prefix + terse wording". It is not — `len0` is exactly that, at 40.00. The
empty cell is **no prefix + INSTR_TAIL wording**.)*

What the completed cells already say:

- **Prefix effect, terse wording**: `len0` 40.00 -> `dummy_tail` 71.00 = **+31.00**
  for adding one content-free sentence.
- **Wording effect, prefix present**: `dummy` 57.25 -> `dummy_tail` 71.00 =
  **+13.75** for the closing sentence alone.

So **both channels are real and neither is small**. What remains unknown is the
*interaction*: if no-prefix + INSTR_TAIL also scores ~57, the two act additively;
if it scores ~40, the wording only works in the presence of a prefix. One arm
settles it, and it has not been run.

## What changes in the paper

- The "two reasoning sentences" recipe is **no longer the recommended arm**; the
  terse-instruction arm is equal-or-better at lower cost. It must be re-measured at
  n=1,200 paired before being shipped.
- Any claim of the form "X EM came from the prefix" must now state the closing
  instruction, because that channel alone moves 13.75 points.
- The span-length mechanism is *reinforced*: "Reply with just the span" is a
  terseness instruction, and it dovetails with the package finding that the same
  instruction reverses sign by host (it pushes a host already at 2.17-word spans
  *below* the 2.00 gold length). Both are one phenomenon: **the closing
  instruction sets span length, and span length is most of what EM measures.**
