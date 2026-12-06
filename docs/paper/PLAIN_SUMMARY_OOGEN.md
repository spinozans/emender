# Plain-Language Summary: the Out-of-Index Generation Result (oogen)

Written for a reader who has not followed the lane receipts. Source:
`/mnt/nvme2n1/erikg/emend/oogen/RECEIPT.md`; technical statement in
[`RESULT_GENERATION.md`](RESULT_GENERATION.md) §9.

## The setup

Take a brand-new paper nobody's model has ever seen. Show each model the first
paragraph and say "continue it." Two modes:

1. **Alone** — the model guesses what comes next.
2. **With the archive** — a searchable index of 1,000+ *other* recent papers,
   but not this one.

## What happened

**The archive's guesses beat the model's guesses — even though it doesn't have
the paper.** Why? Because papers copy each other. Phrases like "A total of N
patients…" or "Methods — A cross-sectional study…" are shared boilerplate
across thousands of papers. When the new paper hits one of those shared
passages, the archive knows what comes next — not because it's seen *this*
paper, but because it's seen *every* paper's version of that passage. Where it
matched a long shared phrase, the archive's next byte was right **100 % of the
time**. The model alone was right 32 %.

**But there's a catch, and it's the interesting part.** When the match was
*short* — just a few common words — the archive confidently steered the text
toward some *other* paper's topic. The output visibly veered off: suddenly
writing about an unrelated Islamic-finance study in the middle of a medical
paper. Blind readers noticed and hated it.

**The fix was already built in, and it works.** The system has a rule: only
*quote* when the match is long and verbatim (deep, verified); otherwise stay
quiet and let the model speak. With that rule:

- where it quotes → judges prefer it (it's real shared text),
- where it stays quiet → output is normal, no harm,
- and it never committed a single wrong byte: 1,996 changes to the model's
  choices, every single one correct.

## The one-sentence takeaway

> A model with a searchable archive of its field writes better *not* by knowing
> the document, but by knowing the field's shared language — and the whole
> trick is knowing when to speak: quote only long verified passages, stay
> silent on everything else.

Same rule works whether the archive has the document or not.
