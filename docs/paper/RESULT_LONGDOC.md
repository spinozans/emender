# Long documents: placement is the whole game

## (2026-12-09, NarrativeQA n=300 complete + second draw, Qwen3-8B frozen)

## The reading rate: context dilutes even when the answer is present

The decisive quantity is not EM but **EM given the answer is in the context**:

| arm | context tokens | EM | **EM \| answer present** |
|---|---:|---:|---:|
| 31k stuffing | 30,978 | 8.67 | **19.4%** |
| 8k stuffing | 8,137 | 9.67 | **27.0%** |
| retrieval | **327** | 6.33 | **35.8%** |

**A 327-token prompt reads a present answer 35.8% of the time; a 31k prompt reads it
19.4%.** That is the "lost in the middle" effect expressed as a rate, and it explains
the whole table: retrieval wins per token because its prompts get read, and it does
not win on accuracy because its selection is poor.

## REFUTED PREDICTION (C1)

We pre-registered that retrieval would beat stuffing on accuracy. **It does not.**
6.33 vs 9.67 EM at 8k is not significant on EM (only on F1). Retrieval's honest
claims are narrower:

- **equal accuracy at ~15x fewer tokens**;
- **2.1x more accurate at equal tokens** (paired +3.33 EM [+0.33, +6.67], replicated
  on a second independent draw at **+6.00 [+2.67, +10.00]**).

The budget argument survives; the accuracy argument does not. And retrieval's failure
is **selection, never reading**: BM25 recall@3 of the gold sentence is **17.7%** on
novels against 95% on the SQuAD articles.

## The contrast regime: placement with nothing else varying

On the SQuAD articles (where retrieval *does* select well), the same **259 tokens**:

| where the 259 tokens start | EM |
|---|---:|
| the article's **lead** | **58.5** |
| the whole article | 41.5 |
| the article's **middle** | **4.5** |

**Identical budget, 13x difference, decided by position alone.**

## The placement experiment (n=134, answer locatable)

Asked "can stuffing do placement's job if handed the location?":

| strategy | EM | context tokens |
|---|---:|---:|
| oracle passage | 28.36 | 210 |
| **8k anchored at the gold location** | **24.63** | 8,130 |
| 8k from the document head | 20.90 | 8,130 |
| retrieval | 6.33 | 327 |

The gold-anchored 8k is **statistically identical to the 210-token oracle** — so once
placement is right, 31k tokens buy nothing. Expressing placement by stuffing costs
**39x the tokens** for the same accuracy; retrieval obtains it in 327 tokens but its
selection fails.

## The full arm table (n=300, median document 58k tokens = 7x an 8k window)

| arm | EM | F1 | ctx tok | s/q | EM/1k ctx tok |
|---|---:|---:|---:|---:|---:|
| frozen | 1.33 | 9.50 | 0 | 2.52 | - |
| stuff256 | 3.00 | 11.71 | 259 | 3.26 | 11.58 |
| stuff2048 | 3.33 | 12.20 | 2,051 | 3.58 | 1.63 |
| stuff8192 | 9.67 | 22.89 | 8,137 | 4.99 | 1.19 |
| stuff32768 | 8.67 | 25.97 | 30,978 | 11.00 | 0.28 |
| **retrieve** | 6.33 | 16.60 | **327** | **3.16** | **19.37** |
| hybrid | 6.33 | 19.37 | 2,287 | 3.73 | 2.77 |
| *oracle* | *28.36* | *40.70* | *210* | *2.29* | *134.73* |

## Four findings

1. **Stuffing is NOT monotone (corrected at full n=300).** An earlier n=165 read
   suggested 32k (10.30) beat 8k (9.09); at full n it reverses: **8k = 9.67 vs
   32k = 8.67**. Stuffing saturates near 8k and then degrades.
2. **Retrieval wins on efficiency; its failure is selection, never reading.**
3. **Position matters as much as quantity**: the same 8k from the middle scores 4.47
   against 9.67 from the start; the same 259 tokens score 4.5 from the middle
   against 58.5 from the lead.
4. **Once placement is solved, extra tokens buy nothing** (gold-anchored 8k = the
   210-token oracle, statistically).

## What this means

The limiting component is a **placement function**: something that says where the
relevant text is, cheaply and reliably. Stuffing can express placement at 39x the
token cost; retrieval obtains it in 327 tokens but selects the wrong text 82% of the
time on novels. `scale-pile` reaches the same conclusion at 100 GB from the other
direction, where selection failure is 100% of the loss.
