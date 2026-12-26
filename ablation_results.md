## Ablation study

Each row adds **one** change to the row above it. Everything else is identical:
same 49,582 reviews, same 80/20 split, same seed (42), same 4 epochs,
same RNN (128 hidden units, 1 layer).

| Configuration | Features | Last epoch | Best epoch | Gain vs previous |
|---|---|---|---|---|
| A. Notebook text cleaning | 5,000 | 86.32% | 87.08% | — |
| B. + HTML stripped before punctuation | 5,000 | 85.98% | 86.68% | −0.40 |
| C. + whole-word stopword removal | 5,000 | 87.86% | 88.93% | +2.25 |
| D. + negation words kept | 5,000 | 87.85% | 88.99% | +0.06 |
| E. + bigrams, 10,000 features | 10,000 | 88.36% | 89.85% | +0.86 |

Total improvement over row A: **+2.77 points**.
Keeping the best epoch instead of the last is worth a further **+1.49 points**
on the final configuration.

**Caveat:** one seed per configuration, so differences smaller than about a point
are within run-to-run noise and should not be read as real.

Row A is not the original notebook (85.16%). It uses the notebook's text cleaning
with `sublinear_tf`, `min_df=3` and best-epoch selection already applied, held
constant across all rows so that the cleaning changes are isolated.
