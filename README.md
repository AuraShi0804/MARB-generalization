# MARB-generalization
Testing reporting bias generalization in DeBERTa and GPT-2
This project tests whether reporting bias patterns identified in the MARB paper generalize to additional models.

We evaluate:
- DeBERTa (masked model) on Race descriptors
- GPT-2 (autoregressive model) on Queerness descriptors

We compare perplexity / pseudo-perplexity between marked and unmarked sentence pairs.

Preliminary results:
- GPT-2 shows consistent reporting bias
- DeBERTa shows mixed results

Conclusion:
Bias partially generalizes across models.
