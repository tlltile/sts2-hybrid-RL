# Frozen results and recovery

# Experimental Results

This document summarizes the experimental findings of the Slay the Spire 2 Hybrid RL Agent, including combat policy training, card-selection learning, independent evaluations, and controlled ablation studies.

All reported results were obtained using the frozen Python-native simulator and are documented in the [Final Report](../report/EE6885_Final_Report.pdf) and [Supplementary Appendix](../report/EE6885_Supplementary_Appendix.pdf). The accompanying statistics tools allow readers to reproduce supported analyses from the preserved experimental evidence.

| Study | Retained result | Scope |
|---|---|---|
| HP continuation | Control 826/816/820 versus mixed HP 865/863/850 wins, each out of 960; mean paired +4.0278 pp | Reused hallway validation, encounter regressions and no established independent Act 1 transfer |
| Compact Combat | M0/M1 each 192/192 per fitted root; Uniform 189/192 | Weak encounters and strong initial/random performance limit representation discrimination |
| Independent Card PPO | Roots 10/100, 2/100, 8/100; Fixed/Uniform 4/100 each | Six paired exact McNemar tests with Holm correction establish no superiority; not equivalence |
| Root-mean card effect | +2.67 pp versus either control; conditional intervals [-1.33,+6.00] pp / [-1.00,+6.00] pp | Conditional on three fitted learners and shared compatible origins |
| Diversity | Sparse64 33/384; Sparse128 27/384; difference -1.5625 pp, interval [-4.9479,+1.8229] pp | Opened development panel, diversity and repetition change together |
| Training diagnostics | 32 updates and 2,048 episodes per root; 108/86/113 clears during training | Repeated origins and changing policies; not held-out performance |

The standard-library [statistics tool](../tools/reproduce_statistics.py) recomputes HP totals/differences, card counts and Wilson intervals, exact McNemar/Holm values, the diversity histogram interval and Phase 7G block/EV/Skip summaries. It reports original conditional Phase 7H interval rows and final critic metrics as **retained**, not freshly re-estimated or causally interpreted.

The optional [NumPy driver](../reproduce_results.py) recomputes the original 10,000 Phase 7H analysis resamples from anonymous paired clear vectors and the retained statistical key. This is saved-outcome analysis, not new assessment execution. All roots remain present.

The training CSV removes only the original source-locator column. Numeric strings, all roots/updates and undefined EV values are preserved; Root 2 gaps are updates 4, 6 and 30. Report figure PDFs are unchanged. Entropy/Skip changes indicate adaptation, not convergence. Weak critic EV, sparse rewards and Skip choices are not established causes of failures.

The derived manifest fixes the previous public LF/CRLF mismatch. Original historical evidence and manifests remain intact outside this public reporting subset.
