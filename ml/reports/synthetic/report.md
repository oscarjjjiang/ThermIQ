# PrintBarber Air - motion classifier report

**SYNTHETIC DATA - this report only proves the pipeline works. The numbers say nothing about the real gun.**

Generated 2026-11-12 12:48 from `data\synthetic\raw` (3 sessions, 4797 labelled windows in the chosen set-up). Split: **leave-one-person-out** (the model is always scored on people/sessions it never saw). Training took 178 s.

## 1. Which set-up? (comparison on held-out data)

| set-up | windows | balanced acc. | accuracy | **SWEEP recall** | **HOVER recall** | STILL recall | slow-slide recall |
|---|---|---|---|---|---|---|---|
| 18 feat, 0.5 s | 9641 | 81.8% | 82.8% | **90.8%** | **62.9%** | 91.6% | 66.7% |
| 18 feat, 1.0 s (recommended) | 4797 | 85.8% | 85.9% | **87.0%** | **78.7%** | 91.6% | 52.5% |
| 20 feat, 0.5 s | 9641 | 79.4% | 80.7% | **90.9%** | **55.8%** | 91.6% | 66.7% |
| 20 feat, 1.0 s | 4797 | 85.7% | 86.2% | **89.9%** | **75.7%** | 91.6% | 63.5% |

![comparison](comparison.png)

**Recommendation: 18 feat, 1.0 s.** Best balanced accuracy is 85.8%; this is the simplest set-up within 2.5% of it (fewer features first, then the shorter window because it reacts faster).

## 2. Recommended set-up in detail (18 feat, 1.0 s)

| class | MLP precision | MLP recall | tree precision | tree recall | windows |
|---|---|---|---|---|---|
| SWEEP | 80.2% | 87.0% | 88.3% | 81.9% | 1956 |
| HOVER | 81.4% | 78.7% | 77.3% | 85.0% | 1421 |
| STILL | 100.0% | 91.6% | 100.0% | 100.0% | 1420 |
| **overall accuracy** | | 85.9% | | 88.2% | 4797 |

**Slow straight slides** (labelled SWEEP): the MLP recognises 52.5% of 537 slide windows as SWEEP (tree: 39.3%). Slides missed here are the ones where the heater would wrongly cut out.

![cm_mlp](cm_mlp.png)
![cm_tree](cm_tree.png)

How to read a confusion matrix: each row is what really happened, each column what the model said. The diagonal is correct. The dangerous cell is row HOVER / column SWEEP (heat allowed while hovering); the annoying one is row SWEEP / column HOVER (heat cuts out during a sweep).

### Accuracy on each held-out person

| held out | windows | accuracy | balanced acc. |
|---|---|---|---|
| synth1 | 1598 | 84.1% | 82.2% |
| synth2 | 1601 | 84.8% | 84.4% |
| synth3 | 1598 | 88.8% | 90.9% |

![per_group](per_group.png)

## 3. Feature importance

How much the held-out balanced accuracy drops when one feature is shuffled (bigger = the model leans on it more). Features near 0 could be dropped.

![importance](importance.png)

## 4. Exported Pico model

- File: `models\synthetic\model_pico.py` (6897 bytes of source), trained on all data with balanced classes, stopped after 100 epochs.
- Network: 18 inputs -> 16 ReLU -> 3, 355 weights. Fixed point (x1024), 0 weights had to be clipped to +-32.
- Check against scikit-learn on 200 windows (`models/test_model_pico.py`): **PASS**

```
model: D:\Claude Code\dev-env-PrintBarber\ml\models\synthetic\model_pico.py  (trained on SYNTHETIC data (synth1, synth2, synth3) - for testing only)
same class as scikit-learn: 200 / 200 windows
largest score (logit) difference: 0.0445  (limit 0.10)
PASS
```

**Estimated cost on the RP2040 (125 MHz)** - an estimate, not a measurement: 336 multiply-adds in viper integer code at ~25-60 CPU cycles each plus the input conversion gives about **0.11-0.24 ms per predict()**, i.e. under 1% of the 50 ms budget. Memory: weight, scaler and work arrays 1.7 KB, plus roughly 6-10 KB for the compiled module; predict() allocates nothing. `firmware/runtime_example.py` prints the real time per call on the Pico.

Features computed on the Pico (`firmware/features_pico.py`) match `training/features.py` - see `training/test_features_equivalence.py`.

## 5. Data used

```
Minutes of usable (not BAD) data per label

Per session:
                                                SWEEP    HOVER    STILL   unlab.
20261112_synth1_s1.csv                            5.4      4.0      4.0      3.0   (3.0 s flagged BAD)
20261112_synth2_s1.csv                            5.5      4.0      4.0      2.9   (3.0 s flagged BAD)
20261112_synth3_s1.csv                            5.5      4.0      3.9      3.0   (3.0 s flagged BAD)

Per participant:
                                                SWEEP    HOVER    STILL   unlab.
synth1                                            5.4      4.0      4.0      3.0
synth2                                            5.5      4.0      4.0      2.9
synth3                                            5.5      4.0      3.9      3.0
TOTAL                                            16.4     12.0     11.9      8.8
```

Settings: window 1.0 s, overlap 50%, window label needs >= 80% agreement and no BAD flag; MLP: Adam lr 0.001, batch 32, up to 300 epochs, early stopping patience 20, L2 0.001; decision tree depth chosen from [4, 5, 6] (best: 5).
