# Phase 5 LITE — Ensembling, Calibration & Blending

## 1. Scope & Protocol
- **Rows Covered**: 57,477 (100% shared coverage across all 4 models)
- **Models Ensembled**: `lr_tfidf`, `lgbm_numeric`, `lgbm_emb`, `mlp_emb`
- **Cross-Fitting Protocol**: All calibration temperatures, blend weights, and probability clipping bounds were fitted strictly on out-of-fold training partitions (4 folds) and scored on the untouched held-out validation fold.

## 2. Temperature Scaling per Model (Cross-Fitted)
| Model | Mean Temperature | Uncalibrated Log Loss | Calibrated Log Loss | Delta |
|---|---|---|---|---|
| `lr_tfidf` | 0.9836 | 1.031308 | 1.031310 | +0.000003 |
| `lgbm_numeric` | 0.9550 | 1.032747 | 1.032642 | -0.000104 |
| `lgbm_emb` | 0.9166 | 1.029262 | 1.028838 | -0.000424 |
| `mlp_emb` | 1.0595 | 1.034968 | 1.034938 | -0.000030 |

## 3. Blend Weights Optimization (SLSQP)
| Fold | `lr_tfidf` | `lgbm_numeric` | `lgbm_emb` | `mlp_emb` | Fold Log Loss |
|---|---|---|---|---|---|
| Fold 0 | 0.3961 | 0.1134 | 0.3593 | 0.1312 | 1.020874 |
| Fold 1 | 0.3809 | 0.1014 | 0.4204 | 0.0973 | 1.022471 |
| Fold 2 | 0.3880 | 0.0941 | 0.3798 | 0.1381 | 1.026890 |
| Fold 3 | 0.3550 | 0.1241 | 0.3558 | 0.1651 | 1.023698 |
| Fold 4 | 0.3947 | 0.1052 | 0.4165 | 0.0836 | 1.026614 |
| **Full Fit** | 0.3824 | 0.1072 | 0.3850 | 0.1254 | — |

## 4. Probability Clipping Sweep
| Epsilon | CV Log Loss | Accuracy |
|---|---|---|
| `0.0` | 1.024109 | 0.476295 |
| `1e-05` | 1.024109 | 0.476295 |
| `0.0001` | 1.024109 | 0.476295 |
| `0.001` | 1.024109 | 0.476295 |
| `0.01` | 1.024109 | 0.476295 |

## 5. Performance Comparison
- **Best Single Model** (`lgbm_emb`): `1.029262`
- **Phase 3 Equal-Weight Preview Blend**: `1.024749`
- **Phase 5 LITE Optimized Blend (`blend_p5`)**: **`1.024109`** ± `0.002338` (Accuracy: `0.476295`)
- **Gain over Best Single Model**: `+0.005153`
- **Gain over Equal-Weight Preview**: `+0.000640`

## 6. Deviations from PROJECT_BRIEF.md Phase 5
1. **Kaggle Inference Notebook Deferred**: Kaggle scoring notebook and large sample offline runtime benchmark (>=25k rows) are omitted in Phase 5 LITE per user instruction.
2. **DeBERTa (Phase 4) Not in Blend**: DeBERTa fine-tuned model was evaluated on fold 0 only (partial OOF). Because Rule 11 forbids mixing partial OOF with full OOF, Phase 5 LITE ensembles the 4 complete 5-fold models (57,477 rows).