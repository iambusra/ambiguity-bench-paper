# Perceived-reading Contrast partition: rescored main-task results

729 pairs / 1,458 Contrast recordings; 3,008 Perception recordings. All 4,466 recordings and gold labels are unchanged.
These are post-hoc analyses of saved model outputs. No inference or audio processing was repeated. Original receipts, requests, manifests and historical reports remain unchanged.
Only the item-specific interpretation task is included. The historical generic sarcasm diagnostic is excluded.

Accuracies use all expected recording/order decisions. Pair accuracy is both correct within an order, averaged across orders. Strict success requires four correct decisions. Order agreement uses only valid-both-order recordings; its denominator is in the CSV. Category-macro F1 is an equal mean of the four category macro F1 values, pooling both orders before computing class F1. Estimates are descriptive, without confidence intervals.

## Contrast

| Model | Input | Accuracy | Macro F1 | Pair | Strict | Order agreement | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen | text_only | 49.45 | 49.06 | 0.00 | 0.00 | 69.71 | 1.10 |
| qwen | audio_reference | 53.29 | 52.40 | 7.89 | 1.10 | 70.18 | 0.55 |
| qwen | audio_only | 54.56 | 54.05 | 11.66 | 2.61 | 54.08 | 0.51 |
| voxtral | text_only | 50.00 | 49.16 | 0.00 | 0.00 | 60.36 | 0.00 |
| voxtral | audio_reference | 52.88 | 51.77 | 8.44 | 2.33 | 80.24 | 1.82 |
| voxtral | audio_only | 55.90 | 54.63 | 14.75 | 5.49 | 75.87 | 0.93 |
| qwen2.5-omni | text_only | 50.00 | 48.66 | 0.00 | 0.00 | 86.42 | 0.00 |
| qwen2.5-omni | audio_reference | 53.84 | 52.17 | 9.47 | 3.84 | 87.64 | 0.07 |
| qwen2.5-omni | audio_only | 58.20 | 56.11 | 18.86 | 11.52 | 80.45 | 0.00 |
| phi4 | text_only | 49.83 | 48.68 | 0.00 | 0.00 | 75.41 | 0.34 |
| phi4 | audio_reference | 51.89 | 51.65 | 7.54 | 0.27 | 27.60 | 1.30 |
| phi4 | audio_only | 52.23 | 52.05 | 10.97 | 1.23 | 38.68 | 2.98 |
| gpt-realtime-2.1 | text_only | 50.00 | 49.05 | 0.00 | 0.00 | 86.97 | 0.00 |
| gpt-realtime-2.1 | audio_reference | 52.57 | 51.93 | 8.30 | 1.65 | 86.08 | 0.00 |
| gpt-realtime-2.1 | audio_only | 63.65 | 61.47 | 33.20 | 22.09 | 77.09 | 0.00 |

## Perception

| Model | Input | Accuracy | Macro F1 | Pair | Strict | Order agreement | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen | text_only | 80.19 | 78.90 | — | — | 77.18 | 0.76 |
| qwen | audio_reference | 81.12 | 79.92 | — | — | 81.62 | 0.62 |
| qwen | audio_only | 73.02 | 71.82 | — | — | 68.86 | 0.58 |
| voxtral | text_only | 71.23 | 70.36 | — | — | 53.61 | 0.23 |
| voxtral | audio_reference | 81.03 | 80.96 | — | — | 86.02 | 3.51 |
| voxtral | audio_only | 78.84 | 78.97 | — | — | 81.93 | 2.49 |
| qwen2.5-omni | text_only | 85.01 | 83.89 | — | — | 88.03 | 0.00 |
| qwen2.5-omni | audio_reference | 86.05 | 84.90 | — | — | 90.33 | 0.00 |
| qwen2.5-omni | audio_only | 84.29 | 83.05 | — | — | 88.07 | 0.00 |
| phi4 | text_only | 81.57 | 80.53 | — | — | 79.22 | 0.33 |
| phi4 | audio_reference | 65.69 | 64.74 | — | — | 37.97 | 0.93 |
| phi4 | audio_only | 67.32 | 66.60 | — | — | 46.91 | 2.06 |
| gpt-realtime-2.1 | text_only | 87.25 | 86.13 | — | — | 92.05 | 0.00 |
| gpt-realtime-2.1 | audio_reference | 87.15 | 86.02 | — | — | 91.46 | 0.00 |
| gpt-realtime-2.1 | audio_only | 81.98 | 80.78 | — | — | 83.38 | 0.00 |

## Figures

![Category results](figures/contrast_perception.png)

Reading-ID macro F1 within each category, using audio plus the reference transcript. Both answer orders contribute; invalid outputs remain false negatives.

![Input conditions](figures/input_conds.png)

Contrast category-macro F1 and strict pair success across the three input conditions. Strict success requires all four decisions correct; these are different measures. No confidence intervals are shown.

## Reproduce

Run the offline behavior workflow with `--scope behavior --partition perceived`, then run `publish_results.py --workspace WORKSPACE --out NEW_DIRECTORY`.

See the run manifest for source checksums and partition provenance. Parsing equivalence for the main task is documented in `irene-scripts/PARSER-EQUIVALENCE.md`; equivalence is not a claim that missing raw receipts were reparsed. Balanced-80 is unchanged.
