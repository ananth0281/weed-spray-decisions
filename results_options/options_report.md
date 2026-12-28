# Which fix restores trust in a new campaign?

3 seeds, 25 cm cells, threshold set at home for 10% missed. Fine-tuning: 300 steps from the four-band model; cells in the 4 chosen blocks are never scored.

| Option | Trained on | Tested on | Home weed IoU | New weed IoU | New crop IoU | Missed weedy cells (%) | Range | Clean cells sprayed (%) | Range | Within limits, every seed |
|---|---|---|---|---|---|---|---|---|---|---|
| A: four bands | Germany | Switzerland | 0.652 | 0.039 | 0.001 | **4.8** | 2.9 to 5.8 | **50.0** | 44.8 to 55.3 | no |
| B: red-edge + NIR | Germany | Switzerland | 0.583 | 0.027 | 0.004 | **44.7** | 41.0 to 48.9 | **42.8** | 39.2 to 45.4 | no |
| C: fine-tuned, 1 block | Germany | Switzerland | 0.645 | 0.038 | 0.210 | **22.6** | 13.1 to 27.6 | **40.3** | 39.8 to 41.0 | no |
| C: fine-tuned, 2 blocks | Germany | Switzerland | 0.644 | 0.047 | 0.349 | **56.6** | 29.3 to 79.8 | **17.3** | 5.4 to 39.4 | no |
| C: fine-tuned, 4 blocks | Germany | Switzerland | 0.654 | 0.068 | 0.436 | **55.6** | 37.1 to 91.3 | **18.8** | 1.5 to 37.9 | no |
| A: four bands | Switzerland | Germany | 0.400 | 0.221 | 0.185 | **17.2** | 12.4 to 25.0 | **37.7** | 31.3 to 42.4 | no |
| B: red-edge + NIR | Switzerland | Germany | 0.334 | 0.261 | 0.145 | **7.6** | 5.3 to 9.0 | **60.2** | 57.6 to 62.6 | no |
| C: fine-tuned, 1 block | Switzerland | Germany | 0.336 | 0.329 | 0.492 | **9.9** | 4.5 to 13.6 | **36.8** | 21.7 to 52.1 | no |
| C: fine-tuned, 2 blocks | Switzerland | Germany | 0.327 | 0.433 | 0.607 | **5.9** | 3.8 to 8.0 | **41.8** | 38.2 to 44.4 | no |
| C: fine-tuned, 4 blocks | Switzerland | Germany | 0.333 | 0.501 | 0.635 | **3.2** | 2.4 to 4.8 | **46.0** | 39.2 to 50.4 | no |

## By map (mean of seeds): missed / clean sprayed (%)

| Option | Trained on | Map 000 | Map 001 | Map 002 | Map 004 | Map 006 | Map 007 |
|---|---|---|---|---|---|---|---|
| A: four bands | Germany |  |  |  |  | 3.0 / 61.2 | 4.9 / 30.4 |
| B: red-edge + NIR | Germany |  |  |  |  | 5.5 / 59.1 | 47.8 / 14.6 |
| C: fine-tuned, 1 block | Germany |  |  |  |  | 10.6 / 52.1 | 23.6 / 16.1 |
| C: fine-tuned, 2 blocks | Germany |  |  |  |  | 69.6 / 21.6 | 56.2 / 7.2 |
| C: fine-tuned, 4 blocks | Germany |  |  |  |  | 54.4 / 24.7 | 56.2 / 5.5 |
| A: four bands | Switzerland | 15.9 / 50.3 | 12.4 / 48.1 | 21.9 / 32.0 | 30.5 / 32.3 |  |  |
| B: red-edge + NIR | Switzerland | 4.4 / 71.3 | 1.8 / 71.0 | 8.8 / 59.1 | 36.4 / 46.0 |  |  |
| C: fine-tuned, 1 block | Switzerland | 7.6 / 49.8 | 6.0 / 52.2 | 15.1 / 28.5 | 21.5 / 33.5 |  |  |
| C: fine-tuned, 2 blocks | Switzerland | 3.8 / 57.9 | 2.4 / 61.6 | 11.6 / 32.9 | 15.1 / 35.4 |  |  |
| C: fine-tuned, 4 blocks | Switzerland | 1.6 / 61.2 | 1.0 / 64.7 | 7.4 / 36.7 | 9.2 / 41.7 |  |  |

Limits in the new campaign: fewer than 15% of weedy cells missed and fewer than 20% of clean cells sprayed, in every seed and both directions.
**Decision: PATH 3. Neither fix restores the limits with up to 4 labelled blocks. The paper is about detecting when a weed map cannot be trusted.**
