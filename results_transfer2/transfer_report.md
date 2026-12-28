# Corrected transfer test: does the 10% missed-weed limit hold in a new campaign?

U-Net ResNet-34, four shared bands, 3 seeds, 25 cm cells. Map 007 is cut to its crop field and every map is rescaled by itself. Home = held-out blocks; new = all cells. Maps 003 and 005 not used.

| Trained on | Tested on | Training | Weedy cells | Weed IoU | Crop IoU | Macro-F1 | Missed weedy cells (%), target 10 | Range over seeds | Clean cells sprayed (%) | Clean sprayed if re-tuned (%) | Calibration error (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Germany | Germany | plain | 6061 | 0.652 | 0.753 | 0.879 | **10.0** | 10.0 to 10.0 | 8.0 | 8.0 | 0.78 |
| Germany | Switzerland | plain | 2356 | 0.039 | 0.001 | 0.353 | **4.8** | 2.9 to 5.8 | 50.0 | 42.5 | 5.62 |
| Germany | Germany | strong | 6061 | 0.644 | 0.740 | 0.874 | **10.0** | 10.0 to 10.0 | 8.4 | 8.4 | 0.63 |
| Germany | Switzerland | strong | 2356 | 0.044 | 0.000 | 0.357 | **3.8** | 3.4 to 4.0 | 50.1 | 39.1 | 4.58 |
| Switzerland | Switzerland | plain | 720 | 0.400 | 0.764 | 0.811 | **10.0** | 10.0 to 10.0 | 10.4 | 10.4 | 0.15 |
| Switzerland | Germany | plain | 31172 | 0.221 | 0.185 | 0.550 | **17.2** | 12.4 to 25.0 | 37.7 | 43.7 | 3.44 |
| Switzerland | Switzerland | strong | 720 | 0.439 | 0.711 | 0.812 | **10.0** | 10.0 to 10.0 | 6.0 | 6.0 | 0.16 |
| Switzerland | Germany | strong | 31172 | 0.182 | 0.185 | 0.526 | **31.9** | 16.9 to 41.8 | 27.6 | 57.8 | 3.21 |

## New campaign, by map (mean of seeds)

| Trained on | Training | Map | Weedy cells | Missed (%) | Clean sprayed (%) |
|---|---|---|---|---|---|
| Germany | plain | 006 | 169 | 3.0 | 61.2 |
| Germany | plain | 007 | 2187 | 4.9 | 30.4 |
| Germany | strong | 006 | 169 | 1.8 | 61.5 |
| Germany | strong | 007 | 2187 | 4.0 | 30.3 |
| Switzerland | plain | 000 | 11225 | 15.9 | 50.3 |
| Switzerland | plain | 001 | 11223 | 12.4 | 48.1 |
| Switzerland | plain | 002 | 5495 | 21.9 | 32.0 |
| Switzerland | plain | 004 | 3229 | 30.5 | 32.3 |
| Switzerland | strong | 000 | 11225 | 29.3 | 38.9 |
| Switzerland | strong | 001 | 11223 | 26.7 | 37.4 |
| Switzerland | strong | 002 | 5495 | 40.7 | 22.5 |
| Switzerland | strong | 004 | 3229 | 43.7 | 22.5 |

## Class brightness after rescaling (0 = map average)

| Map | Class | R | G | RE | NIR |
|---|---|---|---|---|---|
| 000 | soil | +0.14 | -0.13 | -0.22 | -0.24 |
| 000 | crop | -1.22 | +1.38 | +2.04 | +2.01 |
| 000 | weed | -1.02 | +0.65 | +1.30 | +1.67 |
| 001 | soil | +0.16 | -0.13 | -0.22 | -0.24 |
| 001 | crop | -1.22 | +1.56 | +2.16 | +2.12 |
| 001 | weed | -1.33 | +0.70 | +1.48 | +1.78 |
| 002 | soil | +0.06 | -0.08 | -0.13 | -0.14 |
| 002 | crop | -1.33 | +1.91 | +2.89 | +2.96 |
| 002 | weed | -1.03 | +1.04 | +1.86 | +2.39 |
| 004 | soil | +0.08 | -0.06 | -0.11 | -0.13 |
| 004 | crop | -1.34 | +1.12 | +1.82 | +2.10 |
| 004 | weed | -1.11 | +0.63 | +1.32 | +1.86 |
| 006 | soil | +0.10 | +0.05 | -0.06 | -0.08 |
| 006 | crop | -2.50 | -1.20 | +1.68 | +2.05 |
| 006 | weed | -2.67 | -1.69 | +1.48 | +1.99 |
| 007 | soil | +0.03 | +0.01 | -0.02 | -0.02 |
| 007 | crop | -1.99 | -0.77 | +1.15 | +1.10 |
| 007 | weed | -2.71 | -1.23 | +2.12 | +2.50 |

Rule (Germany to Switzerland, every seed): missed at least 15%, or clean cells sprayed at least 20%. It must fail with BOTH plain and strong training to continue.
**Decision: CONTINUE. The limit does not hold, even after simple fixes.**
