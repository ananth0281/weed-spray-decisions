# Stage 3 report: spray-cell loss

Validation blocks only; 25 cm cells; costs 5 : 1. Reported setting: lambda = 1.0, k = 10 (chosen in the tuning round).

| Seed | Sprayed area (%) | Missed, baseline (%) | Missed, new loss (%) | Difference (points) | 95% interval | Area for 10% missed, new loss (%) | Weed IoU, baseline | Weed IoU, new |
|---|---|---|---|---|---|---|---|---|
| 1 | 32.0 | 10.00 | 9.60 | +0.40 | -1.49 to 2.28 | 31.6 | 0.645 | 0.619 |
| 2 | 32.1 | 10.00 | 9.01 | +0.99 | -0.17 to 2.24 | 31.3 | 0.656 | 0.616 |
| 3 | 31.9 | 10.00 | 9.60 | +0.40 | -1.13 to 2.03 | 31.7 | 0.655 | 0.614 |
| Mean | 32.0 | 10.00 | 9.40 | +0.59 | - | 31.5 | 0.652 | 0.616 |

## All settings tried

| lambda | k | Mean difference (points) | Worst seed (points) | Mean weed IoU |
|---|---|---|---|---|
| 0.5 | 10 | +0.09 | -0.10 | 0.631 |
| 0.2 | 10 | -0.36 | -0.59 | 0.640 |
| 1.0 | 10 | +0.59 | +0.40 | 0.616 |
| 0.5 | 5 | +0.13 | -0.51 | 0.639 |
| 0.5 | 25 | -0.31 | -0.48 | 0.582 |

## Where weeds are missed (mean of seeds, equal sprayed area)

| Group | Weedy cells | Missed, baseline (%) | Missed, new loss (%) |
|---|---|---|---|
| All weedy cells | 6061 | 10.0 | 9.4 |
| Strict: 10+ weed pixels | 4976 | 5.5 | 5.4 |
| 1-9 weed pixels | 1085 | 30.5 | 28.0 |
| 10-29 weed pixels | 1447 | 11.0 | 10.8 |
| 30-99 weed pixels | 2137 | 4.6 | 4.5 |
| 100-625 weed pixels | 1392 | 1.2 | 1.0 |
| Map 000 | 1799 | 7.6 | 7.9 |
| Map 001 | 1934 | 3.7 | 4.5 |
| Map 002 | 1529 | 15.8 | 14.1 |
| Map 004 | 799 | 19.5 | 15.7 |

Limit: at least 2 points fewer missed weedy cells in every seed.
**Decision: STOP. The spray-cell loss does not beat the tuned baseline by the agreed limit.**
