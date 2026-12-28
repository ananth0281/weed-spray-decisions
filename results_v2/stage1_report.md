# Stage 1 report: data check

A cell is weed-free if it has no weed pixel. Strict rule: a cell counts as weedy only with 10 or more weed pixels.

| Map | Valid 25 cm cells | Weed-free 10 cm (%) | 25 cm (%) | 50 cm (%) | Strict rule 10 / 25 / 50 cm (%) |
|---|---|---|---|---|---|
| 000 | 23791 | 78.5 | 52.8 | 28.7 | 86.6 / 62.4 / 35.3 |
| 001 | 19549 | 73.5 | 42.6 | 17.4 | 82.9 / 52.2 / 21.7 |
| 002 | 35495 | 93.7 | 84.5 | 72.1 | 96.4 / 89.0 / 77.6 |
| 004 | 17326 | 92.0 | 81.4 | 65.5 | 95.0 / 85.5 / 70.2 |
| All | 96161 | 85.5 | 67.6 | 49.1 | 91.0 / 74.3 / 54.5 |

Limit: at least 20% weed-free cells.
**Decision: CONTINUE with 25 cm as the main cell size.**
