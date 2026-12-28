# Stage 2 report: baseline

U-Net, ResNet-34 (ImageNet start), cross-entropy + Dice, 100 epochs. Validation blocks only; 25 cm cells.

| Seed | Weed IoU | mIoU | Cells missed (%) | Sprayed area (%) | Area needed (%) | Extra area (points) | Clean cells sprayed (%) |
|---|---|---|---|---|---|---|---|
| 1 | 0.645 | 0.797 | 10.0 | 32.0 | 26.5 | 5.5 | 7.8 |
| 2 | 0.656 | 0.801 | 10.0 | 32.1 | 26.5 | 5.6 | 7.9 |
| 3 | 0.655 | 0.799 | 10.0 | 31.9 | 26.5 | 5.5 | 7.8 |
| Mean | 0.652 | 0.799 | 10.0 | 32.0 | 26.5 | 5.5 | 7.8 |

Limit: at least 5 points of extra area.
**Decision: CONTINUE to Stage 3. The tuned baseline still wastes spray.**
