# Final results for the evaluation paper

Test data opened here for the first time; all thresholds come from validation or labelled data.

## A. WeedMap Germany: test map 003

Models from Stages 2 and 3; rule and threshold chosen on the validation blocks for 10% missed. 20557 test cells, 5149 weedy.

| Model | Seed | Weed IoU | Crop IoU | mIoU | Missed weedy cells (%) | Sprayed (%) | Clean sprayed (%) |
|---|---|---|---|---|---|---|---|
| Pixel loss | 1 | 0.562 | 0.789 | 0.775 | 9.4 | 32.4 | 13.0 |
| Pixel + spray-cell loss | 1 | 0.531 | 0.779 | 0.759 | 13.4 | 27.2 | 7.3 |
| Pixel loss | 2 | 0.565 | 0.793 | 0.777 | 10.8 | 30.6 | 11.0 |
| Pixel + spray-cell loss | 2 | 0.506 | 0.779 | 0.751 | 16.6 | 27.6 | 9.0 |
| Pixel loss | 3 | 0.560 | 0.749 | 0.759 | 7.2 | 34.7 | 15.3 |
| Pixel + spray-cell loss | 3 | 0.544 | 0.776 | 0.763 | 14.6 | 26.2 | 6.4 |
| Pixel loss | mean | 0.562 | 0.777 | 0.770 | 9.1 | 32.6 | 13.1 |
| Pixel + spray-cell loss | mean | 0.527 | 0.778 | 0.758 | 14.9 | 27.0 | 7.6 |

Equal sprayed area (new model sprays as many test cells as the baseline):

| Seed | Sprayed (%) | Missed, pixel (%) | Missed, spray-cell (%) | Fewer missed (points) | 95% low | 95% high |
|---|---|---|---|---|---|---|
| 1 | 32.4 | 9.4 | 8.4 | +1.09 | -0.45 | +2.32 |
| 2 | 30.6 | 10.8 | 13.8 | -2.99 | -6.02 | -0.27 |
| 3 | 34.7 | 7.2 | 6.9 | +0.35 | -0.93 | +1.79 |

