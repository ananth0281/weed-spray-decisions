# Final results for the evaluation paper

Test data opened here for the first time; all thresholds come from validation or labelled data.

## A. FAILED

```
Traceback (most recent call last):
  File "/home/g700901/ananth/weed/code/weed_final.py", line 344, in main
    L, rows = fn(a, a.out); report += L + [""]
              ^^^^^^^^^^^^
  File "/home/g700901/ananth/weed/code/weed_final.py", line 154, in part_a
    X[m] = torch.from_numpy(x).to(dev, HALF); Y[m] = torch.from_numpy(np.where(maps[m]["valid"], maps[m]["label"], 255).astype(np.uint8)).to(dev)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: CUDA error: out of memory
CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
For debugging consider passing CUDA_LAUNCH_BLOCKING=1
Compile with `TORCH_USE_CUDA_DSA` to enable device-side assertions.


```

## B. WeedMap Switzerland: test map 005

Four shared bands, each map rescaled by itself. Labelled blocks come from maps 006 and 007 only. 53853 test cells, 116 weedy.
Check map_005.png for grass, roads or trial plots before trusting this part; map 007 had them.

| Case | Seeds | Weed IoU | Crop IoU | Missed weedy cells (%) | Sprayed (%) | Clean sprayed (%) |
|---|---|---|---|---|---|---|
| Swiss model, Swiss threshold (reference) | mean | 0.040 | 0.171 | 64.4 | 11.7 | 11.6 |
| German model, German threshold | mean | 0.016 | 0.000 | 65.8 | 12.2 | 12.1 |
| German model, threshold re-tuned on 4 Swiss blocks | mean | 0.016 | 0.000 | 81.6 | 5.5 | 5.4 |
| German model fine-tuned on 4 Swiss blocks, threshold from them | mean | 0.012 | 0.042 | 67.8 | 13.5 | 13.5 |

Per seed:

| Case | Seed | Weed IoU | Crop IoU | Missed (%) | Sprayed (%) | Clean sprayed (%) |
|---|---|---|---|---|---|---|
| Swiss model, Swiss threshold (reference) | 1 | 0.049 | 0.155 | 77.6 | 3.6 | 3.5 |
| German model, German threshold | 1 | 0.007 | 0.000 | 69.0 | 13.1 | 13.0 |
| German model, threshold re-tuned on 4 Swiss blocks | 1 | 0.007 | 0.000 | 93.1 | 1.0 | 0.9 |
| German model fine-tuned on 4 Swiss blocks, threshold from them | 1 | 0.002 | 0.032 | 75.0 | 9.7 | 9.7 |
| Swiss model, Swiss threshold (reference) | 2 | 0.034 | 0.288 | 51.7 | 22.0 | 22.0 |
| German model, German threshold | 2 | 0.004 | 0.000 | 54.3 | 19.2 | 19.2 |
| German model, threshold re-tuned on 4 Swiss blocks | 2 | 0.004 | 0.000 | 79.3 | 9.3 | 9.3 |
| German model fine-tuned on 4 Swiss blocks, threshold from them | 2 | 0.008 | 0.015 | 72.4 | 11.9 | 11.9 |
| Swiss model, Swiss threshold (reference) | 3 | 0.036 | 0.071 | 63.8 | 9.5 | 9.4 |
| German model, German threshold | 3 | 0.036 | 0.000 | 74.1 | 4.2 | 4.2 |
| German model, threshold re-tuned on 4 Swiss blocks | 3 | 0.036 | 0.000 | 72.4 | 6.1 | 6.1 |
| German model fine-tuned on 4 Swiss blocks, threshold from them | 3 | 0.026 | 0.080 | 56.0 | 19.0 | 18.9 |

## C. WeedsGalore (maize, DJI P4 Multispectral): published test split

Five bands; maize = crop, all four weed classes = weed; 25 cm cells (100 px). Spray-cell loss with lambda 1.0, k 160 (same share of the cell as k 10 on WeedMap), costs 5 : 1, fixed before this run. Rule and threshold chosen on the validation split. 936 test cells, 735 weedy.

| Model | Seed | Weed IoU | Crop IoU | mIoU | Missed weedy cells (%) | Sprayed (%) | Clean sprayed (%) |
|---|---|---|---|---|---|---|---|
| Pixel loss | 1 | 0.798 | 0.782 | 0.855 | 10.3 | 72.6 | 10.4 |
| Pixel + spray-cell loss | 1 | 0.643 | 0.744 | 0.785 | 8.4 | 77.8 | 27.4 |
| Pixel loss | 2 | 0.802 | 0.789 | 0.859 | 13.3 | 69.8 | 8.0 |
| Pixel + spray-cell loss | 2 | 0.638 | 0.735 | 0.781 | 9.3 | 76.5 | 24.4 |
| Pixel loss | 3 | 0.788 | 0.771 | 0.848 | 12.5 | 70.3 | 7.5 |
| Pixel + spray-cell loss | 3 | 0.643 | 0.739 | 0.784 | 7.8 | 78.4 | 27.9 |
| Pixel loss | mean | 0.796 | 0.781 | 0.854 | 12.1 | 70.9 | 8.6 |
| Pixel + spray-cell loss | mean | 0.641 | 0.739 | 0.783 | 8.5 | 77.6 | 26.5 |

Equal sprayed area:

| Seed | Sprayed (%) | Missed, pixel (%) | Missed, spray-cell (%) | Fewer missed (points) | 95% low | 95% high |
|---|---|---|---|---|---|---|
| 1 | 72.6 | 10.3 | 13.3 | -2.99 | -6.00 | -0.15 |
| 2 | 69.8 | 13.3 | 15.1 | -1.77 | -4.43 | +1.25 |
| 3 | 70.3 | 12.5 | 15.2 | -2.72 | -4.91 | -0.42 |

Missed weedy cells by flight date (mean of seeds):

| Model | Date | Missed (%) | Clean sprayed (%) |
|---|---|---|---|
| Pixel loss | 2023-05-25 | 33.1 | 4.3 |
| Pixel loss | 2023-05-30 | 10.7 | 14.8 |
| Pixel loss | 2023-06-06 | 3.8 | 16.7 |
| Pixel loss | 2023-06-15 | 0.0 | 66.7 |
| Pixel + spray-cell loss | 2023-05-25 | 26.4 | 22.9 |
| Pixel + spray-cell loss | 2023-05-30 | 6.5 | 30.1 |
| Pixel + spray-cell loss | 2023-06-06 | 1.5 | 42.9 |
| Pixel + spray-cell loss | 2023-06-15 | 0.9 | 33.3 |

