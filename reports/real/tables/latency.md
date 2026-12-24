| backend | resolution | batch | mean ms | p50 ms | p95 ms | FPS | device |
|---|---|---|---|---|---|---|---|
| pytorch-eager | 224x224 | 1 | 8.79 | 8.57 | 9.61 | 113.74 | cuda:NVIDIA A40 |
| torchscript | 224x224 | 1 | 12.73 | 4.90 | 5.66 | 78.53 | cuda:NVIDIA A40 |
| pytorch-eager | 224x224 | 1 | 40.94 | 41.03 | 54.47 | 24.43 | cpu |
| torchscript | 224x224 | 1 | 30.22 | 28.25 | 36.77 | 33.09 | cpu |
| onnxruntime | 224x224 | 1 | 3.10 | 3.10 | 3.17 | 322.16 | cuda:NVIDIA A40 (CUDAExecutionProvider) |
| onnxruntime | 224x224 | 1 | 48.92 | 48.54 | 56.28 | 20.44 | cpu (CPUExecutionProvider) |
| pytorch-eager | 224x224 | 8 | 14.39 | 13.96 | 14.15 | 556.12 | cuda:NVIDIA A40 |
| torchscript | 224x224 | 8 | 13.90 | 13.87 | 14.12 | 575.60 | cuda:NVIDIA A40 |
| pytorch-eager | 224x224 | 8 | 261.21 | 260.79 | 333.99 | 30.63 | cpu |
| torchscript | 224x224 | 8 | 212.96 | 212.66 | 272.20 | 37.57 | cpu |
| onnxruntime | 224x224 | 8 | 10.75 | 10.74 | 10.99 | 743.91 | cuda:NVIDIA A40 (CUDAExecutionProvider) |
| onnxruntime | 224x224 | 8 | 196.68 | 194.54 | 212.45 | 40.68 | cpu (CPUExecutionProvider) |
| pytorch-eager | 320x320 | 1 | 8.72 | 7.73 | 8.97 | 114.68 | cuda:NVIDIA A40 |
| torchscript | 320x320 | 1 | 14.59 | 6.79 | 6.89 | 68.56 | cuda:NVIDIA A40 |
| pytorch-eager | 320x320 | 1 | 59.54 | 59.88 | 73.18 | 16.80 | cpu |
| torchscript | 320x320 | 1 | 48.68 | 47.30 | 56.02 | 20.54 | cpu |
| onnxruntime | 320x320 | 1 | 4.20 | 4.17 | 4.43 | 237.98 | cuda:NVIDIA A40 (CUDAExecutionProvider) |
| onnxruntime | 320x320 | 1 | 85.95 | 85.77 | 92.92 | 11.63 | cpu (CPUExecutionProvider) |
| pytorch-eager | 320x320 | 8 | 25.09 | 25.06 | 25.38 | 318.79 | cuda:NVIDIA A40 |
| torchscript | 320x320 | 8 | 25.08 | 25.08 | 25.33 | 318.93 | cuda:NVIDIA A40 |
| pytorch-eager | 320x320 | 8 | 436.74 | 446.28 | 546.98 | 18.32 | cpu |
| torchscript | 320x320 | 8 | 449.96 | 461.54 | 537.10 | 17.78 | cpu |
| onnxruntime | 320x320 | 8 | 21.78 | 21.73 | 22.12 | 367.26 | cuda:NVIDIA A40 (CUDAExecutionProvider) |
| onnxruntime | 320x320 | 8 | 379.99 | 380.72 | 406.19 | 21.05 | cpu (CPUExecutionProvider) |

**Onboard feasibility at 10.0 Hz target:** best backend `onnxruntime` at 224x224 reaches 322.16 FPS -> **feasible**.

