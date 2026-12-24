| scope | mIoU before | mIoU control | mIoU after | Δ mIoU vs before | Δ mIoU vs control | Δ mAP@0.5 vs before | Δ mAP@0.5 vs control |
|---|---|---|---|---|---|---|---|
| **overall** | 0.5188 | 0.5202 | 0.5527 | 0.0339 | 0.0325 | -0.0024 | -0.0156 |
| cluster 0 (low-contrast/haze) | 0.4147 | 0.4093 | 0.4193 | 0.0046 | 0.0100 | -0.0362 | -0.0283 |
| cluster 1 (dense-objects) | 0.4390 | 0.4371 | 0.5000 | 0.0610 | 0.0629 | 0.0060 | -0.0200 |
| cluster 2 (boundary-ambiguity) | 0.4588 | 0.3935 | 0.4289 | -0.0299 | 0.0354 | -0.0025 | -0.0069 |
| cluster 3 (altitude-shift (zoomed-in)) | 0.4909 | 0.5282 | 0.5287 | 0.0378 | 0.0005 | -0.0062 | -0.0025 |
| cluster 4 (altitude-shift (zoomed-in)) | 0.5321 | 0.5753 | 0.5364 | 0.0043 | -0.0388 | -0.0065 | 0.0114 |
| cluster 5 (low-contrast/haze) | 0.2165 | 0.2847 | 0.2482 | 0.0317 | -0.0365 | 0.0139 | 0.0139 |

_control = identical warm-start and epochs, trained **without** the mined hard frames; `vs control` therefore isolates the effect of the hard examples themselves. 24 hard frames were added, up-weighted x3._

