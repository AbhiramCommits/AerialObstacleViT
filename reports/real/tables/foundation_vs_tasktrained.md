| method | trainable params | total params | trainable % | mIoU | landing-zone IoU | mAP@0.5 | rare-class mAP@0.5 | ms/img | device |
|---|---|---|---|---|---|---|---|---|---|
| DINOv2 (frozen) + linear head | 2,083,733 | 24,140,309 | 8.632 % | 0.5067 | 0.7732 | 0.0419 | 0.0368 | 18.7 | cuda:NVIDIA A40 |
| owlvit (zero-shot) | 0 | 153,231,879 | 0.000 % | 0.2382 | 0.5462 | 0.2130 | 0.2413 | 25.4 | cuda:NVIDIA A40 |
| clip (zero-shot) | 0 | 151,277,313 | 0.000 % | 0.2238 | 0.3121 | 0.0433 | 0.0000 | 53.4 | cuda:NVIDIA A40 |
