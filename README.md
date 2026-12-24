# AerialObstacleViT

Finds obstacles and possible landing spots in photos taken straight down from a drone. The
question: is it better to train a small head on top of a frozen vision model (DINOv2), or to ask
a model that understands text prompts (OWL-ViT, CLIP) and train nothing? And how does that
change with few labelled photos?

Python 3.11 and PyTorch. The results are from one rented NVIDIA A40; the tests run on a CPU.

## Results on real photos

The [Semantic Drone Dataset](https://dronedataset.icg.tugraz.at): 399 photos, split by blocks of
consecutive images into 280 for training, 40 for validation and 79 for testing. Its classes are
mapped to eight. "Landing zone" means paved area or grass. Values with ± are the mean and
standard deviation of three training runs with different seeds.

**Trained heads label the ground better, OWL-ViT finds objects better.**

| Model (224 px) | mIoU | Landing-zone IoU | mAP@0.5 | mAP@0.5, people and vehicles |
| --- | ---: | ---: | ---: | ---: |
| DINOv2, frozen, trained heads | 0.517 ± 0.008 | 0.783 ± 0.008 | 0.044 ± 0.004 | 0.035 ± 0.004 |
| OWL-ViT, no training | 0.238 | 0.546 | 0.213 | 0.241 |
| CLIP, no training | 0.224 | 0.312 | 0.043 | 0.000 |

**More pixels help more than anything else tried.** At 224 px a person covers a few pixels.

| Input | mIoU | Landing-zone IoU | Person IoU | Vehicle IoU | mAP@0.5 | A40, p50 per image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 224 px | 0.517 ± 0.008 | 0.783 ± 0.008 | 0.296 ± 0.018 | 0.377 ± 0.042 | 0.044 ± 0.004 | 3.1 ms |
| 448 px | 0.678 ± 0.021 | 0.848 ± 0.010 | 0.500 ± 0.044 | 0.703 ± 0.028 | 0.067 ± 0.021 | 8.5 ms |
| 672 px | 0.734 ± 0.003 | 0.880 ± 0.004 | 0.609 ± 0.019 | 0.762 ± 0.019 | 0.117 ± 0.002 | 23.3 ms |

**Training on generated scenes does not carry over.** The repository can also draw synthetic
scenes. A model trained on 192 of them does well on more of the same and badly on real photos.

| Class | Synthetic model, synthetic scenes | Synthetic model, real photos | Real-data model, real photos |
| --- | ---: | ---: | ---: |
| background | 0.384 | 0.105 | 0.245 |
| paved-area | 0.492 | 0.103 | 0.725 |
| grass | 0.839 | 0.300 | 0.740 |
| roof | 0.738 | 0.217 | 0.586 |
| tree | 0.589 | 0.166 | 0.500 |
| water | 0.439 | 0.014 | 0.663 |
| person | 0.171 | 0.004 | 0.296 |
| vehicle | 0.343 | 0.015 | 0.377 |
| **mIoU** | 0.499 | 0.115 | 0.517 |
| **Landing-zone IoU** | 0.891 | 0.564 | 0.783 |

**Training only the heads is enough.** Mean IoU by number of labelled photos. Every run has 8
passes over its photos, so fewer photos also means fewer training steps.

| Training photos | 4 | 14 | 28 | 70 | 280 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heads only | 0.149 ± 0.050 | 0.326 ± 0.023 | 0.386 ± 0.060 | 0.452 ± 0.011 | 0.500 ± 0.027 |
| Heads + LoRA, rank 4 | 0.149 ± 0.050 | 0.327 ± 0.022 | 0.391 ± 0.063 | 0.458 ± 0.015 | 0.517 ± 0.004 |
| Heads + LoRA, rank 16 | 0.149 ± 0.050 | 0.326 ± 0.023 | 0.388 ± 0.061 | 0.455 ± 0.007 | 0.504 ± 0.028 |
| Whole network | 0.089 ± 0.021 | 0.269 ± 0.047 | 0.304 ± 0.023 | 0.423 ± 0.028 | 0.522 ± 0.006 |

LoRA is never clearly better than training the heads alone. Training the whole network is worse with
few photos and catches up at 280. With 28 photos or fewer, the seed can matter as much as the method.

**Hard cases, unproven.** The 24 validation photos the model was least sure about were added to
training, three times each. mIoU went from 0.520 for a control trained equally long to 0.553.
But the control got no extra photos, so this may only show that more data helps, and it is one
seed.

Results from before December 2026 used only synthetic scenes and are gone from this repository.
All tables: [reports/real/RESULTS.md](reports/real/RESULTS.md). Raw files:
[artifacts](artifacts).

## Checked and not checked

- Checked: TorchScript and ONNX exports give the same answers as PyTorch within 0.0001 on a
  sample batch. Tests run without downloads, plus a small end-to-end run in CI.
- Not checked: other places, seasons, heights or cameras. All photos come from one dataset.
- Not checked: speed on a drone's computer. An A40 is a data-centre card.

## How to run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
make test                                         # no downloads
bash scripts/run_all.sh                           # synthetic scenes, any machine
bash scripts/run_real.sh /path/to/dataset.zip     # the results above, needs a CUDA GPU
```

Download the dataset yourself and check its terms: it is for non-commercial use and may not be
passed on. This repository contains no photos from it.

## Limitations

- "Landing zone" is a label for a kind of surface. It says nothing about slope, wires, puddles
  or whether the spot is large enough. Do not land anything with this.
- CLIP does not output boxes. They are made from connected regions of its label map, so touching
  objects count as one, which lowers its detection scores.
- Photos are squeezed to a square, which distorts them.
- The text prompts were not tuned on these photos, and OWL-ViT and CLIP ran only at their own input sizes.
- 79 test photos are few, and neighbouring photos look alike.

## What I learned

- Synthetic results told me about my generator, not about the task. The model scored 0.50 mIoU
  on generated scenes and 0.12 on real ones.
- One average hides the answer. Trained heads win on mIoU and OWL-ViT wins on boxes, so which
  one is better depends on whether I need ground or objects.
- I looked at training methods first and at input size last, but input size mattered most.
- A benchmark can measure the setup instead of the model. ONNX Runtime looked ten times too slow
  on the CPU until I limited its threads to the ones the container really had.

## License

Code: [MIT](LICENSE). The dataset has its own terms.
