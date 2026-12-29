# Analysis: default vs square anchors

Setup: torchvision Faster R-CNN, ImageNet-pretrained ResNet-50 + FPN backbone (no COCO detector weights),
VOC 2007 trainval (5,011 images) for training, VOC 2007 test (4,952 images) for evaluation.
12 epochs, SGD lr 0.01 (warmup 500 iterations, ×0.1 at epoch 9), batch 8, bf16 AMP, seed 0,
one RTX 4090. The only change: the anchors.
- default: 3 aspect ratios (0.5, 1, 2) per position × 5 sizes (32–512, one per FPN level)
- square:  1 aspect ratio (1.0) per position × the same 5 sizes
Parameters: 41,396,536 vs 41,393,966 (only the RPN head's last layers differ).
Rule: a difference of ≤ ~1%p counts as no difference.

## Results (VOC 2007 test, IoU 0.5)

| Anchors | mAP (11-point) | mAP (area) | RPN box loss | Train time |
|---|---|---|---|---|
| default | **74.94%** | **77.22%** | **0.0055** | 24.4 min |
| square  | 74.07% | 76.30% | 0.0138 | 25.6 min |
| Difference | +0.87%p | +0.92%p | square 2.5× higher | ≈ same |

mAP during training (11-point, %):

| Epoch (from 0) | 1 | 3 | 5 | 7 | 9 | 11 |
|---|---|---|---|---|---|---|
| default | 43.6 | 57.7 | 67.1 | 68.3 | 75.1 | 74.9 |
| square  | 34.7 | 59.6 | 63.1 | 69.8 | 73.9 | 74.1 |

Figures: `results/curves.png`, `results/ap.png`; per-class AP in `results/results.md`.

## Prediction vs. result

| | Prediction | Result | Verdict |
|---|---|---|---|
| Q1 | default higher by ~1%p, maybe within the no-difference zone | +0.87%p | **Right**: no real difference |
| Q2 | mAP about 60–70% after 12 epochs | 74.94% / 74.07% | **Wrong**: better than predicted |
| Q3 | tall and wide classes lose most with square anchors | wide classes yes (sofa +4.7, cow +4.4, horse +2.9, aeroplane +2.1, diningtable +1.4); tall classes no (person 0.0, bottle −0.6, pottedplant +0.1) | **Partly right** |
| Q4 | RPN box-regression loss higher with square anchors | 0.0138 vs 0.0055 (2.5×), higher in every epoch | **Right** |
| Q5 | training time almost the same | 24.4 vs 25.6 min | **Right** |

## Interpretation

**1. Shape matters little once there are several sizes.** This matches the paper's Table 8
(VGG-16, VOC 2007: 3 scales × 1 ratio 69.8%, 3 scales × 3 ratios 69.9%). An anchor is only a
starting point: the RPN regression moves and stretches it, and the RoI head refines the box a
second time. So a square anchor can still become a tall or wide box.

**2. The cost of stretching shows in the RPN loss (Q4).** Square anchors are further from tall and
wide objects, so the RPN must predict larger offsets: its box loss is 2.5× higher during the whole
training. The second stage then corrects most of it, so the final mAP drops by less than 1 point.

**3. Default anchors help early.** After epoch 1: 43.6% vs 34.7% (+8.9 points). With anchors that
already fit tall and wide objects, the RPN gives useful proposals sooner. Square anchors catch up
by epoch 3, once the regression has learned to stretch.

**4. Wide objects benefit, tall ones do not (Q3).** Sofa, cow, horse, aeroplane and diningtable gain
most from the 0.5/2 shapes. Person (4,690 training objects, by far the most common class) shows no
difference: with that many examples, the regression learns to stretch square anchors into tall
boxes well. Most per-class differences are below ±1 point; with one seed, only the largest ones
(sofa, cow) should be taken as a trend.

**5. Total losses are not comparable between the two settings.** Square anchors have a lower total
loss (0.147 vs 0.186) and even lower RoI-head losses, but a lower mAP. The RPN losses are computed
over different anchor sets, and the RoI head trains on the different proposals each RPN produces.
mAP on the same test set is the fair comparison.

**6. Absolute result.** 74.94% mAP after 12 epochs is higher than the paper's 69.9% (VGG-16,
VOC 2007 trainval), thanks to the stronger backbone (ResNet-50) and the FPN, and the
learning-rate drop at epoch 9 (+6.8 points between epoch 7 and 9).

## Tests on new images (`detect.py`)
- A single cat: detected with score 0.98.
- A crowd of pigeons: about 35 birds found, but small far-away birds are missed (≈10–20 px after
  resizing, below the smallest 32 px anchor), one pigeon is called "person", and NMS merges or
  removes close neighbours.
- A top-down parking lot: about two thirds of the cars found; one taxi labelled "bottle"
  (from above, a car is a tall, narrow shape), and all people missed. VOC shows cars and people
  from street level, so a different viewpoint lowers the result: test-set accuracy is not the same
  as real-world robustness.

## Limitations
- One seed per setting; the per-class differences are within seed noise for most classes.
- Short schedule (12 epochs) and VOC 2007 trainval only (no VOC 2012).
- Only the aspect ratios were tested; the anchor sizes stayed the same.