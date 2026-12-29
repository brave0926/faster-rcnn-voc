# Faster R-CNN on Pascal VOC 2007: default vs square anchors

Stage 5 of the lab course. torchvision Faster R-CNN
([Ren et al., 2015](https://arxiv.org/abs/1506.01497)) with an ImageNet-pretrained ResNet-50 + FPN
backbone (no COCO detector weights), trained on VOC 2007 trainval and evaluated on VOC 2007 test.
Same-budget comparison: **default anchors (3 aspect ratios) vs square anchors (1 aspect ratio)**.

## Result (VOC 2007 test, 4,952 images, 12 epochs, seed 0)

| Anchors | Anchors/position | Params | mAP (11-point) | mAP (area) | RPN box loss |
|---|---|---|---|---|---|
| default (0.5, 1, 2) | 3 | 41,396,536 | **74.94%** | **77.22%** | 0.0055 |
| square (1) | 1 | 41,393,966 | 74.07% | 76.30% | 0.0138 |

The anchor shape makes almost no difference (+0.87%p, like the paper's Table 8): the regression
stretches square anchors, at the cost of a 2.5× higher RPN box loss. Wide classes (sofa, cow,
horse) benefit most from the extra shapes. Details: [ANALYSIS.md](ANALYSIS.md).

![curves](results/curves.png)
![per-class AP](results/ap.png)

## Run everything with one command

```bash
git clone http://10.108.90.22:3000/brave0926/faster-rcnn-voc.git
cd faster-rcnn-voc
pip install -r requirements.txt
mkdir -p data && cd data
wget -c http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar
wget -c http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar
tar xf VOCtrainval_06-Nov-2007.tar && tar xf VOCtest_06-Nov-2007.tar && cd ..
./run_all.sh
```

`run_all.sh` trains both models (about 30 min each on one RTX 4090, including evaluation) and
writes `runs/curves.png`, `runs/ap.png` and `runs/results.md`.
Quick check: `EPOCHS=1 OUT=runs_test ./run_all.sh`.

Figures and your own images (after training):
```bash
python predict.py                      # anchors, RPN proposals, detections
python detect.py my_photo.jpg          # run the model on any image
```

## Setup used for the official run

- Data: VOC 2007 trainval (5,011 images, 12,608 non-difficult objects) / test (4,952 images),
  20 classes + background; random horizontal flip (image and boxes) for training;
  difficult objects removed from training targets and ignored in the evaluation.
- Model: `fasterrcnn_resnet50_fpn(weights=None, weights_backbone=IMAGENET1K_V1)`,
  `trainable_backbone_layers=3`, `min_size=600`, `max_size=1000`;
  anchor sizes 32–512 (one per FPN level); RoIAlign 7×7.
- Training: SGD lr 0.01, momentum 0.9, weight decay 1e-4, warmup 500 iterations,
  lr ×0.1 at epoch 9, batch 8, 12 epochs, bf16 AMP, gradient clipping at 10, seed 0.
- Evaluation: own implementation of the VOC 2007 protocol (`voc_eval.py`), IoU 0.5,
  11-point AP and area AP.
- Hardware/software: 1× RTX 4090, PyTorch 2.11.0, torchvision 0.26.0.

## Files

| File | Purpose |
|---|---|
| `data.py` | VOC 2007 dataset: XML parsing, labels 1–20, flip with boxes, collate |
| `model.py` | Faster R-CNN with the anchor switch (`default` / `square`) |
| `voc_eval.py` | VOC 2007 mAP (11-point and area), difficult objects ignored |
| `train.py` | Training with warmup, AMP, evaluation, logging |
| `plot.py` | Curves, per-class AP chart, results table |
| `predict.py` | Figures: anchors, RPN proposals, detections |
| `detect.py` | Run the trained model on any image |
| `run_all.sh` | Runs the full comparison |
| `PREDICTIONS.md` | Predictions written before the official runs |
| `ANALYSIS.md` | Predictions vs. results and interpretation |
| `PAPER_SUMMARY.md` | Summary of the Faster R-CNN paper |
| `results/` | Official logs, curves, per-class AP, table |