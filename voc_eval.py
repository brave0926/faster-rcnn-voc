"""Pascal VOC 2007 detection evaluation (AP per class and mAP), in plain numpy.

How a detection is judged, for one class at a time, from high to low score:

  TP       it overlaps a ground-truth box of the same class in the same image
           with IoU >= threshold, and that box was not matched before.
  FP       it overlaps no box well enough, or its box was already matched by a
           higher-scoring detection (a duplicate).
  ignored  its best-overlapping box is marked "difficult". Such a detection is
           neither rewarded nor punished: it is neither TP nor FP.

Difficult boxes are also left out of the number of positives, so missing one
does not lower the recall. After each detection in the sorted list:

  precision = TP so far / (TP + FP so far)
  recall    = TP so far / number of non-difficult ground-truth boxes

and the AP summarizes the resulting precision-recall curve.
"""

import numpy as np
import torch

from data import VOC_CLASSES


def voc_ap(rec, prec, use_07_metric=True):
    """Average precision from cumulative recall and precision arrays."""
    rec = np.asarray(rec, dtype=np.float64)
    prec = np.asarray(prec, dtype=np.float64)

    if use_07_metric:
        # 11-point AP (VOC 2007): at each recall level t = 0.0, 0.1, ..., 1.0
        # take the best precision reached at recall >= t (0 if that recall is
        # never reached), then average the 11 values.
        # i / 10 rather than np.arange(0, 1.1, 0.1): the latter contains
        # 0.30000000000000004, which a recall of exactly 3/10 would miss.
        total = 0.0
        for i in range(11):
            reached = rec >= i / 10
            if reached.any():
                total += prec[reached].max()
        return float(total / 11)

    # Area under the curve (VOC 2010+). Add end points at recall 0 and 1, then
    # make precision non-increasing: each value becomes the maximum of itself
    # and everything to its right.
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    # Sum of rectangles: recall step * precision (zero where recall is flat).
    return float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]))


def iou(box, boxes):
    """IoU of one box [4] with many boxes [N, 4], all (x1, y1, x2, y2).

    Width is x2 - x1 (no +1), because data.py already converts the inclusive
    VOC pixel coordinates to box edges.
    """
    # Clip at 0 so boxes that do not overlap get an intersection of 0.
    iw = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = iw * ih

    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    # Avoid 0 / 0 for degenerate (zero-area) boxes.
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _to_numpy(x, dtype):
    """Tensor (any device) or array-like -> numpy array of the given dtype."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.is_floating_point():
            x = x.float()  # numpy has no bfloat16
        x = x.numpy()
    return np.asarray(x, dtype=dtype)


class VOCEvaluator:
    """Collects detections and ground truth per image, then computes the AP."""

    def __init__(self):
        self.images = {}  # image_id -> dict of numpy arrays

    def add(self, image_id, pred_boxes, pred_scores, pred_labels,
            gt_boxes, gt_labels, gt_difficult):
        """Store the detections and ground truth of one image."""
        if image_id in self.images:
            raise ValueError(f"image {image_id!r} was already added")
        # reshape keeps the shape [0, 4] for images without boxes.
        self.images[image_id] = {
            "pred_boxes": _to_numpy(pred_boxes, np.float64).reshape(-1, 4),
            "pred_scores": _to_numpy(pred_scores, np.float64),
            "pred_labels": _to_numpy(pred_labels, np.int64),
            "gt_boxes": _to_numpy(gt_boxes, np.float64).reshape(-1, 4),
            "gt_labels": _to_numpy(gt_labels, np.int64),
            "gt_difficult": _to_numpy(gt_difficult, bool),
        }

    def _match_class(self, label, iou_thresh):
        """Judge all detections of one class.

        Returns (tp, fp, num_pos): boolean arrays with one entry per detection,
        sorted by descending score, and the number of non-difficult boxes.
        An ignored detection is False in both arrays.
        """
        gt = {}  # image_id -> this class's boxes, difficult and matched flags
        num_pos = 0
        det_ids, det_scores, det_boxes = [], [], []
        for image_id, img in self.images.items():
            is_gt = img["gt_labels"] == label
            difficult = img["gt_difficult"][is_gt]
            gt[image_id] = {
                "boxes": img["gt_boxes"][is_gt],
                "difficult": difficult,
                "matched": np.zeros(len(difficult), dtype=bool),
            }
            # Difficult boxes do not count as positives.
            num_pos += int((~difficult).sum())

            is_det = img["pred_labels"] == label
            det_ids.extend([image_id] * int(is_det.sum()))
            det_scores.extend(img["pred_scores"][is_det])
            det_boxes.extend(img["pred_boxes"][is_det])

        # Sort over all images, highest score first (stable, so ties keep the
        # order in which they were added and the result is reproducible).
        order = np.argsort(-np.asarray(det_scores, dtype=np.float64), kind="stable")
        tp = np.zeros(len(order), dtype=bool)
        fp = np.zeros(len(order), dtype=bool)

        for rank, d in enumerate(order):
            g = gt[det_ids[d]]
            if len(g["boxes"]) == 0:
                fp[rank] = True  # no object of this class in the image
                continue

            # As in the official code, only the single best-overlapping box is
            # considered, whether or not it is difficult or already matched.
            overlaps = iou(det_boxes[d], g["boxes"])
            best = int(overlaps.argmax())

            if overlaps[best] < iou_thresh:
                fp[rank] = True          # poor localization or background
            elif g["difficult"][best]:
                pass                     # difficult: ignored, neither TP nor FP
            elif g["matched"][best]:
                fp[rank] = True          # duplicate of an earlier detection
            else:
                tp[rank] = True          # first detection of this box
                g["matched"][best] = True
        return tp, fp, num_pos

    def compute(self, iou_thresh=0.5):
        """Return {"ap": {class: 11-point AP}, "mAP": ..., "mAP_area": ...}.

        The means run over all 20 classes; a class without (non-difficult)
        ground truth or without detections has AP 0.
        """
        ap, ap_area = {}, {}
        for i, name in enumerate(VOC_CLASSES):
            tp, fp, num_pos = self._match_class(i + 1, iou_thresh)
            if num_pos == 0:
                ap[name] = ap_area[name] = 0.0
                continue

            tp_cum, fp_cum = np.cumsum(tp), np.cumsum(fp)
            rec = tp_cum / num_pos
            # The maximum avoids 0 / 0 while only ignored detections were seen.
            prec = tp_cum / np.maximum(tp_cum + fp_cum, 1)
            ap[name] = voc_ap(rec, prec, use_07_metric=True)
            ap_area[name] = voc_ap(rec, prec, use_07_metric=False)

        return {
            "ap": ap,
            "mAP": float(np.mean(list(ap.values()))),
            "mAP_area": float(np.mean(list(ap_area.values()))),
        }


def evaluate(model, loader, device):
    """Run the model over the loader and return VOCEvaluator.compute().

    The loader must keep the difficult objects (data.py: train=False).
    """
    device = torch.device(device)
    evaluator = VOCEvaluator()
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for images, targets in loader:
                images = [img.to(device, non_blocking=True) for img in images]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    # One dict per image; boxes are in original image pixels.
                    outputs = model(images)
                for out, tgt in zip(outputs, targets):
                    evaluator.add(
                        tgt["image_id"],
                        out["boxes"], out["scores"], out["labels"],
                        tgt["boxes"], tgt["labels"], tgt["difficult"],
                    )
    finally:
        model.train(was_training)  # leave the model in the mode we found it
    return evaluator.compute()


if __name__ == "__main__":
    evaluator = VOCEvaluator()
    evaluator.add(
        image_id=0,
        pred_boxes=[
            [10, 10, 110, 110],    # perfect, class 1             -> TP
            [200, 200, 300, 300],  # on the difficult class-1 box -> ignored
            [12, 12, 112, 112],    # duplicate of the first       -> FP
            [50, 150, 150, 250],   # perfect, class 2             -> TP
        ],
        pred_scores=[0.9, 0.8, 0.7, 0.6],
        pred_labels=[1, 1, 1, 2],
        gt_boxes=[[10, 10, 110, 110], [200, 200, 300, 300], [50, 150, 150, 250]],
        gt_labels=[1, 1, 2],
        gt_difficult=[False, True, False],
    )
    result = evaluator.compute()
    for name in VOC_CLASSES[:2]:
        print(f"AP {name:<10s} {result['ap'][name]:.4f}")

    # Class 1: the TP comes before the FP, so precision is 1.0 at recall 1.0.
    assert np.isclose(result["ap"][VOC_CLASSES[0]], 1.0)
    assert np.isclose(result["ap"][VOC_CLASSES[1]], 1.0)

    # The AP alone cannot show how the two lower-scoring class-1 detections
    # were judged (recall is already 1.0), so check the decisions directly.
    tp, fp, num_pos = evaluator._match_class(1, iou_thresh=0.5)
    assert tp.tolist() == [True, False, False]
    assert fp.tolist() == [False, False, True]  # 0.8 ignored, 0.7 duplicate
    assert num_pos == 1                         # difficult box not counted
    print("self-test passed")
