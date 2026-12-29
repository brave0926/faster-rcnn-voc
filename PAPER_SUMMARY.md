# Paper summary: Faster R-CNN

**Ren, He, Girshick, Sun. "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal
Networks", NeurIPS 2015.** https://arxiv.org/abs/1506.01497

## Problem
Object detection = find every object in an image: a box + a class for each. Earlier detectors
(R-CNN, Fast R-CNN) first used a hand-made algorithm (Selective Search, ~2 s per image on a CPU)
to propose candidate regions. After Fast R-CNN made the network itself fast, these proposals
became the speed bottleneck.

## Key idea: the Region Proposal Network (RPN)
- The RPN is a small fully-convolutional network on top of the **same feature map** the detector
  uses, so the proposals are almost free.
- At every feature-map position it looks at k **anchors** (reference boxes of several sizes and
  shapes; default k = 9: 3 scales × 3 aspect ratios) and predicts, for each anchor:
  - an **objectness** score (object or not),
  - 4 **box offsets** that move and resize the anchor to fit the object.
- The best ~300 proposals (after NMS) go to the **Fast R-CNN head**: **RoI pooling** cuts each
  proposal's features to a fixed size, then the head predicts the class and refines the box again.
- RPN and detector are trained to **share** the convolutional features, giving one unified network.

## Training details
- Anchor labels: positive if IoU > 0.7 with a ground-truth box (or the best anchor for that box),
  negative if IoU < 0.3; anchors in between are ignored.
- 256 anchors sampled per image, up to 1:1 positive/negative.
- Loss = classification (log loss) + box regression (smooth L1, only on positive anchors).

## Main results
- VGG-16: 5 fps on a GPU (all steps included), with only 300 proposals per image.
- VOC 2007 test mAP: 69.9% (trained on VOC 2007 trainval), 73.2% (trained on VOC 2007 + 2012).
- Anchor ablation (Table 8, VOC 2007): 1 scale × 1 ratio 65.8–66.7%; 1 scale × 3 ratios
  67.9–68.8%; 3 scales × 1 ratio 69.8%; 3 scales × 3 ratios 69.9%.
  → Several **scales** matter a lot; several **ratios** add little once there are several scales.
- The basis of 1st-place entries in ILSVRC and COCO 2015 competitions.

## Limitations
- Two stages → slower than later one-stage detectors (YOLO, SSD).
- Anchors are hand-designed hyper-parameters (sizes, ratios).
- RoI pooling rounds coordinates to the feature grid; later fixed by RoIAlign (Mask R-CNN), which
  torchvision uses.

## Connection to my experiment (Stage 5)
torchvision Faster R-CNN with an ImageNet-pretrained ResNet-50 + FPN backbone (no COCO weights),
trained on VOC 2007 trainval for 12 epochs. I compare **default anchors** (3 ratios × 5 sizes)
against **square-only anchors** (1 ratio × 5 sizes): the same question as the paper's Table 8,
on a modern backbone with an FPN.