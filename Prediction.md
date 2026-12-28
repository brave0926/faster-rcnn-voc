# Predictions (written before the official runs)

Comparison: same Faster R-CNN (ImageNet ResNet-50-FPN backbone, same schedule, seed 0);
only the anchors change.
- default: 3 aspect ratios per position (0.5, 1, 2) x 5 sizes (32-512, one per FPN level)
- square:  1 aspect ratio (1.0) x the same 5 sizes

Q1. mAP: default slightly higher than square, by about 1%p (could be within the ~1%p
    "no difference" zone). Reason: the RPN regression can stretch a square anchor and the RoI head
    refines the box again, and 5 sizes already cover small to large objects, so shape matters less
    than size.
Q2. Absolute mAP after the short schedule (12 epochs): about 60-70% (VOC07 11-point).
Q3. The classes that lose most with square anchors are the ones with extreme shapes:
    tall ones (person, bottle, pottedplant) and wide ones (train, sofa, bus, diningtable).
Q4. With square anchors the RPN box-regression loss (loss_rpn_box_reg) is higher, because each
    anchor must be stretched more to fit tall or wide objects.
Q5. Training time is almost the same (3x more anchors only changes the small RPN head output).