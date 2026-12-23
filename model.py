"""Faster R-CNN (ResNet-50 + FPN) for Pascal VOC 2007, with two anchor setups.

Where the three parts live in the torchvision model:

  model.backbone   ResNet-50 + FPN. Turns the image into feature maps at five
                   levels ("0", "1", "2", "3", "pool"), each with 256 channels.
  model.rpn        Region Proposal Network:
                     .anchor_generator  places anchors on every feature-map position
                     .head              3x3 conv, then per anchor an objectness
                                        score (cls_logits) and box deltas (bbox_pred)
                     (filter_proposals) NMS + top-k -> the proposals
  model.roi_heads  Second stage:
                     .box_roi_pool      MultiScaleRoIAlign, crops each proposal
                                        from the right FPN level to 7x7
                     .box_head          two fully connected layers (TwoMLPHead)
                     .box_predictor     class scores (21) + per-class box deltas

model.transform (GeneralizedRCNNTransform) normalizes the 0..1 images and
resizes them so the short side is 600 (long side at most 1000).
"""

import torch
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator

NUM_CLASSES = 21  # 20 VOC classes + background (label 0)
ANCHOR_OPTIONS = ["default", "square"]

# One anchor size per FPN level (5 levels), the same for both options.
ANCHOR_SIZES = ((32,), (64,), (128,), (256,), (512,))
ASPECT_RATIOS = {
    # 3 anchors per position: tall (0.5), square (1.0) and wide (2.0).
    "default": ((0.5, 1.0, 2.0),) * 5,
    # 1 anchor per position: square only.
    "square": ((1.0,),) * 5,
}


def build_model(anchors="default"):
    """Build Faster R-CNN with an ImageNet backbone and the chosen anchors."""
    if anchors not in ASPECT_RATIOS:
        raise ValueError(f"unknown anchors option {anchors!r}, choose from {ANCHOR_OPTIONS}")

    # The anchor generator is the only thing that differs between the options.
    # The RPN head is built from it (num_anchors_per_location), so its output
    # channels follow automatically: 3 or 1 objectness scores, 12 or 4 deltas.
    anchor_generator = AnchorGenerator(
        sizes=ANCHOR_SIZES, aspect_ratios=ASPECT_RATIOS[anchors]
    )

    model = fasterrcnn_resnet50_fpn(
        weights=None,                                    # no COCO detector weights
        weights_backbone=ResNet50_Weights.IMAGENET1K_V1, # ImageNet ResNet-50 only
        num_classes=NUM_CLASSES,                         # box_predictor outputs 21 classes
        trainable_backbone_layers=3,                     # train layer2..layer4; stem + layer1 frozen
        min_size=600,                                    # resize: short side 600
        max_size=1000,                                   # ... long side at most 1000
        rpn_anchor_generator=anchor_generator,           # -> model.rpn.anchor_generator
    )
    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    torch.manual_seed(0)

    for option in ANCHOR_OPTIONS:
        print(f"\n===== anchors = {option!r} =====")
        model = build_model(option).to(device)

        # Parameter counts (frozen backbone layers are not trainable).
        total, trainable = count_parameters(model)
        print(f"parameters: total {total:,}, trainable {trainable:,}")

        # RPN: anchors per position on each FPN level, and the head outputs.
        print("anchors per position:", model.rpn.anchor_generator.num_anchors_per_location())
        print("rpn.head.cls_logits out_channels:", model.rpn.head.cls_logits.out_channels)
        print("rpn.head.bbox_pred  out_channels:", model.rpn.head.bbox_pred.out_channels)

        # RoI heads: which FPN levels are pooled, output size, sampling ratio.
        print("roi_heads.box_roi_pool:", model.roi_heads.box_roi_pool)

        # Training-mode forward pass: 2 random images with one dummy box each.
        model.train()
        images = [torch.rand(3, 375, 500, device=device) for _ in range(2)]
        targets = [
            {
                "boxes": torch.tensor([[50.0, 60.0, 200.0, 300.0]], device=device),
                "labels": torch.tensor([1], dtype=torch.int64, device=device),
            }
            for _ in range(2)
        ]
        loss_dict = model(images, targets)
        print("losses:", {k: round(v.item(), 4) for k, v in loss_dict.items()})

        # Eval-mode forward pass: 1 random image, returns a list of predictions.
        model.eval()
        with torch.no_grad():
            preds = model([torch.rand(3, 375, 500, device=device)])
        print("predicted boxes:", preds[0]["boxes"].shape[0])

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
