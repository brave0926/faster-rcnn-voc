"""Pascal VOC 2007 dataset for torchvision's Faster R-CNN.

Expects the extracted dataset at ./data/VOCdevkit/VOC2007 with the folders
Annotations/, ImageSets/Main/ and JPEGImages/.
"""

import os
import random
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# The 20 VOC classes in the standard order. Label 0 is reserved for the
# background, so VOC_CLASSES[i] gets label i + 1.
VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)
CLASS_TO_LABEL = {name: i + 1 for i, name in enumerate(VOC_CLASSES)}

DEFAULT_ROOT = "./data/VOCdevkit/VOC2007"


def parse_voc_xml(xml_path):
    """Parse one VOC annotation file into numpy arrays (boxes, labels, difficult)."""
    root = ET.parse(xml_path).getroot()
    boxes, labels, difficult = [], [], []
    for obj in root.iter("object"):
        # Class name -> integer label (1..20).
        name = obj.find("name").text.strip()
        labels.append(CLASS_TO_LABEL[name])

        # "difficult" flag; a few files omit the tag, so treat missing as 0.
        diff_tag = obj.find("difficult")
        difficult.append(diff_tag is not None and int(diff_tag.text) == 1)

        # VOC boxes are 1-based inclusive pixel coords; subtract 1 from
        # xmin/ymin to get 0-based (x1, y1, x2, y2) coordinates.
        bb = obj.find("bndbox")
        xmin = float(bb.find("xmin").text) - 1
        ymin = float(bb.find("ymin").text) - 1
        xmax = float(bb.find("xmax").text)
        ymax = float(bb.find("ymax").text)
        boxes.append([xmin, ymin, xmax, ymax])

    # reshape keeps the shape [0, 4] for an image without objects.
    return {
        "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        "labels": np.asarray(labels, dtype=np.int64),
        "difficult": np.asarray(difficult, dtype=bool),
    }


class VOCDetection(Dataset):
    """VOC 2007 detection dataset returning (image_tensor, target) pairs."""

    def __init__(self, root=DEFAULT_ROOT, split="trainval", train=False):
        assert split in ("trainval", "test"), f"unknown split: {split}"
        self.root = root
        self.split = split
        self.train = train

        # Read the image ids (e.g. "000005") listed for this split.
        split_file = os.path.join(root, "ImageSets", "Main", f"{split}.txt")
        with open(split_file) as f:
            self.ids = [line.strip() for line in f if line.strip()]

        # Parse every XML annotation once up front, so __getitem__ only has
        # to load the JPEG from disk.
        self.annotations = [
            parse_voc_xml(os.path.join(root, "Annotations", f"{img_id}.xml"))
            for img_id in self.ids
        ]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        ann = self.annotations[idx]

        # Load the image as RGB and convert it to a float tensor [3, H, W] in
        # 0..1. No normalization: Faster R-CNN's GeneralizedRCNNTransform
        # normalizes and resizes internally.
        img_path = os.path.join(self.root, "JPEGImages", f"{img_id}.jpg")
        image = TF.to_tensor(Image.open(img_path).convert("RGB"))

        # Copy the cached arrays into fresh tensors (so the flip below never
        # modifies the cached annotation).
        boxes = torch.tensor(ann["boxes"], dtype=torch.float32)
        labels = torch.tensor(ann["labels"], dtype=torch.int64)
        difficult = torch.tensor(ann["difficult"], dtype=torch.bool)

        if self.train:
            # Standard practice: do not train on difficult objects.
            keep = ~difficult
            boxes, labels, difficult = boxes[keep], labels[keep], difficult[keep]

            # Random horizontal flip (p = 0.5) of the image and its boxes:
            # new x1 = W - old x2, new x2 = W - old x1.
            if random.random() < 0.5:
                width = image.shape[-1]
                image = TF.hflip(image)
                x1 = width - boxes[:, 2]
                x2 = width - boxes[:, 0]
                boxes[:, 0], boxes[:, 2] = x1, x2
        # For test, difficult objects stay in the target; the evaluation
        # ignores them later.

        target = {
            "boxes": boxes,          # FloatTensor[N, 4], (x1, y1, x2, y2)
            "labels": labels,        # Int64Tensor[N], 1..20
            "difficult": difficult,  # BoolTensor[N]
            "image_id": int(img_id),
        }
        return image, target


def collate_fn(batch):
    """Turn [(img, tgt), ...] into ((img, ...), (tgt, ...)).

    Detection models take lists of variable-size images and targets, so the
    batch is not stacked into one tensor.
    """
    return tuple(zip(*batch))


def get_loaders(batch_size=8, num_workers=8, root=DEFAULT_ROOT):
    """Return (train_loader, test_loader) for VOC 2007 trainval / test."""
    train_set = VOCDetection(root, split="trainval", train=True)
    test_set = VOCDetection(root, split="test", train=False)

    # Training: shuffled, with augmentation and difficult objects removed.
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=collate_fn,
        pin_memory=True, persistent_workers=num_workers > 0,
    )
    # Test: fixed order, batch size 8, all objects kept.
    test_loader = DataLoader(
        test_set, batch_size=8, shuffle=False,
        num_workers=num_workers, collate_fn=collate_fn,
        pin_memory=True,
    )
    return train_loader, test_loader


if __name__ == "__main__":
    # Build both splits (parsing all XML files once).
    trainval = VOCDetection(split="trainval", train=False)
    test = VOCDetection(split="test", train=False)
    print(f"trainval images: {len(trainval)}")
    print(f"test images:     {len(test)}")

    # Count non-difficult objects per class in trainval, straight from the
    # cached annotations (no images loaded).
    counts = Counter()
    for ann in trainval.annotations:
        for label in ann["labels"][~ann["difficult"]]:
            counts[int(label)] += 1
    print("\nnon-difficult objects per class in trainval:")
    for i, name in enumerate(VOC_CLASSES):
        print(f"  {name:<12s} {counts[i + 1]:5d}")
    print(f"  {'total':<12s} {sum(counts.values()):5d}")

    # Show one training sample: image shape, boxes and label names.
    image, target = VOCDetection(split="trainval", train=True)[0]
    print(f"\nsample image_id {target['image_id']}: image shape {tuple(image.shape)}")
    for box, label in zip(target["boxes"].tolist(), target["labels"].tolist()):
        print(f"  {VOC_CLASSES[label - 1]:<12s} {[round(v, 1) for v in box]}")
