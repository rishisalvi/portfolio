---
title: Mammogram segmentation
line: "676K+ mammograms, mapped part by part"
order: 1
place: "Gevaert Lab, Stanford"
dates: "2024 to now"
result: "Mapped the parts of 676K+ mammograms."
why: "Before a mammogram can be measured, you need to know which part of it is breast and which part is chest muscle."
mine: "I curated the training masks, trained the segmentation model, and ran it on the lab's full collection."
facts:
  - ["800+", "curated masks"]
  - ["676K+", "images processed"]
  - ["3", "parts outlined"]
---

## The problem

Breast cancer research often starts with measurements of the breast itself. A mammogram also shows chest muscle and empty background, so measuring the whole picture gives the wrong answer. Outlining each part by hand is possible for hundreds of images, not for hundreds of thousands.

## How it works

1. **Curate the masks.** I put together a set of 800+ masks, where each one marks the parts of a mammogram.
2. **Train the model.** I trained a SegFormer model on them. This is semantic segmentation: the model gives every pixel a label, such as breast, glandular tissue, or pectoralis muscle.
3. **Test it.** I scored the model on a test set that was kept out of training, one part at a time.
4. **Run it at scale.** I ran the trained model on 676K+ mammograms and saved a mask for each.

## Why SegFormer suits this

SegFormer pairs a transformer encoder that reads an image at several scales with a small, light decoder. The coarse scales capture where the breast sits in the frame. The fine scales capture the edge between muscle and tissue. The light decoder also helps when a model has to run on hundreds of thousands of images.

## What it is used for

The masks are shared across the lab for breast cancer research. The mammograms and the training code are not public.
