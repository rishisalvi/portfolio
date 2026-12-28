---
title: Chest X-rays
area: Medical imaging
line: "Finding pneumonia, Stanford AIMI"
order: 2
place: "Stanford AIMI, summer research"
dates: "June 2025"
result: "Detected pneumonia with a 0.904 AUROC."
slider: { label: "Take a breath", from: "Breathe out", to: "Breathe in" }
---

**Problem.** Decide whether a chest X-ray shows pneumonia, and mark where.

**What I did.** I built an ensemble of vision transformers to classify the image and trained a YOLOv11 detector to box the pneumonia. I then fused the boxes with the classifier's confidence.

**Result.** The ensemble reached a 0.904 AUROC. I was 1 of 48 interns chosen from 1,500+ applicants.
