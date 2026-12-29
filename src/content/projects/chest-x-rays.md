---
title: Pneumonia classification
line: "Spotting pneumonia, and pointing to where it hides"
order: 2
place: "Stanford AIMI"
dates: "Summer 2025"
result: "Detected pneumonia with a 0.904 AUROC."
why: "A yes or no is not enough. It helps to see where on the X-ray the model found something."
mine: "I built the classifier ensemble, trained the detector, and combined their outputs."
facts:
  - ["0.904", "AUROC"]
  - ["2", "models combined"]
  - ["48 of 1,500+", "applicants selected"]
---

## The problem

A classifier can say that an X-ray shows pneumonia without saying where. A detector can draw a box without being a good judge of the whole image. A reader needs both answers, and they need to agree.

## How it works

1. **Decide if it is there.** An ensemble of vision transformers (ViTs) looks at the whole X-ray and gives a probability of pneumonia. An ensemble averages out the mistakes that any single model makes.
2. **Find where it is.** A YOLOv11 detector draws boxes around the regions that look like pneumonia.
3. **Combine the two.** I fused the detector's boxes with the classifier's confidence, so each box also reflects what the ensemble thinks of the full image.

## Reading the result

The ensemble reached an AUROC of 0.904. Given one X-ray with pneumonia and one without, it ranks the right one higher about 90% of the time. AUROC does not depend on picking a cutoff, which is useful because the right cutoff changes with how costly a missed case is.

In the drawing on the home page, the lit area of the lung stands for the detector's job: showing where to look.
