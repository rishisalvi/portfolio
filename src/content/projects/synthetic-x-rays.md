---
title: Synthetic X-rays
area: Medical imaging
line: "Generated training data with a GAN"
order: 3
place: "Synopsys Championship and California Science and Engineering Fair"
dates: "October 2025 to April 2026"
result: "Generated 20,000 X-rays that raised recall by up to 24%."
links:
  - { label: "View the 2026 poster", href: "/files/synthetic-data-poster-2026.pdf" }
slider: { label: "Mix in generated data", from: "All real", to: "All generated" }
---

**Problem.** Medical datasets are often small or unbalanced. Can generated images help a classifier more than flipping and rotating the real ones?

**What I did.** I trained a DCGAN to generate 20,000 chest X-rays covering four conditions: pneumothorax, cardiomegaly, infiltration and effusion. I then trained DenseNet121 and ResNet101 on raw, augmented and synthetic data. I also generated patient records for six tabular datasets.

**Result.** The largest gain was for cardiomegaly with DenseNet121: 24% in recall and 14% in F1. Synthetic records improved both accuracy and recall on four of the six tabular datasets. The project won a 1st Award at Synopsys.

In the drawing, solid lines are real data and dotted lines are generated.
