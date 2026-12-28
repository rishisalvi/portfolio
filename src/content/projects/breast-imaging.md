---
title: Breast imaging
area: Medical imaging
line: "Outlining tissue in 676K+ scans"
order: 1
place: "Gevaert Lab, Stanford University"
dates: "April 2024 to present"
result: "Outlined breast tissue in 676K+ scans for cancer research."
slider: { label: "Separate the layers of the scan", from: "One scan", to: "Four layers" }
---

**Problem.** The lab needed masks that separate breast tissue from the chest muscle, and 676K+ scans are too many to outline by hand.

**What I did.** I curated 800+ masks, trained a SegFormer model on them, then ran it across the full collection.

**Result.** On the test set the model reached a Dice score of 0.90 for breast and 0.83 for the pectoralis muscle. The whole lab can use the masks in its breast cancer research.
