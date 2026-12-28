---
title: Mammograms
area: Medical imaging
line: "Segmentation, Gevaert Lab, Stanford"
order: 1
place: "Gevaert Lab, Stanford University"
dates: "April 2024 to present"
result: "Segmented 676K+ mammograms for breast cancer research."
---

**Problem.** The lab needed masks that separate breast tissue from the chest muscle on every mammogram, and there were far too many images to outline by hand.

**What I did.** I curated a dataset of 800+ masks, trained a SegFormer model on it, then ran the model across the full collection.

**Result.** On the test set the model reached a Dice score of 0.90 for breast and 0.83 for the pectoralis muscle. Its masks are used in research across the lab.
