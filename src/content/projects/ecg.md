---
title: ECG
area: Signals
line: "Two papers on detecting heart rhythm problems"
order: 4
place: "Two IEEE conference papers, sole author"
dates: "2024"
result: "Classified five heart rhythms with 94.44% accuracy."
links:
  - { label: "Arrhythmia paper on IEEE Xplore", href: "https://ieeexplore.ieee.org/abstract/document/10771053" }
  - { label: "Bradycardia paper on IEEE Xplore", href: "https://ieeexplore.ieee.org/abstract/document/10504361" }
---

**Problem.** An ECG can show a rhythm problem, but a model's answer is hard to trust if it cannot show what it looked at.

**What I did.** In one paper I built a nine-layer CNN-BiGRU that sorts recordings into five rhythms, and used LIME to show which parts of the signal drove each decision. In the other I detected sinus bradycardia, a resting rate below 60 bpm, from 18 heart rate and waveform features.

**Result.** The five-rhythm model reached 94.44% accuracy and a 0.9933 ROC AUC. The best bradycardia model reached 98% accuracy in 10-fold cross-validation on 50 patients, a small group.
