---
title: Heart rhythms
line: "Telling five heart rhythms apart, and showing why"
order: 4
place: "Two IEEE conference papers"
dates: "2024"
result: "Told five heart rhythms apart with 94.44% accuracy."
why: "An irregular heartbeat is hard to read by eye. A model can be fast, but people need to see why it gave its answer."
links:
  - { label: "Rhythm paper", href: "https://ieeexplore.ieee.org/abstract/document/10771053" }
  - { label: "Bradycardia paper", href: "https://ieeexplore.ieee.org/abstract/document/10504361" }
---

I wrote both papers in high school. The first sorts ECG recordings into five rhythms, then uses LIME to show which parts of the signal led to each answer.

The second looks for sinus bradycardia, a heart rate that stays under 60 bpm. Its best model reached 98% accuracy, tested on a small group of 50 patients.

The signal here is drawn, not recorded from a patient.
