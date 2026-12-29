---
title: Synthetic X-rays
line: "20,000 X-rays of patients who never existed"
order: 3
place: "Synopsys Championship, 1st Award"
dates: "2025 to 2026"
result: "Generated 20,000 X-rays across four conditions to help models learn from limited data."
why: "Rare conditions leave few scans to learn from, and privacy rules make real ones hard to share. Generated scans could help with both."
slider: { label: "Mix in generated data", from: "All real", to: "All generated" }
links:
  - { label: "View the poster", href: "files/synthetic-data-poster-2026.pdf" }
---

I trained a generator (a DCGAN) on four conditions and compared three kinds of training data: real, augmented, and generated. I tested each kind on two models. The largest single gain came from one model on enlarged hearts, where generated data raised recall by 24% and F1 by 14%. Most other gains were smaller.

I ran the same test on patient records. Generated records improved both accuracy and recall on four of six datasets.
