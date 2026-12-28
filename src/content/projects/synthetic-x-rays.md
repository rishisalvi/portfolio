---
title: Synthetic X-rays
line: "20,000 X-rays of patients who never existed"
order: 3
place: "Synopsys Championship, 1st Award"
dates: "2025 to 2026"
result: "Generated 20,000 X-rays that raised recall by up to 24%."
why: "Rare conditions leave few scans to learn from, and privacy rules make real ones hard to share. Generated scans could help with both."
slider: { label: "Mix in generated data", from: "All real", to: "All generated" }
links:
  - { label: "View the poster", href: "/files/synthetic-data-poster-2026.pdf" }
---

I trained a generator (a DCGAN) on four conditions and compared three kinds of training data: real, augmented and generated. The largest gain was for enlarged hearts, with 24% in recall and 14% in F1.

I ran the same test on patient records. Generated records improved both accuracy and recall on four of six datasets.
