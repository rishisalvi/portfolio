---
title: Protein docking
line: "Hunting for drugs that beat E. coli's defenses"
order: 5
place: "Synopsys Championship, Honorable Mention"
dates: "2024 to 2025"
result: "Found a drug match that binds tighter than two common antibiotics, in simulation."
why: "Some E. coli carry proteins that let them survive antibiotics. Testing drugs against each protein in a lab takes years."
slider: { label: "Move the drug into the protein", from: "Apart", to: "Bound" }
links:
  - { label: "View the poster", href: "/files/antibiotic-resistance-poster-2025.pdf" }
---

I started with 100,000 protein entries and narrowed them to five that drive resistance. Then 18 models ranked drugs against them in under 10 hours, and I docked the strongest matches in AutoDock Vina.

The best match scored −5.126 kcal/mol, against −4.817 for levofloxacin and −4.69 for ciprofloxacin. Lower means tighter. The next step would be testing it in a lab.

The protein in the drawing is simplified.
