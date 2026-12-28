---
title: Protein docking
area: Molecules and cells
line: "Protein analysis and drug binding in E. coli"
order: 5
place: "Synopsys Championship"
dates: "October 2024 to March 2025"
result: "Found a drug match that binds an E. coli protein more tightly than two common antibiotics, in simulation."
slider: { label: "Move the drug into the protein", from: "Apart", to: "Bound" }
links:
  - { label: "View the 2025 poster", href: "/files/antibiotic-resistance-poster-2025.pdf" }
---

**Problem.** Some E. coli proteins let the bacteria survive antibiotics. Testing drugs against each one in a lab is slow.

**What I did.** I analyzed 100,000 GenBank entries and narrowed them to five resistance proteins. I screened drugs against them with 18 models trained on drug and protein pairs, then docked the strongest matches in AutoDock Vina.

**Result.** The best match docked at −5.126 kcal/mol. Levofloxacin scored −4.817 and ciprofloxacin −4.69, and lower means tighter binding. These are simulations, not lab tests. The project received an Honorable Mention at Synopsys.

The drawing is a cutaway bacterium with a simplified protein inside.
