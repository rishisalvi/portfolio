---
title: Virtual screening for ABR
line: "Hunting for drugs that beat E. coli's defenses"
order: 5
place: "Synopsys Championship, Honorable Mention"
dates: "2024 to 2025"
result: "Found a drug match that binds tighter than two common antibiotics, in simulation."
why: "Some E. coli carry proteins that let them survive antibiotics, which is called antibiotic resistance (ABR). Testing drugs against each protein in a lab takes years."
mine: "This is a solo project. I filtered the proteins, trained and compared the models, and ran the docking."
facts:
  - ["100,000 to 5", "proteins, filtered"]
  - ["18", "screening models"]
  - ["−5.126", "kcal/mol, best match"]
slider: { label: "Move the drug into the protein", from: "Apart", to: "Bound" }
links:
  - { label: "Poster", href: "/portfolio/files/antibiotic-resistance-poster-2025.pdf" }
---

## The question

Can virtual screening point to drugs worth testing against resistant E. coli, faster than starting in a lab?

## Finding the targets

| Step | Proteins left |
| --- | ---: |
| GenBank entries tagged with E. coli and antibiotic resistance | 100,000 |
| Longer than 120 amino acids | 5,706 |
| Perfect matches in the CARD resistance database | 1,075 |
| Unique proteins closely tied to resistance | 5 |

## Screening the drugs

Each model has two encoders. One turns a drug's structure into numbers, and the other does the same for a protein's sequence. A multilayer perceptron then predicts how tightly the two will bind.

- **Drug encoders:** a CNN, a transformer, Morgan fingerprints, and Daylight fingerprints.
- **Protein encoders:** a CNN, and amino acid composition.
- **Training data:** KIBA, with 118,254 drug and protein pairs, split 70/10/20. DAVIS and BindingDB were supporting sources.

I compared 18 models built with DeepPurpose, some trained by me and some pretrained. The model with a CNN on both sides gave the strongest single prediction, a Kd of 0.0118, where lower means tighter. After 50 epochs, it had a mean squared error of 0.412, a Pearson correlation of 0.614, and a concordance index of 0.706.

![Line chart of training and validation loss over 50 epochs, both falling from about 0.7 with large swings](/portfolio/figures/binding-loss.webp)

*Training and validation loss. Both fall overall, but validation loss swings a lot from epoch to epoch.*

![Line chart over 50 epochs: validation error falls from 0.8 to under 0.5 while Pearson correlation and concordance index rise](/portfolio/figures/binding-metrics.webp)

*Error falls while correlation and ranking quality rise.*

## Checking with docking

I tested the top matches a second way, by simulating the physical fit in AutoDock Vina. I set exhaustiveness to 100 so that it searched widely for binding positions, and prepared the protein at pH 7.7, the internal pH of E. coli.

| Compound | Binding energy (kcal/mol) |
| --- | ---: |
| **Best match** | **−5.126** |
| Levofloxacin | −4.817 |
| Ciprofloxacin | −4.69 |

![A drug molecule in green sitting inside the binding box of a protein drawn as ribbons](/portfolio/figures/docking-best.webp)

*The best match in its docked position. More negative energy means a tighter fit.*

The whole pipeline runs in under 10 hours.

## Limits

- The lead over levofloxacin is 0.309 kcal/mol, which is small. It is a reason to test the drug, not proof that it works.
- Docking treats the protein as rigid, and real proteins move.
- A good score says nothing about how the body absorbs a drug or whether it is toxic.

The protein in the drawing on the home page is simplified.
