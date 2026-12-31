---
title: Synthesizing chest X-rays
line: "20,000 X-rays of patients who never existed"
order: 4
place: "Synopsys Championship, 1st Award"
dates: "2025 to 2026"
result: "Generated 20,000 X-rays across four conditions to help models learn from limited data."
why: "Rare conditions leave few scans to learn from, and privacy rules make real ones hard to share. Generated scans could help with both."
mine: "This is a solo project. I built the generator, trained every classifier, and ran the comparisons."
facts:
  - ["20,000", "X-rays generated"]
  - ["6 of 8", "tests where generated data led on a metric"]
  - ["0.28 to 0.53", "recall, best case"]
slider: { label: "Mix in generated data", from: "All real", to: "All generated" }
links:
  - { label: "Poster", href: "/portfolio/files/synthetic-data-poster-2026.pdf" }
---

## The question

Can generated scans make a classifier better than real data alone, or than simple augmentation such as crops and rotations?

## Data

The images come from the NIH Chest X-ray set: 112,120 frontal X-rays. I used four of the most common conditions and split the data 70/15/15 into training, validation, and test sets.

| Label | Images |
| --- | ---: |
| No finding | 60,361 |
| Infiltration | 19,894 |
| Effusion | 13,317 |
| Pneumothorax | 5,302 |
| Cardiomegaly | 2,776 |

Only diseased images from the training split were used to train the generator, so no test image could leak into it.

## The generator

The generator is a DCGAN. It turns 100 random numbers into a 256 × 256 X-ray through six layers, starting at 8 × 8 pixels and doubling each time. A second network, the discriminator, tries to tell generated images from real ones, and each improves by competing with the other. Training ran for 300 to 500 epochs.

![Eight generated X-rays in order, from gray noise at epoch 1 to a clear chest X-ray at epoch 500](/portfolio/figures/generated-by-epoch.webp)

*The same generator learning to draw effusion, from epoch 1 to epoch 500. None of these are real patients.*

## The comparison

I trained the same classifiers three times: on raw data, on augmented data, and with generated data. Generated or augmented images balanced normal and diseased cases 1:1.

- **DenseNet121**, with frozen pretrained layers and a custom 6-layer head. Learning rate 1e-3, cosine annealing.
- **ResNet101**, with its last layer unfrozen and a custom 8-layer head. Learning rate 1e-4, reduced on plateau.
- Both used Adam, binary cross-entropy, up to 20 epochs, and early stopping.

## Results

| Model and condition | Data | Accuracy | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| DenseNet121, cardiomegaly | Raw | **0.800** | **0.562** | 0.283 | 0.376 |
| | Augmented | 0.799 | 0.554 | 0.293 | 0.383 |
| | Generated | 0.791 | 0.508 | **0.529** | **0.518** |
| ResNet101, cardiomegaly | Raw | **0.861** | **0.769** | 0.496 | 0.603 |
| | Augmented | 0.857 | 0.700 | 0.578 | 0.633 |
| | Generated | **0.861** | 0.708 | **0.591** | **0.644** |
| ResNet101, pneumothorax | Raw | 0.822 | **0.802** | 0.536 | 0.642 |
| | Augmented | **0.852** | 0.772 | **0.720** | **0.745** |
| | Generated | 0.844 | 0.763 | 0.694 | 0.727 |

The biggest gain was for cardiomegaly, the condition with the fewest images. Recall on DenseNet121 rose from 0.283 to 0.529, so the model missed far fewer sick patients. The cost was more false alarms: precision fell from 0.562 to 0.508.

Generated data did not always win. For pneumothorax on ResNet101, plain augmentation did better. Across both models and all four conditions, generated data led on at least one metric in six of eight tests.

## Patient records too

I repeated the test on six tabular datasets, using four synthesizers (GaussianCopula, CTGAN, TVAE, and CopulaGAN) with random forest and k-nearest neighbors classifiers. Accuracy and recall both improved on four of the six. The largest gain was on heart disease, where accuracy went from 0.58 to 0.63 and recall from 0.25 to 0.32.

## Limits

- No radiologist has checked whether the generated images show real anatomy.
- Any bias in the training images carries over to the generated ones.
- The models have not been tested on X-rays from another hospital.
