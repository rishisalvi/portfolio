---
title: Heart rhythms
line: "Telling five heart rhythms apart, and showing why"
order: 5
place: "Two IEEE conference papers"
dates: "2024"
result: "Told five heart rhythms apart with 94.44% accuracy."
why: "An irregular heartbeat is hard to read by eye. A model can be fast, but people need to see why it gave its answer."
mine: "I am the sole author of both papers, from cleaning the signals to building the models and writing up the results."
facts:
  - ["94.44%", "accuracy, five rhythms"]
  - ["0.9933", "ROC AUC"]
  - ["8,500", "ECG recordings"]
links:
  - { label: "Rhythm paper", href: "https://ieeexplore.ieee.org/abstract/document/10771053" }
  - { label: "Bradycardia paper", href: "https://ieeexplore.ieee.org/abstract/document/10504361" }
  - { label: "Demo code on GitHub", href: "https://github.com/rishisalvi/rishisalvi.github.io/blob/main/src/scripts/ecg.ts" }
---

## The rhythm model

The first model reads 10 seconds of ECG and picks one of five rhythms.

### Data and cleaning

The recordings come from a public PhysioNet database of 45,152 patients. I took 1,700 per rhythm from lead V1, so that no class outweighed another.

1. Downsample from 500 Hz to 300 Hz, which cuts computation and keeps the shape of each beat.
2. Remove baseline wander with a 0.5 Hz high-pass Butterworth filter, and filter out power-line noise.
3. Normalize with a Z-score.

### Architecture

Convolutional layers learn the shape of each beat. Recurrent layers then read those shapes in order, forward and backward, to learn the timing between beats.

| Stage | Layers | Size |
| --- | --- | --- |
| Shape of the beat | 5 × Conv1D, kernel 5, ReLU | 32, 64, 64, 128, 256 filters |
| Timing between beats | 2 × bidirectional GRU | 32, 256 units |
| Decision | Dense, then softmax | 128 units, 5 classes |

Every block uses batch normalization and dropout. Training used Adam at a learning rate of 0.0005, a batch size of 32, up to 100 epochs, L2 regularization, and early stopping.

### Results

These are scores on the 20% of recordings held out for testing.

| Rhythm | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Atrial fibrillation | 0.9826 | 0.9912 | 0.9869 |
| Tachycardia | 0.9658 | 0.9855 | 0.9755 |
| Bradycardia | 0.9443 | 0.9132 | 0.9285 |
| Normal | 0.9457 | 0.9108 | 0.9279 |
| Irregularity | 0.8835 | 0.9157 | 0.8993 |
| **Overall** | **0.9433** | **0.9436** | **0.9435** |

Irregularity was the hardest. Each beat looks normal, and only the spacing gives it away.

### Showing the reasoning

I used LIME to explain single predictions. It splits a recording into 100 segments, changes them in 300 different ways, and watches how the prediction moves. The 15 segments that matter most are highlighted, so a clinician can check a small part of the signal instead of all of it. This step builds on [an open-source version of LIME for time series](https://github.com/mdhabibi/LIME-for-Time-Series).

## The bradycardia models

The second paper asks a narrower question with much less data: 50 patients from the Lobachevsky University database, half with sinus bradycardia. Instead of a neural network, I extracted 18 features by hand. Some describe the shape of the beat, found with a discrete wavelet transform. Others describe heart rate variability, such as RMSSD.

I compared six classifiers with 10-fold cross-validation, with and without principal component analysis (PCA).

| Model | Accuracy | Accuracy with PCA |
| --- | ---: | ---: |
| K-nearest neighbors | **0.980** | **0.980** |
| Linear discriminant analysis | 0.885 | **0.980** |
| Logistic regression | 0.885 | 0.955 |
| Naive Bayes | 0.885 | 0.930 |
| Decision tree (CART) | 0.890 | 0.885 |
| Support vector machine | 0.885 | 0.865 |

Tuning mattered as much as the choice of model. The support vector machine went from 54% to 88.5% mainly by switching to a polynomial kernel.

## Limits

- Neither model has been tested on recordings from a different source.
- Fifty patients is a small study, so 98% should be read with care.
- The most important errors to reduce are abnormal rhythms labeled as normal.

The signal on the home page is drawn by code, not recorded from a patient.
