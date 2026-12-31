# Rishi Salvi

**[See the site](https://rishisalvi.github.io/portfolio/)** · [Resume](https://rishisalvi.github.io/portfolio/files/rishi-salvi-resume.pdf) · [LinkedIn](https://linkedin.com/in/rishi-salvi) · [Email](mailto:rishi.salvi@berkeley.edu)

[![The homepage: a 3D heart drawn in contour lines, lit partway through a beat, beside a list of eight projects](.github/preview.png)](https://rishisalvi.github.io/portfolio/)

Medicine shouldn't have to wait for something to go wrong. I build machine learning systems for biomedical applications, from dataset curation and model development to evaluation and large-scale inference.

This is the code behind my site. A beating heart, drawn as a stack of contour lines, turns into each of my projects. Drag it to turn it, and click it to send a pulse through it.

## Projects

| Project | Result |
| --- | --- |
| [Mammogram segmentation](https://rishisalvi.github.io/portfolio/work/breast-imaging/) | Mapped the parts of 676K+ mammograms. |
| [Pneumonia classification](https://rishisalvi.github.io/portfolio/work/chest-x-rays/) | Detected pneumonia with a 0.904 AUROC. |
| [Arrhythmia classification](https://rishisalvi.github.io/portfolio/work/ecg/) | Told five heart rhythms apart with 94.44% accuracy. |
| [Synthesizing chest X-rays](https://rishisalvi.github.io/portfolio/work/synthetic-x-rays/) | Generated 20,000 X-rays across four conditions to help models learn from limited data. |
| [Virtual screening for antibiotic resistance](https://rishisalvi.github.io/portfolio/work/protein-docking/) | Found a drug match that binds tighter than two common antibiotics, in simulation. |
| [HLHS gene analysis](https://rishisalvi.github.io/portfolio/#heart-cells) | Researched 100+ genes that may play a part in a heart defect. |
| [Health outreach analysis](https://rishisalvi.github.io/portfolio/work/outreach/) | Found the email failure blocking 64% of outreach. |
| [Career coaching platform](https://rishisalvi.github.io/portfolio/#coaching-app) | Built features that connect career coaches with their clients. |

## Papers

- [An Explainable CNN-BiGRU Model for Arrhythmia Classification from ECG Signals](https://ieeexplore.ieee.org/abstract/document/10771053), IEEE AIxSET 2024
- [Detecting Sinus Bradycardia From ECG Signals Using Signal Processing and Machine Learning](https://ieeexplore.ieee.org/abstract/document/10504361), IEEE AIMHC 2024

## How the drawings work

- **One set of lines.** Every shape has the same number of loops and points, so any shape can turn into any other. A Python script slices 3D models into those loops, and Three.js draws them.
- **A heart that beats in order.** Each point knows which chamber or vessel it belongs to and when the signal reaches it. The atria squeeze first, then the ventricles, and then the arteries fill. The ECG trace runs on the same clock, so changing the rhythm changes both.
- **A fallback.** Visitors who prefer less motion, or whose browser can't draw in 3D, see still images instead.

## Run it

You need Node 24.

```sh
npm install
npm run dev    # then open http://localhost:4321/portfolio/
npm test       # checks the heart rhythms and the drawing files
```

| Where | What |
| --- | --- |
| `src/content/projects` | Project text, one file each |
| `src/pages` | The homepage and the project pages |
| `src/scripts/contours.ts` | The 3D drawings |
| `src/scripts/ecg.ts` | Heartbeat timing and the ECG trace |
| `scripts/slice.py` | Turns 3D models into contour lines (the source models aren't in this repo) |

Every push to `main` publishes the site.
