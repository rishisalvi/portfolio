---
title: Chest X-rays
line: "Spotting pneumonia, and pointing to where it hides"
order: 2
place: "Stanford AIMI"
dates: "Summer 2025"
result: "Detected pneumonia with a 0.904 AUROC."
why: "A yes or no is not enough. It helps to see where on the X-ray the model found something."
---

An ensemble of vision transformers decides whether pneumonia is there, and a YOLOv11 detector draws a box around it. I combined the two so that each box reflects how sure the classifier is.

I did this as 1 of 48 summer interns chosen from 1,500+ applicants.
