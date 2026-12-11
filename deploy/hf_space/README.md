---
title: Aerial VQA
emoji: 🛰️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Explainable question answering on aerial images
---

# Aerial VQA: explainable question answering on aerial images

Pick an aerial tile, ask a question ("How many buildings are there?", "Is a water area present?"), and see:

- the **answer** from a hybrid CNN-Transformer trained on RSVQA-HR (90.2% test accuracy);
- an **occlusion map** of what the answer depended on (the only one of five explanation maps that passed a faithfulness test);
- the **5 most similar training cases** and a **warning** when they disagree (warned answers are 2.4–4× more likely wrong);
- a short **explanation**: facts written by code, one paragraph written by an LLM and checked by code.

★ questions are precomputed and instant. Other questions run live on this free CPU, so they take longer
(the occlusion map alone is 256 model runs).

Code, report and full results: https://github.com/ngtdat9/rsvqa-hybrid-vqa · Author: NGO THANH DAT

**Data.** RSVQA-HR (Lobry et al., "RSVQA: Visual Question Answering for Remote Sensing Data", IEEE TGRS 2020),
built on USGS high-resolution orthoimagery (public domain) with questions and answers generated from
OpenStreetMap, so some labels are wrong or out of date. This Space holds 20 test tiles, 128-px thumbnails of
training tiles, the trained model and its retrieval index.

**Limits.** Accuracy drops 13 points in a city the model never saw; the warning fires on only 1–12% of questions;
only zero-shot CLIP was compared; the explanations were not rated by people.
