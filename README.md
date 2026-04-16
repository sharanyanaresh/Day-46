# Day-46: Week 08 Wednesday - CNNs + Embeddings

## Overview

This assignment combines computer vision and NLP representation learning.

Two practical systems were built:

1. CNN image classifier using MNIST
2. Social media moderation pipeline using classification + semantic retrieval

The project demonstrates how learned representations outperform surface-level matching in both image and text domains.

---

## Tasks Completed

### Sub-step 1: Social Media Data Audit

- Combined Reddit and Twitter datasets
- Audited class imbalance
- Created moderation labels:
  - hate_speech
  - spam

### Sub-step 2: MNIST Characterisation

- Loaded MNIST dataset
- Verified class balance
- Normalized pixels
- Reshaped for CNN input

### Sub-step 3: CNN on MNIST

Built CNN with:

- Two convolution layers
- Max pooling
- Dense classifier

Achieved strong test accuracy.

Visualized first-layer learned filters.

### Sub-step 4: Harmful Content Detection

Built hate speech detector using:

- TF-IDF
- Logistic Regression with balanced weights

Built semantic search using:

- SentenceTransformer embeddings
- Cosine similarity retrieval

### Sub-step 5: Two-Stage Moderation Pipeline

Stage 1:

Fast classifier across all posts

Stage 2:

Semantic retrieval to surface suspicious posts missed by Stage 1

Estimated analyst review load at 100,000 posts/day.

### Hard Step Completed

Compared:

- TF-IDF cosine retrieval
- Sentence embedding retrieval

Showed that semantic embeddings capture meaning beyond exact words.

---

## Folder Structure

```text
Day-46/
│── notebook.ipynb
│── README.md
│── prompts.md
│── data/
│   └── social_media_posts.csv


How to Run

Install packages:
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow sentence-transformers kagglehub

Launch:
jupyter notebook

Open:
notebook.ipynb