# Cyberbullying Classification Using Deep Learning

A text classification system for detecting cyberbullying in social media posts,
developed as a Master's thesis project at UiTM (2025).

## Overview
This project applies deep learning techniques to automatically classify tweets
as cyberbullying or non-cyberbullying. Four neural network architectures were
built, trained, and compared using a dataset of 62,843 tweets scraped from
X (formerly Twitter) via the Apify API.

## Models Built & Results

| Model | Accuracy | Precision (CB) | Recall (CB) | F1-Score (CB) |
|-------|----------|----------------|-------------|---------------|
| FFNN  | 79%      | 0.78           | 0.81        | 0.80          |
| CNN   | 84%      | 0.88           | 0.79        | 0.83          |
| LSTM  | 83%      | 0.86           | 0.78        | 0.82          |
| BiLSTM| 83%      | 0.85           | 0.80        | 0.83          |

CNN achieved the highest accuracy (84%) and precision for cyberbullying detection.

## Methodology
- Data collected from X (Twitter) using Apify Tweet Scraper V2
- Dataset: 62,843 tweets (35,642 cyberbullying, 26,841 non-cyberbullying)
- Preprocessing: tokenisation, custom stop word removal, n-gram generation
- Class imbalance handled via upsampling
- Feature extraction: 300-dimensional GloVe embeddings
- Framework: CRISP-DM
- Built with TensorFlow/Keras in Google Colab

## Tools & Libraries
- Python, TensorFlow, Keras
- Pandas, NumPy, Scikit-learn
- NLTK, WordCloud
- Matplotlib, Seaborn
- Apify API

## Author
Ahmad Aqil bin Ahmad 'Azam
Master of Data Science, UiTM (2025)
[LinkedIn](https://linkedin.com/in/ahmad-aqil-655a42231)
