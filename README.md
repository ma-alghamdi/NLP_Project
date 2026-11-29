# NLP Project – Sentiment Analysis

## Project Overview
This project investigates the effect of negation distance on binary sentiment classification using two approaches:

- TF-IDF with Logistic Regression
- Fine-tuned RoBERTa

## Dataset
UCI Sentiment Labelled Sentences, containing reviews from Amazon, IMDb, and Yelp.

## Evaluation
Both models are evaluated using Accuracy, Macro F1, confusion matrices, negation analysis, and error analysis.

## Repository Files
- `Logistic-regression-sentiment-analysis.ipynb`: Traditional machine learning implementation.
- `LR_Method1_Files-3.zip`: Saved TF-IDF model and evaluation results.
- `RoBERTa Sentiment Analysis.ipynb`: Transformer-based implementation.

## How to Run
1. Open the Jupyter notebooks in Google Colab.
2. Enable GPU acceleration for RoBERTa.
3. Run the notebook cells in order.
4. Review the generated predictions and evaluation results.

## Tools and Libraries
Python, Pandas, Scikit-learn, Joblib, PyTorch, Hugging Face Transformers, and Google Colab.

## Dataset Source
https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
