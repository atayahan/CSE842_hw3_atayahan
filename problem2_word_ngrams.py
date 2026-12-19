from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
import pandas as pd
import time

# Load AG News
print("Loading AG News dataset")

dataset = load_dataset("fancyzhx/ag_news")

X_train = dataset["train"]["text"]
y_train = dataset["train"]["label"]

X_test = dataset["test"]["text"]
y_test = dataset["test"]["label"]

# Split training data to training and validation
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.10, random_state=42, stratify=y_train)

# Display sizes
print("\n Dataset Sizes:")
print("Training Ex:", len(X_train))
print("Validation Ex:", len(X_val))

# Convert text into TF-IDF features
print("\nConverting text into TF-IDF features")

vectorizer = TfidfVectorizer(
    max_features=100000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("Training feature shape:", X_train_tfidf.shape)
print("Validation feature shape:", X_val_tfidf.shape)

# Train Logistic Regression
print("\nTraining Logistic Regression")

model = LogisticRegression(max_iter=1000, C=4.0)
start_time = time.time()
model.fit(X_train_tfidf, y_train)
training_time = time.time() - start_time

print(f"Training completed in {training_time:.2f} seconds")

# Predictions
print("\nEvaluating Logistic Regression")

y_pred = model.predict(X_val_tfidf)
accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(y_val, y_pred, average="macro")

print("\nAccuracy:", round(accuracy * 100, 2), "%")

categories = ["World", "Sports", "Business", "Sci/Tech"]

print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=categories))

print("\nExperiment Summary")
print("Model: TF-IDF + Logistic Regression")
#print("N-grams: Unigrams, Bigrams, & Trigrams")
print("N-grams: Unigrams & Bigrams (1,2) ")
print("Validation Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1, 4))
print("Training Time:", round(training_time, 2), "seconds")