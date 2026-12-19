
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix)
import pandas as pd
import time

# Load AG News
print("Loading AG News dataset")

dataset = load_dataset("fancyzhx/ag_news")

X_train = dataset["train"]["text"]
y_train = dataset["train"]["label"]

X_test = dataset["test"]["text"]
y_test = dataset["test"]["label"]

# Convert text into TF-IDF features
print("\nConverting text into TF-IDF features")

vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training feature shape:", X_train_tfidf.shape)
print("Testing feature shape:", X_test_tfidf.shape)

# Train Logistic Regression
print("\nTraining Logistic Regression")

start_time = time.time()

model = LogisticRegression(
    max_iter=1000,
    C=4.0
)

model.fit(X_train_tfidf, y_train)

training_time = time.time() - start_time

print(f"Training completed in {training_time:.2f} seconds")

# Make predictions
print("\nEvaluating model")

y_pred = model.predict(X_test_tfidf)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

# Display precision, recall, and F1-score
categories = ["World", "Sports", "Business", "Sci/Tech"]

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=categories
    )
)

# Display confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save results
results = {
    "Model": ["TF-IDF + Logistic Regression"],
    "Accuracy": [accuracy],
    "Training Time (s)": [training_time]
}

results_df = pd.DataFrame(results)
results_df.to_csv("baseline_results.csv", index=False)

print("\nResults saved to baseline_results.csv")
print("\nBaseline experiment complete")
