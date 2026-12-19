from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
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

# Convert text into TF-IDF features
print("\nConverting text into TF-IDF features")


# Define the two vectorizers
word_vec = TfidfVectorizer(max_features=100000, ngram_range=(1,2), min_df=2, sublinear_tf=True)
char_vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 7), min_df=2, sublinear_tf=True)

# Combine them using FeatureUnion
union = FeatureUnion(
    transformer_list=[
        ('tfidf_word', word_vec),
        ('tfidf_char', char_vec),
    ]
)

X_train_tfidf = union.fit_transform(X_train)
X_val_tfidf = union.transform(X_val)

print("Training feature shape:", X_train_tfidf.shape)
print("Validation feature shape:", X_val_tfidf.shape)

# Train linear SVM
print("\nTraining Linear SVM")

model = LinearSVC(C=0.25)
start_time = time.time()
model.fit(X_train_tfidf, y_train)
training_time = time.time() - start_time

print(f"Training completed in {training_time:.2f} seconds")

# Predictions
print("\nEvaluating Linear SVM")

y_pred = model.predict(X_val_tfidf)
accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(y_val, y_pred, average="macro")

print("\nAccuracy:", round(accuracy * 100, 2), "%")

categories = ["World", "Sports", "Business", "Sci/Tech"]

print("\nClassification Report:")
print(classification_report(y_val, y_pred, target_names=categories))

print("\nExperiment Summary")
print("Model: TF-IDF + Linear SVM")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Macro F1:", round(macro_f1, 4))
print("Training time:", round(training_time, 2), "seconds")