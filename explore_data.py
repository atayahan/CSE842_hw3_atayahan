
from datasets import load_dataset
import pandas as pd

# Load the AG News dataset
print("Loading AG News dataset...")

dataset = load_dataset("fancyzhx/ag_news")

# Display dataset information
print("\nDataset information:")
print(dataset)

# Define category names
categories = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

# Convert training data into a DataFrame
train_df = pd.DataFrame(dataset["train"])

# Convert testing data into a DataFrame
test_df = pd.DataFrame(dataset["test"])

# Display dataset sizes
print("\nDataset sizes:")
print("Training examples:", len(train_df))
print("Testing examples:", len(test_df))

# Display sample articles
print("\nSample news articles:")

for i in range(5):
    label = train_df.iloc[i]["label"]
    print("\nCategory:", categories[label])
    print("Article:", train_df.iloc[i]["text"])

# Display category distribution
print("\nTraining category distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nCategory names:")
for label, name in categories.items():
    print(label, "=", name)

print("\nDataset exploration complete!")
