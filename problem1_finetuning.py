from datasets import load_dataset
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
from transformers import TrainingArguments
import numpy as np
from sklearn.metrics import accuracy_score
from transformers import Trainer

print("Loading Yelp Reviews dataset")

dataset = load_dataset("Yelp/yelp_review_full")

print(dataset)

# Smaller datasets
small_train_dataset = dataset["train"].shuffle(seed=42).select(range(1000))
small_eval_dataset = dataset["test"].shuffle(seed=42).select(range(1000))

# Load BERT tokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

print("Tokenizer loaded")
print("Training examples:", len(small_train_dataset))
print("Evaluation examples:", len(small_eval_dataset))

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True
    )

tokenized_train = small_train_dataset.map(
    tokenize_function,
    batched=True
)

tokenized_eval = small_eval_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenization complete")
print(tokenized_train)

tokenized_train = tokenized_train.remove_columns(["text"])
tokenized_eval = tokenized_eval.remove_columns(["text"])

# label to labels
tokenized_train = tokenized_train.rename_column("label", "labels")
tokenized_eval = tokenized_eval.rename_column("label", "labels")

# datasets to PyTorch format
tokenized_train.set_format("torch")
tokenized_eval.set_format("torch")

print("Dataset prepared for BERT")
print(tokenized_train[0].keys())


model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=5)

print("BERT classification model loaded")


training_args = TrainingArguments(
    output_dir="./bert_yelp_results",
    num_train_epochs=1,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_steps=50,
    report_to="none"
)

print("Training settings set")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    accuracy = accuracy_score(labels, predictions)
    return {"accuracy": accuracy}


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    compute_metrics=compute_metrics
)

print("Trainer initialized")

print("\nBERT Finetuning")

train_result = trainer.train()

print("\nTraining complete")
print("\nEvaluating BERT")

results = trainer.evaluate()

print("\nEvaluation Results:")
for key, value in results.items():
    print(f"{key}: {value}")

trainer.save_model("./bert_yelp_model")
tokenizer.save_pretrained("./bert_yelp_model")

print("Model saved")