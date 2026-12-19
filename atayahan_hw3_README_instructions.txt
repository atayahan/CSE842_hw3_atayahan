CSE 842
Homework 3 Instructions
Haneen Ataya


1. Requirements
Install Python 3 and the required packages:

    pip install torch transformers datasets scikit-learn numpy pandas

Run the Python commands from the main folder

2. Problem 1 - Yelp BERT
Run:

    python problem1_BERT/problem1_finetuning.py

This downloads the Yelp Review Full dataset and bert-base-cased, fine tunes the model, and prints the evaluation results. This experiment was run locally on the CPU

3. Problem 2 - Traditional AG News Models
Run the scripts from the main folder:

    python problem2_Traditional/problem2_baseline.py
    python problem2_Traditional/problem2_word_ngrams.py
    python problem2_Traditional/problem2_svm_best_validation.py
    python problem2_Traditional/problem2_svm.py

These scripts run the Logistic Regression and Linear SVM experiments usingg AG News. The validation scripts compare model, and problem2_svm.py runs the final word & character TF-IDF Linear SVM on the full training set and evaluates it on the test set

4. Problem 3 - DistilBERT
Open this notebook in Google Collab:

    problem3_BERT_Task/problem3_distilbert_agnews.ipynb

In Collab, click Runtime -> Change runtime type -> T4 GPU, then run the notebook cells in order. The notebook downloads the AG News dataset and DistilBERT model, fine tunes the classifier, and then evaluates it on the test set


