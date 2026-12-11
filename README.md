# Credit Card Fraud Detection Dashboard

Compare logistic regression and random forest on labeled credit card transactions. Adjust the classification threshold to see how many fraudulent transactions each model misses and how many legitimate transactions it flags.

## Run locally

From the repository root, run the following commands in a Python environment:

```sh
python -m pip install -r requirements.txt
python fraud_dashboard.py
```

The first run downloads `creditcard.csv` into the current directory. To use an existing copy, place it there before running the script. After training finishes, open `dashboard.html` in a browser.

## How to read the results

The script removes duplicate rows and uses a stratified 60/20/20 split for training, validation, and testing. For each model, it selects the threshold with the highest validation F1 across 99 candidates. The dashboard reports performance on the held-out test set.

Use the confusion matrix to compare false alerts and missed frauds at a chosen threshold. The ROC and precision–recall curves summarize performance across thresholds. The value labeled PR AUC is computed using average precision.
