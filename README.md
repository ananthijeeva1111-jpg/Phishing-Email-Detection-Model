# Phishing Email Detection Model

A beginner-friendly machine-learning mini project using **Python** and **Scikit-learn**.
It learns from labeled email examples and predicts whether a new email looks **Phishing** or **Safe**.

## Features
- Text analysis with TF-IDF.
- Extra email features: URL count, suspicious keyword count, email-address count, and message length.
- Logistic Regression classifier.
- Train/test split and accuracy score.
- Confusion matrix and classification report.
- Interactive command-line prediction.

> **Important:** The included dataset is a small illustrative sample so the project runs immediately. It is not large or representative enough for real-world email security. For a serious model, replace it with a properly licensed, larger, diverse, labeled dataset and evaluate it on unseen data. Never rely on this demo as the only protection against phishing.

## 1. Install Python
Use Python 3.9 or newer. Check:
```bash
python --version
```

## 2. Open the project folder in Terminal
Move into the extracted folder:
```bash
cd Phishing_Email_Detection_Model
```

## 3. Install required libraries
```bash
python -m pip install -r requirements.txt
```

## 4. Run the model
```bash
python src/train_model.py
```
The program prints accuracy, a confusion matrix, a classification report, and lets you test your own email text.

## Dataset format
`data/emails.csv` has two columns:
- `text`: email subject/body text
- `label`: `phishing` or `safe`

To use another dataset, keep these column names or update the script accordingly.

## Project structure
```text
Phishing_Email_Detection_Model/
├── data/
│   └── emails.csv
├── src/
│   └── train_model.py
├── requirements.txt
└── README.md
```

## Limitations
- The sample data is intentionally small and simplified.
- Keyword and URL counts are only clues, not proof.
- The model does not inspect actual web pages, sender authentication, attachments, or message headers.
- Accuracy on the sample data does not indicate real-world performance.
