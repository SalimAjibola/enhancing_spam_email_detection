## 📨 Enhancing Spam Email Detection Using Hybrid Machine Learning Models

### 📘 Project Overview

This project focuses on developing a **hybrid spam email detection system** that combines both **traditional machine learning** and **deep learning** techniques.
It aims to classify email messages as **spam** or **ham (not spam)** with high accuracy and efficiency.

---

### 🎯 Objective

To build and compare the performance of:

* A **traditional machine learning model** (XGBoost)
* A **hybrid deep learning model** (CNN–BiLSTM)

and identify which model performs better for detecting spam emails.

---

### 🧠 Key Features

* Text preprocessing (tokenization, stopword removal, punctuation cleaning)
* TF-IDF feature extraction
* XGBoost-based spam classifier
* CNN–BiLSTM hybrid deep learning model
* Model evaluation with accuracy, precision, recall, and F1-score
* Data visualization for insights

---

### 📂 Dataset

* **File:** `spam_ham_dataset.csv`
* **Source:** [Kaggle - Spam/Ham Email Dataset](https://www.kaggle.com/datasets)
* **Attributes:**

  * `label`: Spam or Ham
  * `text`: Email message content
  * Additional derived features: text length, punctuation count

---

### 🧰 Technologies Used

| Category             | Libraries/Tools                |
| -------------------- | ------------------------------ |
| Programming Language | Python                         |
| Data Handling        | pandas, numpy                  |
| Text Processing      | nltk, re, string               |
| Feature Extraction   | TfidfVectorizer (scikit-learn) |
| Machine Learning     | xgboost                        |
| Deep Learning        | tensorflow, keras              |
| Evaluation           | scikit-learn metrics           |
| Visualization        | matplotlib, seaborn            |

---

### ⚙️ How It Works

1. **Data Cleaning:** Preprocess the text (remove stopwords, punctuation, etc.).
2. **Feature Extraction:** Convert text to numerical representation using TF-IDF.
3. **Model 1 (XGBoost):** Train and test a traditional ML classifier.
4. **Model 2 (CNN–BiLSTM):** Train a deep learning model using tokenized text sequences.
5. **Evaluation:** Compare accuracy, precision, recall, F1-score, and loss between both models.

---

### 📈 Results Summary

| Model      | Accuracy | F1 Score | Remarks                      |
| ---------- | -------- | -------- | ---------------------------- |
| XGBoost    | 97.68%   | 0.96     | Excellent baseline model     |
| CNN–BiLSTM | 98.2%    | 0.97     | Best performing hybrid model |

---

### 📊 Model Evaluation Example

```text
Accuracy: 98.2%
Precision: 0.97
Recall: 0.98
F1-Score: 0.97
AUC: 0.995
```

---

### 🚀 Installation and Usage

#### 1️⃣ Clone the Repository

```bash
git clone https://github.com/SalimAjibola/spam-email-detection.git
cd spam-email-detection
```

#### 2️⃣ Create and Activate Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate   # For macOS/Linux
.venv\Scripts\activate      # For Windows
```

#### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

#### 4️⃣ Run the Script

```bash
python main.py
```

---

### 🧪 Example Output

```
[0]     validation_0-logloss:0.54651
[10]    validation_0-logloss:0.29857
...
Accuracy: 98.2%
```

---

### 🗂️ Repository Structure

```
📦 spam-email-detection
├── data/
│   └── spam_ham_dataset.csv
├── models/
│   ├── xgb_model.json
│   └── spam_ham_cnn_lstm.h5
├── main.py
├── requirements.txt
├── README.md
└── results/
    └── evaluation_report.txt
```

---

### 💡 Future Improvements

* Implement Word2Vec or GloVe embeddings for better text representation
* Deploy the model via Flask or FastAPI for real-time email filtering
* Integrate with Gmail or Outlook APIs for live detection

---

### 👨‍💻 Author

**Olatunji Ajibola**
Full Stack & Machine Learning Developer
📍 Abuja, Nigeria
💼 [LinkedIn](https://linkedin.com/in/olatunji-ajibola) • [GitHub](https://github.com/SalimAjibola)
