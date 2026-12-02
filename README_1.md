# 🏦 Portuguese Bank – Term Deposit Prediction (PRCP-1000)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

A machine-learning project that helps a Portuguese bank's marketing team decide **which customers to phone** to sell a **term deposit**, based on its direct-marketing campaigns from May 2008 to November 2010.

> **Short answer:** a Random Forest model ranks customers by their probability of buying. On unseen data it finds about **64% of real buyers** (recall) with a ROC-AUC of **0.81**, so the team can call the best prospects first instead of calling everyone.

---

## 📌 Project tasks

| Task | What was done |
|---|---|
| **1. Data analysis report** | Full EDA: missing values, duplicates, distributions, outliers, and subscription rate by age, job, education, loans, contact type, month, number of calls, previous outcome and economic indicators |
| **2. Predictive model** | 4 models compared (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) with class-imbalance handling and 5-fold cross-validation |
| **3. Marketing suggestions** | 8 data-backed recommendations |
| **Model comparison report** | Side-by-side metrics and a production recommendation |
| **Challenges report** | Each data problem, the technique used and the reason |

Everything is in a single notebook: [`Portuguese_Bank_Project.ipynb`](Portuguese_Bank_Project.ipynb). A longer written explanation is in the [Project Handbook](docs/Project_Handbook.docx).

## 📊 Dataset

- **Source:** [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing), file `bank-additional-full.csv` (separator `;`)
- **Size:** 41,188 rows × 21 columns (41,176 after removing 12 duplicates)
- **Target `y`:** did the client subscribe to a term deposit? (`yes` / `no`)
- **Imbalance:** only ~11.3% of customers said *yes* (4,639 yes vs 36,537 no)

Columns cover client details (age, job, marital status, education, credit default, housing/personal loan), last-contact details (contact type, month, weekday, duration), campaign history (`campaign`, `pdays`, `previous`, `poutcome`) and five economic indicators (`emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`).

The CSV is not bundled with the notebook: download it from UCI and place it in the project folder (see [How to run](#-how-to-run)).

## 🔧 Approach

1. **Cleaning:** removed 12 duplicate rows; kept `unknown` as its own category.
2. **Data leakage fix:** dropped `duration` (call length is only known *after* the call, so a real model cannot use it).
3. **Feature engineering:** `pdays = 999` turned into a flag `was_contacted_before`, then `pdays` dropped.
4. **Encoding & scaling:** one-hot encoding (`drop_first=True`) → 52 features; `StandardScaler` fitted on training data only.
5. **Split:** 80/20 stratified train/test (`random_state=42`): 32,940 train rows, 8,236 test rows.
6. **Imbalance:** `class_weight="balanced"` and evaluation with Recall, F1 and ROC-AUC (not accuracy).
7. **Validation:** 5-fold stratified cross-validation on ROC-AUC.

## 🏆 Results

Test-set performance (8,236 customers):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV AUC (mean ± std) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.830 | 0.359 | 0.645 | 0.461 | 0.800 | 0.793 ± 0.016 |
| Decision Tree | 0.847 | 0.390 | 0.630 | 0.482 | 0.798 | 0.786 ± 0.020 |
| **Random Forest** | **0.856** | **0.410** | 0.639 | **0.500** | **0.813** | 0.801 ± 0.016 |
| Gradient Boosting | 0.842 | 0.382 | **0.653** | 0.482 | **0.813** | **0.803 ± 0.016** |

**Recommended for production: Random Forest** – best F1, precision and accuracy, tied for best ROC-AUC. Gradient Boosting is almost identical (slightly higher recall and CV score) and is a good alternative if recall matters most.

Random Forest confusion matrix: 593 buyers found, 335 missed, 853 false alarms, 6,455 correct "no" predictions.

<p align="center">
  <img src="images/model_comparison.png" width="48%" />
  <img src="images/confusion_matrix.png" width="48%" />
</p>

### Key insights from the data

- **Previous success:** customers who bought in the last campaign convert at **~65%** (vs ~9% for new customers).
- **Job:** students (**31%**) and retired (**25%**) convert best; blue-collar worst (**7%**).
- **Contact type:** cellular **14.7%** vs landline **5.2%**.
- **Month:** March, September, October and December convert at **44–51%** but had few calls; May had the most calls and only **6.4%** success.
- **Call count:** success falls from **13%** (1 call) to **~4%** (8 calls).
- **Economy:** most buyers were contacted when `euribor3m`, `emp.var.rate` and `nr.employed` were low – these are also the model's top features.

<p align="center">
  <img src="images/yes_rate_by_month.png" width="48%" />
  <img src="images/feature_importance.png" width="48%" />
</p>

## 💡 Recommendations for the marketing team

1. Call customers in order of model `buy_probability`.
2. Re-target previous successful customers first.
3. Focus on students and retired people.
4. Prefer cellular numbers over landlines.
5. Plan campaigns for March, September, October and December (pilot first – month is linked to the economy).
6. Limit calls to about 3 per customer.
7. Time campaigns for low-interest-rate periods.
8. Don't spend effort on weak segments (housing/personal loan, weekday, `default = unknown`).

## 🚀 How to run

> GitHub only **displays** notebooks; it does **not run** them. Use one of the options below to execute the code. Charts and tables appear only after you run the cells; the images above show the main results.

**Before you start:** download `bank-additional-full.csv` from the [UCI repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) (inside `bank-additional.zip`) and put it **in the same folder as the notebook**. The notebook reads it from there when it is not running in Google Colab.

### Option 1 – Your own computer
```bash
git clone https://github.com/<YOUR-USERNAME>/portuguese-bank-term-deposit.git
cd portuguese-bank-term-deposit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Portuguese_Bank_Project.ipynb
```
Then choose **Run → Run All Cells** (about 1–2 minutes).

### Option 2 – GitHub Codespaces
**Code → Codespaces → Create codespace**, add the CSV to the project folder, then:
```bash
pip install -r requirements.txt
jupyter notebook Portuguese_Bank_Project.ipynb
```

### Option 3 – Google Colab
Upload the notebook and the CSV to Google Drive, open the notebook in Colab, and in the **"Load the data"** cell change the `path = "..."` line to the location of the CSV in your own Drive (the original path points to the author's Drive). Then choose **Runtime → Run all**.

## 📁 Repository structure

```
portuguese-bank-term-deposit/
├── Portuguese_Bank_Project.ipynb   # EDA + models + reports
├── bank-additional-full.csv        # download from UCI (see above)
├── images/                         # charts used in this README
├── docs/
│   └── Project_Handbook.docx       # full project handbook
├── requirements.txt
└── README.md
```

## ⚠️ Limitations

- A random split was used. Economic variables change over time, so a **time-based split** would give a more realistic estimate for future campaigns.
- Month and economic indicators are linked, so month effects should be tested in a small pilot.
- No hyper-parameter tuning or probability-threshold optimisation yet.
- Precision is ~41%: about 6 in 10 predicted buyers will not buy. Even so, this is far better than calling at random (~11% base rate).
- The data ends in 2010, so customer behaviour may have changed.

## 🔮 Future work

Hyper-parameter tuning, threshold selection using the cost of a call versus the value of a deposit, SHAP explanations, time-based validation, saving the model with joblib and a simple Streamlit app for scoring customers.

## 📚 Reference

Moro, S., Cortez, P. & Rita, P. (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems. Dataset: UCI Machine Learning Repository – Bank Marketing.

## 👤 Author

**<YOUR NAME>** · [LinkedIn](https://linkedin.com/in/<your-id>) · [GitHub](https://github.com/<YOUR-USERNAME>)
