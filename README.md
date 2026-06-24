# 🏦 Bank Transaction Fraud Detection App

An end-to-end Machine Learning pipeline developed to detect fraudulent bank transactions from a massive 1,000,000-row dataset. This project includes thorough exploratory data analysis (EDA), handling high-cardinality and target leakage, training a tailored **XGBoost Classifier** to combat class imbalance, and deploying an interactive user interface built with **Streamlit**.

---

## 🚀 Live Demo
🔗 **[Live Streamlit App Link][(https://share.streamlit.io/)](https://bank-fraud-detection-in-xgboost.streamlit.app/)** 

## 📊 Project Overview & Dataset Nature

* **Dataset Size:** 1,000,000 rows × 26 initial features.
* **Target Variable:** `is_fraud` (Binary: 0 for legitimate, 1 for fraudulent).
* **Class Imbalance:** Highly imbalanced dataset with only **5.52%** fraudulent cases and **94.48%** legitimate cases.
* **Data Origin:** Synthetic transaction records with predefined behavioral distributions.

### Data Cleaning & Feature Selections
To eliminate overfitting and target leakage, the following columns were structurally analyzed and dropped:
1. `transaction_id` & `customer_id`: Dropped due to high cardinality.
2. `transaction_date` & `transaction_time`: Dropped as structured features like `hour_of_day`, `is_weekend`, and `is_night_transaction` were already provided.
3. `fraud_type`: Dropped immediately to prevent severe **Target Leakage**.
4. `city`: Excluded to optimize dimensionality after One-Hot Encoding categorical features (`country`, `merchant_category`, `payment_method`, `device_type`), expanding the feature pool cleanly into **66 dense columns**.

---

## ⚙️ Model Architecture & Evaluation

Traditional algorithms like standard Random Forests struggle significantly with sparse 66-column encoded structures on large rows, resulting in an unstable Recall rate ($0.00$) when heavily constrained. 

Thus, an optimized **XGBoost Classifier** was chosen due to its speed (`tree_method='hist'`) and internal scaling algorithms:

* **Handling Imbalance:** Balanced using a calculated `scale_pos_weight` (~17.0) based on class distribution density.
* **Final Performance:** Achieved a baseline **ROC-AUC Score of 0.7200**.
* **Key Finding:** Given the synthetic nature of the dataset, features show generalized distribution splits, meaning precision centers tightly around 10%, highlighting the need for specialized threshold controls in real-world risk engines.

---

## 🖥️ Streamlit Web Application Interface

The project includes a standalone web dashboard (`app.py`) that inputs custom user information and serves live inferences from the trained XGBoost configuration.


📁 Repository Structure
Plaintext
├── app.py                      # Interactive Streamlit Web Application
├── xgb_fraud_model.pkl         # Serialized Trained XGBoost Model 
├── model_columns.pkl           # Saved column list mapping for 66 encoded features
├── requirements.txt            # Python dependencies for production deployments
└── README.md                   # Project Documentation
🛠️ Tech Stack Used
Languages: Python
Libraries: Pandas, NumPy, Scikit-Learn, XGBoost, Matplotlib, Seaborn
Deployment & UI: Streamlit Cloud & GitHub Core Pipelines
