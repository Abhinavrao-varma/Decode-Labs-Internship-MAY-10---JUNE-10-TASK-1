# Decode-Labs-Internship-MAY-10---JUNE-10-TASK-1
This repository contains week 1 project on Breast Cancer Dataset
# Breast Cancer Prediction Project

This repository contains a complete 5-task data science project utilizing the **Breast Cancer Wisconsin Dataset**. The project covers the entire workflow from initial data collection and preprocessing to exploratory data analysis (EDA), data visualization, and predictive machine learning modeling.

## 📋 Project Overview
The objective of this project is to analyze the cellular characteristics of tumor masses to build a highly accurate machine learning classifier that predicts whether a breast tumor is **Malignant (0)** or **Benign (1)**.

---

## 🛠️ Project Structure
The project workflow is divided into 5 distinct phases:

### Task 1: Data Collection & Dataset Understanding
* **Source:** Scikit-Learn's built-in Breast Cancer Wisconsin dataset.
* **Dimensions:** 569 rows and 31 columns (30 numerical features + 1 target feature).
* **Features:** Quantitative traits computed from a digitized image of a fine needle aspirate (FNA) of a breast mass (e.g., mean radius, mean texture, mean perimeter, mean area, etc.).

### Task 2: Data Cleaning & Preprocessing
* **Missing Value Imputation:** Identified missing fields and filled them using column mean averages.
* **Deduplication:** Dropped duplicate entries to prevent data leakage and ensure model integrity.
* **Feature Scaling:** Applied `StandardScaler` to normalize the scales of the 30 features, transforming them to have a mean of 0 and a variance of 1.

### Task 3: Exploratory Data Analysis (EDA)
* Analyzed the distribution of target classes (357 Benign cases vs. 212 Malignant cases).
* Calculated feature correlations with the target to find key indicators of malignancy:
    * **Strongest Malignancy Indicators (Negative Correlation with Target):** `worst concave points` (-0.79), `worst perimeter` (-0.78), and `mean concave points` (-0.77).

### Task 4: Data Visualization
Generated comprehensive graphs using `matplotlib` to extract insights:
* **Histograms:** Checked distribution skews of spatial attributes like `mean radius`.
* **Scatter Plots:** Examined relationships between features (e.g., `mean radius` vs. `mean texture`).
* **Bar Charts:** Evaluated class imbalances in target arrays.
* **Correlation Heatmap:** Mapped out multi-collinearity across all 30 cellular attributes.

### Task 5: Predictive Modeling
* **Algorithm:** Logistic Regression with adjusted maximum solver iterations (`max_iter=5000`).
* **Data Split:** 80% Training, 20% Testing (`random_state=42`).

---

## 🚀 Model Performance Metrics

The Logistic Regression classifier achieved an outstanding **97.37% accuracy** on the test dataset.

### 📊 Confusion Matrix
```text
[[41  2]   <-- [True Malignant (TN), False Benign (FP)]
 [ 1 70]]  <-- [False Malignant (FN), True Benign (TP)]
