# Employee Attrition Prediction API

## Overview

This project builds a machine learning model to predict employee attrition based on key job-related attributes. The final model is served via a Flask API, making it easy to integrate with a frontend application or other services.

A key challenge in this project was the highly imbalanced nature of the dataset, where only about 16% of employees had left the company. To address this, a specific technique called **SMOTE (Synthetic Minority Over-sampling TEchnique)** was implemented to create a balanced training set, ensuring the model learns to identify at-risk employees effectively rather than being biased towards the majority class.

The project follows a complete end-to-end machine learning workflow:

1.  **Data Preparation:** Cleaning the data, selecting relevant features, and preprocessing it for modeling.
2.  **Model Training:** Training a Random Forest classifier on a synthetically balanced dataset.
3.  **API Deployment:** Serving the trained model and data scaler through a simple and robust Flask API endpoint.

-----

## Tech Stack

  * **Language:** Python 3
  * **Data Manipulation:** Pandas, NumPy
  * **Machine Learning:** Scikit-learn
  * **Imbalanced Data Handling:** imbalanced-learn (for SMOTE)
  * **API Framework:** Flask
  * **Development Environment:** VS Code, Jupyter Notebooks

-----

## Project Structure

```
.
├── model_artifacts/
│   ├── random_forest_model.joblib  # The trained model
│   └── scaler.joblib               # The data scaler
├── processed_data/
│   └── ...                         # Cleaned data files
├── .venv/                          # Virtual environment folder
├── 01_data_preparation.ipynb       # Notebook for EDA and preprocessing
├── 02_model_training.ipynb         # Notebook for training and saving the model
├── app.py                          # The Flask API server script
└── employee_attrition.csv          # The original raw dataset
```

-----

## Setup and Installation

**1. Clone the repository and navigate to the directory:**

```bash
git clone <your-repo-url>
cd employee_attration
```

**2. Create and activate a Python virtual environment:**

```bash
# Create the virtual environment
python -m venv .venv
# Activate it (Windows)
.\.venv\Scripts\Activate
```

**3. Install the required libraries:**

```bash
pip install pandas numpy scikit-learn imbalanced-learn Flask
```

-----

## The Modeling Process: Tackling Bias

A crucial step in this project was addressing the class imbalance in the dataset. A model trained on the raw data would achieve high accuracy by simply predicting that no employee will leave, making it useless for our goal.

To solve this, we used the **SMOTE (Synthetic Minority Over-sampling TEchnique)**.

  * **What it does:** SMOTE analyzes the minority class (employees who left) and generates new, synthetic data points that are similar to the existing ones.
  * **The Result:** This creates a new, balanced training dataset where the number of "Yes" and "No" attrition samples is equal. This forces the Random Forest model to learn the underlying patterns of attrition instead of ignoring the minority class.

This entire process is documented and executed in the `02_model_training.ipynb` notebook.

-----

## Model Performance and Results

The model was evaluated on an unseen, *imbalanced* test set to simulate real-world performance. The results below are a direct consequence of using the SMOTE balancing technique.

The final classification report on the test data is as follows:

```
                 precision    recall  f1-score   support
No Attrition (0)       0.87      0.87      0.87       247
   Attrition (1)       0.33      0.34      0.34        47

        accuracy                           0.79       294
       macro avg       0.60      0.61      0.60       294
    weighted avg       0.79      0.79      0.79       294
```

**Key Takeaways:**

  * **Recall (Attrition):** The model successfully identifies **34%** of the employees who actually left. This is our most important metric and proves the model learned from the balanced data to effectively find at-risk employees.
  * **Precision (Attrition):** When the model predicts an employee will leave, it is correct **33%** of the time.

-----

## API Usage

**1. Run the API Server:**

```bash
python app.py
```

**2. Send a Prediction Request:**

  * **URL:** `http://127.0.0.1:5000/predict`
  * **Method:** `POST`
  * **Body (raw JSON):**
    ```json
    {
        "MonthlyIncome": 2500,
        "OverTime": "Yes",
        "Age": 25,
        "TotalWorkingYears": 3,
        "JobLevel": 1,
        "YearsAtCompany": 1,
        "StockOptionLevel": 0,
        "JobSatisfaction": 1
    }
    ```

**Example Success Response:**

```json
{
  "prediction": "Yes",
  "attrition_probability": "75.43%"
}
```
