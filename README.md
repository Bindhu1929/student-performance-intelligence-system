# AI-Based Student Performance Prediction and Personalized Goal Achievement System

## Project Overview

The **AI-Based Student Performance Prediction and Personalized Goal Achievement System** is a machine learning-based application designed to predict student examination scores, communicate prediction uncertainty, explain model predictions, and provide personalized academic recommendations.

The system uses Explainable AI (XAI) and a reliability-aware prediction framework to help users understand the factors influencing predicted academic performance.

## Key Features

- **Student Performance Prediction:** Predicts examination scores using a trained CatBoost regression model.
- **Prediction Reliability:** Provides prediction intervals using split conformal prediction.
- **Explainable AI:** Uses SHAP waterfall plots to explain individual predictions.
- **Personalized Recommendations:** Suggests improvements based on student input.
- **Academic Goal Tracker:** Tracks progress toward study, attendance, tutoring, and sleep goals.
- **Interactive Dashboard:** Provides a user-friendly Streamlit interface.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- SHAP
- Joblib

## Machine Learning Model

The system uses a CatBoost regression model with preprocessing through a Scikit-learn pipeline.

The model predicts `Exam_Score` using academic, behavioral, and demographic input features.

## Model Evaluation

The reliability-aware model produced the following test results:

| Metric | Result |
|---|---:|
| MAE | 0.5752 |
| RMSE | 1.6102 |
| R² | 0.804 |
| Target Prediction Interval Coverage | 90% |
| Observed Test Coverage | 89.18% |
| Average Interval Width | 1.92 |

The observed test coverage is an empirical result and does not guarantee coverage for every individual student.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to show how individual input features contribute to a prediction.

The waterfall visualization helps users understand which features push a prediction higher or lower relative to the model's baseline.

## Dataset

The project uses the Student Performance Factors dataset.

Source: https://www.kaggle.com/datasets/lainguyn123/student-performance-factors

Target variable: `Exam_Score`

## Project Files

- `app.py` – Streamlit application.
- `reliability_model.pkl` – Trained reliability-aware prediction pipeline.
- `conformal_quantile.pkl` – Saved conformal prediction quantile.
- `requirements.txt` – Python dependencies.

## Installation and Execution

1. Clone the repository:

   ```bash
   git clone https://github.com/Bindhu1929/student-performance-intelligence-system.git
   ```

2. Open the project folder:

   ```bash
   cd student-performance-intelligence-system
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## Live Application

[Open the deployed Streamlit application](https://student-performance-intelligence-system-avqrjvrsagoauuzryuremm.streamlit.app/)

## Limitations

- Predictions are estimates and should not be treated as guaranteed examination outcomes.
- The dataset does not establish causal relationships between student factors and academic performance.
- Personalized recommendations are guidance, not evidence of actual improvement in examination results.
- Prediction intervals communicate uncertainty but are not individual guarantees.

## Author

Developed as an academic machine learning project.
