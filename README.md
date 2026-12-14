# Iris Flower Classification – ML Deployment

## Project Overview
This project is an end-to-end Machine Learning application that predicts the species of an Iris flower using four flower measurements.

The application uses Logistic Regression for classification and FastAPI to provide predictions through a REST API.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- FastAPI
- Uvicorn

## Dataset
The project uses the Iris dataset from Scikit-learn.

- Total records: 150
- Features: 4
- Classes: 3
  - Setosa
  - Versicolor
  - Virginica

## Model Details
- Algorithm: Logistic Regression
- Preprocessing: StandardScaler
- Train-test split: 80:20
- Test accuracy: 93.33%
- Multi-class ROC-AUC: 0.9967

## Project Structure
```text
Week4-AI-Project-Deployment/
│
├── model/
│   ├── iris_model.pkl
│   └── iris_scaler.pkl
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Execution

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Start the API:

```bash
python -m uvicorn app:app --reload
```

3. Open the API documentation:

http://127.0.0.1:8000/docs

## API Endpoint

**POST /predict**

Example input:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Example output:

```json
{
  "prediction": 0,
  "flower_name": "setosa"
}
```

## Testing Results
The API was tested successfully for all three Iris flower classes:
- Setosa
- Versicolor
- Virginica

All three test requests returned HTTP 200 OK.

## Conclusion
This project demonstrates the complete Machine Learning workflow, including data preprocessing, model training, evaluation, model serialization, and API development using FastAPI.