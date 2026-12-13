# 😴 Sleep Disorder Prediction

A Random Forest classifier that predicts whether a person has **no sleep disorder, insomnia or sleep apnea** from health and lifestyle data.

## Data

[Sleep Health and Lifestyle Dataset](https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset/) (Kaggle), 374 rows: None 219, Sleep Apnea 78, Insomnia 77.

**Features:** gender, age, occupation, sleep duration, sleep quality, physical activity, stress level, BMI category, heart rate, daily steps.

## Pipeline

Label encoding → 80/20 split → standard scaling → SMOTE on the training set → `RandomForestClassifier` (100 trees).

## Run

```bash
pip install pandas scikit-learn joblib imbalanced-learn
python src/train_model.py   # run from the repository root
python src/predict.py       # asks for the features, prints the prediction
```

## Limitations

A small dataset, and the training script does not report test-set metrics yet. Not for medical use.
