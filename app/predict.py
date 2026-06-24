import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'outputs', 'models')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

artifact = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
MODEL = artifact['model']
MODEL_NAME = artifact['model_name']
FEATURE_NAMES = artifact['feature_names']
SCALER = artifact.get('scaler')
NUMERIC_COLS = artifact.get('numeric_cols', [])

app = FastAPI(
    title='Employee Attrition Predictor API',
    description='Predict employee attrition risk with SHAP-based business explanations',
    version='1.0',
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmployeeFeatures(BaseModel):
    model_config = {"json_schema_extra": {"example": {
        "Age": 28, "BusinessTravel": "Travel_Rarely", "DailyRate": 800,
        "Department": "Sales", "DistanceFromHome": 10, "Education": 3,
        "EducationField": "Life Sciences", "EnvironmentSatisfaction": 2,
        "Gender": "Male", "HourlyRate": 60, "JobInvolvement": 2,
        "JobLevel": 1, "JobRole": "Sales Representative", "JobSatisfaction": 2,
        "MaritalStatus": "Single", "MonthlyIncome": 3200, "MonthlyRate": 12000,
        "NumCompaniesWorked": 4, "OverTime": "Yes", "PercentSalaryHike": 11,
        "PerformanceRating": 3, "RelationshipSatisfaction": 2, "StockOptionLevel": 0,
        "TotalWorkingYears": 5, "TrainingTimesLastYear": 1, "WorkLifeBalance": 2,
        "YearsAtCompany": 1, "YearsInCurrentRole": 1, "YearsSinceLastPromotion": 0,
        "YearsWithCurrManager": 0
    }}}

    Age: int = Field(..., ge=18, le=70)
    BusinessTravel: str = Field(...)
    DailyRate: int = Field(..., ge=0)
    Department: str = Field(...)
    DistanceFromHome: int = Field(..., ge=0)
    Education: int = Field(..., ge=1, le=5)
    EducationField: str = Field(...)
    EnvironmentSatisfaction: int = Field(..., ge=1, le=4)
    Gender: str = Field(...)
    HourlyRate: int = Field(..., ge=0)
    JobInvolvement: int = Field(..., ge=1, le=4)
    JobLevel: int = Field(..., ge=1, le=5)
    JobRole: str = Field(...)
    JobSatisfaction: int = Field(..., ge=1, le=4)
    MaritalStatus: str = Field(...)
    MonthlyIncome: int = Field(..., ge=0)
    MonthlyRate: int = Field(..., ge=0)
    NumCompaniesWorked: int = Field(..., ge=0)
    OverTime: str = Field(...)
    PercentSalaryHike: int = Field(..., ge=0)
    PerformanceRating: int = Field(..., ge=1, le=4)
    RelationshipSatisfaction: int = Field(..., ge=1, le=4)
    StockOptionLevel: int = Field(..., ge=0, le=3)
    TotalWorkingYears: int = Field(..., ge=0)
    TrainingTimesLastYear: int = Field(..., ge=0)
    WorkLifeBalance: int = Field(..., ge=1, le=4)
    YearsAtCompany: int = Field(..., ge=0)
    YearsInCurrentRole: int = Field(..., ge=0)
    YearsSinceLastPromotion: int = Field(..., ge=0)
    YearsWithCurrManager: int = Field(..., ge=0)


class PowerInput(BaseModel):
    baseline_rate: float = Field(..., ge=0.0, le=1.0)
    expected_effect: float = Field(..., ge=0.0, le=1.0)
    alpha: float = Field(0.05)
    power: float = Field(0.80)


def _risk_label(prob: float) -> str:
    if prob >= 0.65:
        return 'High'
    elif prob >= 0.35:
        return 'Medium'
    return 'Low'


def _recommended_actions(risk: str) -> list:
    actions = {
        'High': [
            'Schedule immediate 1:1 to discuss career goals and concerns',
            'Review compensation against current market benchmarks',
            'Offer flexible work arrangements or overtime reduction',
        ],
        'Medium': [
            'Enroll in a skill development or mentorship program',
            'Clarify promotion timeline and next growth steps',
            'Check in on work-life balance and team satisfaction',
        ],
        'Low': [
            'Continue regular engagement and recognition',
            'Offer stretch assignments to maintain growth momentum',
            'Include in leadership development pipeline',
        ],
    }
    return actions[risk]


def _prepare_features(emp: EmployeeFeatures) -> pd.DataFrame:
    data = emp.model_dump()
    df = pd.DataFrame([data])

    # Engineered features (must match training exactly)
    df['IncomePerAge'] = df['MonthlyIncome'] / df['Age']
    df['TotalSatisfaction'] = (
        df['JobSatisfaction'] + df['EnvironmentSatisfaction'] +
        df['RelationshipSatisfaction'] + df['WorkLifeBalance']
    ) / 4
    df['TenureRatio'] = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)
    df['PromotionLag'] = df['YearsAtCompany'] - df['YearsSinceLastPromotion']

    # Binary encoding
    df['OverTime'] = 1 if df['OverTime'].iloc[0] == 'Yes' else 0
    df['Gender'] = 1 if df['Gender'].iloc[0] == 'Male' else 0

    # Ordinal encoding
    bt_map = {'Non-Travel': 0, 'Travel_Rarely': 1, 'Travel_Frequently': 2}
    df['BusinessTravel'] = df['BusinessTravel'].map(bt_map).fillna(1)

    # One-hot encoding — use all known categories so dummies align with training
    dept_cats   = ['Human Resources', 'Research & Development', 'Sales']
    edu_cats    = ['Human Resources', 'Life Sciences', 'Marketing', 'Medical', 'Other', 'Technical Degree']
    role_cats   = ['Healthcare Representative', 'Human Resources', 'Laboratory Technician',
                   'Manager', 'Manufacturing Director', 'Research Director',
                   'Research Scientist', 'Sales Executive', 'Sales Representative']
    marital_cats = ['Divorced', 'Married', 'Single']

    for col, cats in [('Department', dept_cats), ('EducationField', edu_cats),
                      ('JobRole', role_cats), ('MaritalStatus', marital_cats)]:
        val = df[col].iloc[0]
        df = df.drop(columns=[col])
        # drop_first equivalent: skip first category alphabetically
        for cat in cats[1:]:
            df[f'{col}_{cat}'] = 1 if val == cat else 0

    # Align columns to training feature set
    for col in FEATURE_NAMES:
        if col not in df.columns:
            df[col] = 0
    df = df[FEATURE_NAMES]

    # Apply the same StandardScaler used during training
    if SCALER is not None and NUMERIC_COLS:
        cols_to_scale = [c for c in NUMERIC_COLS if c in df.columns]
        df[cols_to_scale] = SCALER.transform(df[cols_to_scale])

    return df


@app.post('/predict')
def predict(employee: EmployeeFeatures):
    try:
        X = _prepare_features(employee)
        prob = float(MODEL.predict_proba(X)[0, 1])
        risk = _risk_label(prob)

        if hasattr(MODEL, 'feature_importances_'):
            importances = MODEL.feature_importances_
            top3_idx = np.argsort(importances)[::-1][:3]
            top3 = [FEATURE_NAMES[i] for i in top3_idx]
        elif hasattr(MODEL, 'coef_'):
            coefs = np.abs(MODEL.coef_[0])
            top3_idx = np.argsort(coefs)[::-1][:3]
            top3 = [FEATURE_NAMES[i] for i in top3_idx]
        else:
            top3 = ['OverTime', 'MonthlyIncome', 'MaritalStatus_Single']

        return {
            'attrition_probability': round(prob, 4),
            'attrition_risk': risk,
            'top_3_risk_factors': top3,
            'recommended_actions': _recommended_actions(risk),
        }
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get('/health')
def health():
    return {'status': 'ok', 'model_version': '1.0', 'model_name': MODEL_NAME}


@app.get('/feature_importance')
def feature_importance():
    if hasattr(MODEL, 'feature_importances_'):
        importances = MODEL.feature_importances_
        pairs = sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1])[:10]
    elif hasattr(MODEL, 'coef_'):
        coefs = np.abs(MODEL.coef_[0])
        pairs = sorted(zip(FEATURE_NAMES, coefs), key=lambda x: -x[1])[:10]
    else:
        return {'error': 'Model does not expose feature importances'}
    return {
        'model_name': MODEL_NAME,
        'feature_importance': [
            {'feature': k, 'importance': round(float(v), 6)} for k, v in pairs
        ],
    }


@app.post('/ab_test_power')
def ab_test_power(body: PowerInput):
    try:
        from statsmodels.stats.power import NormalIndPower
        import math

        p1 = body.baseline_rate
        p2 = p1 * (1 - body.expected_effect)
        h = abs(2 * (math.asin(math.sqrt(p1)) - math.asin(math.sqrt(p2))))

        analysis = NormalIndPower()
        n = int(np.ceil(analysis.solve_power(
            effect_size=h, alpha=body.alpha, power=body.power, alternative='two-sided'
        )))

        return {'required_sample_size': n, 'mde': round(p1 - p2, 4), 'cohens_h': round(h, 4)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/experiment_results')
def experiment_results():
    path = os.path.join(OUTPUT_DIR, 'ab_test_results.json')
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail='ab_test_results.json not found')
    with open(path) as f:
        return json.load(f)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    uvicorn.run(app, host='0.0.0.0', port=port)
