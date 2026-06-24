# CLAUDE.md — Employee Attrition Predictor with SHAP Explainability

## Project Identity
- **Project Name:** Employee Attrition Predictor
- **Resume Target:** Data Scientist roles (ADP, Qlarant, HR-tech companies)
- **Core Value Proposition:** End-to-end ML pipeline predicting employee attrition with SHAP-based business explainability
- **Dataset:** IBM HR Analytics Employee Attrition dataset (public, Kaggle)
  - Download URL: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
  - Fallback: Also available at https://raw.githubusercontent.com/dsrscientist/dataset1/master/WA_Fn-UseC_-HR-Employee-Attrition.csv
- **GitHub Repo Name:** `employee-attrition-predictor`

---

## Strict Rules for Claude Code
1. Never fabricate metrics — all numbers must come from actual model evaluation
2. Every metric in comments/README must match the actual output of the code
3. Use only the libraries listed in requirements.txt below
4. All plots must save to `/outputs/figures/` as PNG files
5. Final model must save to `/outputs/models/` as a .pkl file
6. Notebook must be fully runnable top-to-bottom without errors
7. README.md must contain the EXACT metrics produced by the final run

---

## Project Structure to Build

```
employee-attrition-predictor/
├── CLAUDE.md                  ← this file
├── README.md                  ← auto-generated after final run
├── requirements.txt
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
├── notebooks/
│   └── attrition_analysis.ipynb    ← main analysis notebook
├── src/
│   ├── __init__.py
│   ├── data_loader.py         ← load + validate data
│   ├── eda.py                 ← all EDA functions
│   ├── features.py            ← feature engineering pipeline
│   ├── models.py              ← train + evaluate all models
│   ├── explainability.py      ← SHAP analysis
│   └── threshold_analysis.py  ← business threshold optimization
├── outputs/
│   ├── figures/               ← all saved plots
│   └── models/                ← saved model artifacts
└── app/
    └── predict.py             ← FastAPI inference endpoint
```

---

## requirements.txt

```
pandas==2.1.4
numpy==1.26.3
scikit-learn==1.3.2
xgboost==2.0.3
shap==0.44.0
matplotlib==3.8.2
seaborn==0.13.1
plotly==5.18.0
fastapi==0.109.0
uvicorn==0.27.0
joblib==1.3.2
scipy==1.11.4
imbalanced-learn==0.11.0
jupyter==1.0.0
ipykernel==6.28.0
```

---

## STEP 1 — Data Loading & Validation (src/data_loader.py)

```python
"""
Build a DataLoader class with these methods:
- load(): reads CSV, returns DataFrame
- validate(): checks shape, column names, missing values, dtypes
- summarize(): prints dataset summary stats
  - Total records
  - Attrition rate (% of Yes)
  - Class imbalance ratio
  - Missing value count per column
- split(): stratified train/test split (80/20) with random_state=42
"""
```

**Expected dataset facts (verify these match):**
- 1470 rows, 35 columns
- Target column: `Attrition` (Yes/No → encode to 1/0)
- No missing values in this dataset
- Attrition rate: ~16.1% (imbalanced)
- Drop columns: `EmployeeCount`, `EmployeeNumber`, `Over18`, `StandardHours` (zero-variance)

---

## STEP 2 — Exploratory Data Analysis (src/eda.py)

Build an `EDAAnalyzer` class. Generate and save ALL of these plots to `outputs/figures/`:

### Plot 1: `attrition_distribution.png`
- Bar chart of Attrition Yes vs No counts
- Show percentage labels on bars
- Title: "Employee Attrition Distribution"

### Plot 2: `attrition_by_department.png`
- Grouped bar chart: Attrition rate by Department
- Show 3 departments: Sales, R&D, HR

### Plot 3: `attrition_by_jobrole.png`
- Horizontal bar chart: Attrition rate by JobRole (sorted descending)

### Plot 4: `numeric_correlation_heatmap.png`
- Seaborn heatmap of all numeric feature correlations
- Annotate top 5 correlations with Attrition

### Plot 5: `age_income_scatter.png`
- Scatter plot: MonthlyIncome vs Age, colored by Attrition
- Add median lines for both axes

### Plot 6: `overtime_attrition.png`
- Bar chart: Attrition rate for OverTime Yes vs No

### Plot 7: `satisfaction_boxplot.png`
- Boxplot: JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction by Attrition

### EDA Key Findings to extract and print:
- Top 3 numeric features correlated with Attrition
- Department with highest attrition rate
- Attrition rate for OverTime=Yes vs OverTime=No
- Age group with highest attrition (bin into: <30, 30-40, 40-50, >50)

---

## STEP 3 — Feature Engineering (src/features.py)

Build a `FeatureEngineer` class with a scikit-learn Pipeline:

### Encoding:
- Binary columns (OverTime, Gender): LabelEncoder
- Ordinal columns (BusinessTravel, Education, JobLevel): OrdinalEncoder with explicit order
- Nominal columns (Department, EducationField, JobRole, MaritalStatus): OneHotEncoder(drop='first')

### New engineered features to create:
```python
# Income-to-age ratio (financial stress proxy)
df['IncomePerAge'] = df['MonthlyIncome'] / df['Age']

# Total satisfaction score (composite)
df['TotalSatisfaction'] = (
    df['JobSatisfaction'] +
    df['EnvironmentSatisfaction'] +
    df['RelationshipSatisfaction'] +
    df['WorkLifeBalance']
) / 4

# Tenure ratio (years at company vs total working years)
df['TenureRatio'] = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)

# Promotion lag (years since last promotion)
df['PromotionLag'] = df['YearsAtCompany'] - df['YearsSinceLastPromotion']
```

### Scaling:
- StandardScaler on all numeric features after encoding

### Imbalance handling:
- Use SMOTE from imbalanced-learn on training set only
- Do NOT apply SMOTE to test set
- Print class distribution before and after SMOTE

---

## STEP 4 — Model Training & Evaluation (src/models.py)

Train ALL of these models and compare them:

### Models to train:
```python
models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=200, random_state=42),
    'XGBoost': XGBClassifier(scale_pos_weight=5, n_estimators=200, random_state=42, eval_metric='logloss'),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, random_state=42),
}
```

### Cross-validation:
- StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
- Report: mean ± std for AUC-ROC, F1, Precision, Recall across folds

### Final evaluation on test set (report ALL of these):
- Confusion Matrix (save as `outputs/figures/confusion_matrix_<model>.png`)
- Classification Report (precision, recall, F1 per class)
- AUC-ROC score
- AUC-PR score (more meaningful for imbalanced data)
- Save best model as `outputs/models/best_model.pkl`

### Model comparison plot:
- Save `outputs/figures/model_comparison.png`
- Bar chart comparing all models on AUC-ROC and F1-score

### Best model selection criteria:
- Select model with highest F1-score on minority class (Attrition=Yes)
- If tie, prefer higher AUC-ROC

---

## STEP 5 — SHAP Explainability (src/explainability.py)

Build a `SHAPExplainer` class. This is the most important section for the resume.

### Global Explanations (save all to `outputs/figures/`):
```
shap_summary_bar.png       — mean |SHAP| bar chart, top 20 features
shap_summary_beeswarm.png  — beeswarm plot, top 20 features
shap_dependence_overtime.png — SHAP dependence plot for OverTime
shap_dependence_income.png   — SHAP dependence plot for MonthlyIncome
shap_dependence_age.png      — SHAP dependence plot for Age
```

### Local Explanations:
- Pick 2 sample employees: one high-risk (predicted attrition=1, high confidence) and one low-risk
- Generate waterfall plot for each: `shap_waterfall_highrisk.png`, `shap_waterfall_lowrisk.png`

### Business Insight Extraction:
Print top 5 features by mean |SHAP| value with business interpretation:
```
Feature: OverTime | SHAP Impact: X.XX | Insight: Employees working overtime are X% more likely to leave
Feature: MonthlyIncome | SHAP Impact: X.XX | Insight: Lower income strongly predicts attrition
...
```

---

## STEP 6 — Business Threshold Analysis (src/threshold_analysis.py)

Build a `ThresholdOptimizer` class:

### Precision-Recall curve:
- Plot PR curve with AUC-PR score
- Save as `outputs/figures/precision_recall_curve.png`

### Threshold optimization:
- Test thresholds from 0.1 to 0.9 in steps of 0.05
- For each threshold, compute: Precision, Recall, F1, business cost metric
- Business cost metric: assume cost of missing an attrition (FN) = $5000, false alarm (FP) = $500
- Find optimal threshold minimizing total business cost
- Save as `outputs/figures/threshold_optimization.png`

### A/B test simulation:
```python
"""
Simulate an A/B test:
- Group A (control): no intervention (baseline attrition rate)
- Group B (treatment): HR intervention applied to top 20% high-risk employees
- Assume intervention reduces attrition probability by 30% for treated employees
- Calculate: expected attrition reduction, cost savings, ROI
- Print statistical significance using scipy.stats.chi2_contingency
"""
```
Save A/B test results summary as `outputs/ab_test_results.json`

---

## STEP 7 — FastAPI Inference App (app/predict.py)

```python
"""
Build a FastAPI app with these endpoints:

POST /predict
- Input: JSON with all employee features
- Output: {
    "attrition_probability": float,
    "attrition_risk": "High" | "Medium" | "Low",
    "top_3_risk_factors": [str, str, str],
    "recommended_actions": [str, str, str]
  }

GET /health
- Returns: {"status": "ok", "model_version": "1.0"}

GET /feature_importance
- Returns top 10 SHAP feature importances as JSON

Include input validation with Pydantic models.
Include error handling for missing/invalid fields.
"""
```

---

## STEP 8 — README.md (auto-generate after running all code)

README must contain these exact sections:

```markdown
# Employee Attrition Predictor

## Problem Statement
## Dataset
## Methodology
## Results
### Model Performance (fill with ACTUAL numbers after running)
| Model | AUC-ROC | F1 (Attrition=Yes) | Precision | Recall |
|-------|---------|-------------------|-----------|--------|
| ...   |         |                   |           |        |

### Best Model: [NAME]
### Key SHAP Findings (top 5 features with business interpretation)
### A/B Test Simulation Results
## How to Run
## API Usage
## Resume-Ready Metrics (copy these into your resume)
```

---

## Resume Bullets Template (fill with real numbers after running)

```
- Built end-to-end employee attrition prediction pipeline (EDA → SMOTE → XGBoost) 
  on IBM HR dataset (1,470 employees, 16% attrition rate), achieving [AUC-ROC]% 
  AUC-ROC and [F1]% F1-score on minority class
- Applied SHAP explainability to identify top business drivers of attrition (OverTime, 
  MonthlyIncome, Age), translating model outputs into actionable HR retention insights
- Designed A/B test simulation framework using scipy.stats demonstrating [X]% 
  projected attrition reduction and $[X] cost savings via targeted HR interventions
- Optimized classification threshold using business cost function (FN=$5K, FP=$500), 
  improving recall on at-risk employees by [X]% over default 0.5 threshold
```

---

## Execution Order

Run in this exact order:
1. `pip install -r requirements.txt`
2. Download dataset to `data/`
3. Run `src/data_loader.py` — verify dataset loads correctly
4. Run `src/eda.py` — verify all 7 plots saved
5. Run `src/features.py` — verify SMOTE applied, shapes correct
6. Run `src/models.py` — verify all 4 models trained, best model saved
7. Run `src/explainability.py` — verify all SHAP plots saved
8. Run `src/threshold_analysis.py` — verify threshold plots + A/B results saved
9. Run `app/predict.py` — verify API starts on port 8000
10. Update `README.md` with all real metrics
11. Update resume bullets with real numbers

---

## Quality Gates (Claude must verify before finishing)

- [ ] All plots saved to `outputs/figures/` (minimum 14 PNG files)
- [ ] Best model saved to `outputs/models/best_model.pkl`
- [ ] `ab_test_results.json` exists and contains valid JSON
- [ ] FastAPI app runs without errors
- [ ] Notebook runs top-to-bottom without errors
- [ ] README contains real (non-placeholder) metrics
- [ ] No fabricated numbers anywhere in code or README