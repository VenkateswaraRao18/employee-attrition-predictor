import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class FeatureEngineer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
        self.label_encoders = {}
        self.ordinal_encoder = None

    def engineer_features(self, df):
        df = df.copy()

        # Replace "No phone service" / "No internet service" variants if present
        for col in df.select_dtypes(include='object').columns:
            df[col] = df[col].replace({'No internet service': 'No', 'No phone service': 'No'})

        # Engineered features
        df['IncomePerAge'] = df['MonthlyIncome'] / df['Age']

        df['TotalSatisfaction'] = (
            df['JobSatisfaction'] +
            df['EnvironmentSatisfaction'] +
            df['RelationshipSatisfaction'] +
            df['WorkLifeBalance']
        ) / 4

        df['TenureRatio'] = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)

        df['PromotionLag'] = df['YearsAtCompany'] - df['YearsSinceLastPromotion']

        print(f"Engineered 4 new features: IncomePerAge, TotalSatisfaction, TenureRatio, PromotionLag")
        return df

    def encode(self, df):
        df = df.copy()

        # Binary columns
        binary_cols = ['OverTime', 'Gender']
        for col in binary_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le

        # Ordinal columns
        ordinal_specs = {
            'BusinessTravel': ['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'],
            'Education': [1, 2, 3, 4, 5],
            'JobLevel': [1, 2, 3, 4, 5],
        }
        for col, order in ordinal_specs.items():
            if col in df.columns:
                mapping = {v: i for i, v in enumerate(order)}
                df[col] = df[col].map(mapping).fillna(0).astype(int)

        # Nominal columns — OneHot with drop first
        nominal_cols = ['Department', 'EducationField', 'JobRole', 'MaritalStatus']
        nominal_cols = [c for c in nominal_cols if c in df.columns]
        df = pd.get_dummies(df, columns=nominal_cols, drop_first=True)

        # Drop AgeGroup if it exists (from EDA)
        if 'AgeGroup' in df.columns:
            df = df.drop(columns=['AgeGroup'])

        print(f"After encoding: {df.shape[1]} features")
        return df

    def fit_transform(self, X_train, y_train):
        X_train = self.engineer_features(X_train)
        X_train = self.encode(X_train)

        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        self.feature_names = X_train.columns.tolist()
        self.numeric_cols = numeric_cols

        X_train[numeric_cols] = self.scaler.fit_transform(X_train[numeric_cols])

        print(f"\nClass distribution before SMOTE: {pd.Series(y_train).value_counts().to_dict()}")
        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        print(f"Class distribution after SMOTE:  {pd.Series(y_res).value_counts().to_dict()}")
        print(f"Training set size after SMOTE: {X_res.shape[0]}")

        return X_res, y_res

    def transform(self, X_test):
        X_test = self.engineer_features(X_test)
        X_test = self.encode(X_test)

        # Align columns with training set
        for col in self.feature_names:
            if col not in X_test.columns:
                X_test[col] = 0
        X_test = X_test[self.feature_names]

        X_test[self.numeric_cols] = self.scaler.transform(X_test[self.numeric_cols])
        return X_test


if __name__ == '__main__':
    from src.data_loader import DataLoader
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    loader = DataLoader()
    loader.load(os.path.join(base, 'data', 'WA_Fn-UseC_-HR-Employee-Attrition.csv'))
    loader.clean()
    loader.split()

    fe = FeatureEngineer()
    X_train, y_train = fe.fit_transform(loader.X_train, loader.y_train)
    X_test = fe.transform(loader.X_test)
    print(f"\nFinal shapes — X_train: {X_train.shape}, X_test: {X_test.shape}")
