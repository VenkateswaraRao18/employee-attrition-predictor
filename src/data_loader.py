import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


class DataLoader:
    def __init__(self):
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load(self, filepath):
        self.df = pd.read_csv(filepath)
        print(f"Loaded dataset: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df

    def clean(self):
        zero_variance_cols = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
        self.df = self.df.drop(columns=zero_variance_cols, errors='ignore')

        self.df['Attrition'] = self.df['Attrition'].map({'Yes': 1, 'No': 0})

        print(f"After dropping zero-variance columns: {self.df.shape[1]} columns")
        print(f"Attrition encoding: {self.df['Attrition'].value_counts().to_dict()}")
        return self.df

    def validate(self):
        print("\n=== Dataset Validation ===")
        print(f"Shape: {self.df.shape}")
        print(f"Missing values:\n{self.df.isnull().sum()[self.df.isnull().sum() > 0]}")
        print(f"Attrition rate: {self.df['Attrition'].mean() * 100:.2f}%")
        print(f"Dtypes:\n{self.df.dtypes.value_counts()}")
        return self.df

    def summarize(self):
        print("\n=== Dataset Summary ===")
        print(f"Total employees: {len(self.df)}")
        attrition_rate = self.df['Attrition'].mean() * 100
        print(f"Attrition rate: {attrition_rate:.2f}%")
        n_yes = self.df['Attrition'].sum()
        n_no = len(self.df) - n_yes
        print(f"Class imbalance ratio (No:Yes): {n_no/n_yes:.1f}:1")
        print(f"Missing values total: {self.df.isnull().sum().sum()}")
        print(f"\nContract type distribution:")
        if 'Department' in self.df.columns:
            print(self.df['Department'].value_counts())
        return {
            'total': len(self.df),
            'attrition_rate': attrition_rate,
            'imbalance_ratio': n_no / n_yes,
        }

    def split(self, test_size=0.2, random_state=42):
        feature_cols = [c for c in self.df.columns if c != 'Attrition']
        X = self.df[feature_cols]
        y = self.df['Attrition']

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        print(f"\nTrain set: {self.X_train.shape[0]} samples")
        print(f"Test set:  {self.X_test.shape[0]} samples")
        print(f"Train attrition rate: {self.y_train.mean()*100:.2f}%")
        print(f"Test attrition rate:  {self.y_test.mean()*100:.2f}%")
        return self.X_train, self.X_test, self.y_train, self.y_test


if __name__ == '__main__':
    import os
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    loader = DataLoader()
    loader.load(os.path.join(base, 'data', 'WA_Fn-UseC_-HR-Employee-Attrition.csv'))
    loader.clean()
    loader.validate()
    loader.summarize()
    loader.split()
