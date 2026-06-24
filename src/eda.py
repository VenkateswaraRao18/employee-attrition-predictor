import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'outputs', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)


class EDAAnalyzer:
    def __init__(self, df):
        self.df = df.copy()

    def _save(self, name):
        path = os.path.join(FIGURES_DIR, name)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}")

    def plot_attrition_distribution(self):
        counts = self.df['Attrition'].value_counts()
        labels = ['No (0)', 'Yes (1)']
        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(labels, [counts.get(0, 0), counts.get(1, 0)], color=['#4C72B0', '#DD8452'])
        total = len(self.df)
        for bar, count in zip(bars, [counts.get(0, 0), counts.get(1, 0)]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                    f'{count}\n({count/total*100:.1f}%)', ha='center', fontsize=11)
        ax.set_title('Employee Attrition Distribution', fontsize=14)
        ax.set_ylabel('Count')
        ax.set_ylim(0, max(counts) * 1.2)
        self._save('attrition_distribution.png')

    def plot_attrition_by_department(self):
        dept_churn = self.df.groupby('Department')['Attrition'].mean().sort_values(ascending=False) * 100
        fig, ax = plt.subplots(figsize=(8, 5))
        dept_churn.plot(kind='bar', ax=ax, color=['#DD8452', '#4C72B0', '#55A868'])
        ax.set_title('Attrition Rate by Department', fontsize=14)
        ax.set_ylabel('Attrition Rate (%)')
        ax.set_xlabel('')
        plt.xticks(rotation=30, ha='right')
        for i, v in enumerate(dept_churn):
            ax.text(i, v + 0.3, f'{v:.1f}%', ha='center', fontsize=10)
        self._save('attrition_by_department.png')

    def plot_attrition_by_jobrole(self):
        role_churn = self.df.groupby('JobRole')['Attrition'].mean().sort_values() * 100
        fig, ax = plt.subplots(figsize=(9, 6))
        role_churn.plot(kind='barh', ax=ax, color='#4C72B0')
        ax.set_title('Attrition Rate by Job Role', fontsize=14)
        ax.set_xlabel('Attrition Rate (%)')
        for i, v in enumerate(role_churn):
            ax.text(v + 0.2, i, f'{v:.1f}%', va='center', fontsize=9)
        self._save('attrition_by_jobrole.png')

    def plot_correlation_heatmap(self):
        num_df = self.df.select_dtypes(include=[np.number])
        corr = num_df.corr()
        fig, ax = plt.subplots(figsize=(14, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap='RdBu_r', center=0, annot=False,
                    linewidths=0.3, ax=ax, vmin=-1, vmax=1)
        ax.set_title('Numeric Feature Correlations', fontsize=14)
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(fontsize=8)
        self._save('numeric_correlation_heatmap.png')

        attrition_corr = corr['Attrition'].drop('Attrition').abs().sort_values(ascending=False)
        print("\nTop 5 correlations with Attrition:")
        print(attrition_corr.head(5).to_string())
        return attrition_corr.head(3).index.tolist()

    def plot_age_income_scatter(self):
        fig, ax = plt.subplots(figsize=(9, 6))
        colors = {0: '#4C72B0', 1: '#DD8452'}
        for val, label in [(0, 'No Attrition'), (1, 'Attrition')]:
            subset = self.df[self.df['Attrition'] == val]
            ax.scatter(subset['Age'], subset['MonthlyIncome'], c=colors[val],
                       label=label, alpha=0.5, s=30)
        ax.axvline(self.df['Age'].median(), color='gray', linestyle='--', linewidth=1, label='Median Age')
        ax.axhline(self.df['MonthlyIncome'].median(), color='black', linestyle='--', linewidth=1, label='Median Income')
        ax.set_xlabel('Age')
        ax.set_ylabel('Monthly Income ($)')
        ax.set_title('Monthly Income vs Age by Attrition', fontsize=14)
        ax.legend()
        self._save('age_income_scatter.png')

    def plot_overtime_attrition(self):
        ot_churn = self.df.groupby('OverTime')['Attrition'].mean() * 100
        fig, ax = plt.subplots(figsize=(6, 5))
        bars = ax.bar(ot_churn.index, ot_churn.values, color=['#4C72B0', '#DD8452'])
        ax.set_title('Attrition Rate by OverTime Status', fontsize=14)
        ax.set_ylabel('Attrition Rate (%)')
        ax.set_xlabel('OverTime')
        for bar, v in zip(bars, ot_churn.values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f'{v:.1f}%', ha='center', fontsize=11)
        self._save('overtime_attrition.png')

        print(f"\nAttrition rate — OverTime Yes: {ot_churn.get('Yes', ot_churn.iloc[-1]):.1f}%")
        print(f"Attrition rate — OverTime No:  {ot_churn.get('No', ot_churn.iloc[0]):.1f}%")
        return ot_churn

    def plot_satisfaction_boxplot(self):
        sat_cols = ['JobSatisfaction', 'EnvironmentSatisfaction', 'RelationshipSatisfaction']
        melted = self.df[sat_cols + ['Attrition']].melt(id_vars='Attrition', var_name='Metric', value_name='Score')
        melted['Attrition'] = melted['Attrition'].map({0: 'No', 1: 'Yes'})
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=melted, x='Metric', y='Score', hue='Attrition',
                    palette={'No': '#4C72B0', 'Yes': '#DD8452'}, ax=ax)
        ax.set_title('Satisfaction Scores by Attrition', fontsize=14)
        ax.set_xlabel('')
        plt.xticks(rotation=15)
        self._save('satisfaction_boxplot.png')

    def print_key_findings(self):
        print("\n=== KEY EDA FINDINGS ===")

        dept_churn = self.df.groupby('Department')['Attrition'].mean() * 100
        print(f"\nDepartment with highest attrition: {dept_churn.idxmax()} ({dept_churn.max():.1f}%)")

        ot = self.df.groupby('OverTime')['Attrition'].mean() * 100
        for k, v in ot.items():
            print(f"OverTime={k}: {v:.1f}% attrition")

        self.df['AgeGroup'] = pd.cut(self.df['Age'], bins=[0, 30, 40, 50, 100],
                                      labels=['<30', '30-40', '40-50', '>50'])
        age_churn = self.df.groupby('AgeGroup', observed=True)['Attrition'].mean() * 100
        print(f"\nAttrition by age group:\n{age_churn.to_string()}")
        print(f"Age group with highest attrition: {age_churn.idxmax()} ({age_churn.max():.1f}%)")

    def run_all(self):
        print("Running EDA...")
        self.plot_attrition_distribution()
        self.plot_attrition_by_department()
        self.plot_attrition_by_jobrole()
        top3 = self.plot_correlation_heatmap()
        self.plot_age_income_scatter()
        self.plot_overtime_attrition()
        self.plot_satisfaction_boxplot()
        self.print_key_findings()
        print("\nAll 7 EDA plots saved.")
        return top3


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_loader import DataLoader

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    loader = DataLoader()
    loader.load(os.path.join(base, 'data', 'WA_Fn-UseC_-HR-Employee-Attrition.csv'))
    loader.clean()

    eda = EDAAnalyzer(loader.df)
    eda.run_all()
