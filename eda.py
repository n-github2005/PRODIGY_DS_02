# %% Titanic: data cleaning and EDA
import os
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
for d in ('outputs/charts','outputs/tables'): os.makedirs(d, exist_ok=True)
sns.set_theme(style='whitegrid')
train, test = pd.read_csv('data/train.csv'), pd.read_csv('data/test.csv')
def table(df, name):
    df.to_csv(f'outputs/tables/{name}.csv'); print(f'\n--- {name} ---\n{df}')
def chart(name, title):
    plt.title(title); plt.tight_layout(); plt.savefig(f'outputs/charts/{name}.png', dpi=130); plt.show(); plt.close()

# %% Inspect the raw data
print(train.shape, test.shape, 'duplicates:', train.duplicated().sum())
table(pd.DataFrame({'train':train.isna().sum(),'test':test.isna().sum()}).fillna(0).astype(int), '01_missing_before')
table(train.describe().round(2), '02_summary_statistics')

# %% Clean (fill values are learned from train only)
def add_title(df):
    t = df.Name.str.extract(r',\s*([^.]+)\.')[0].replace({'Mlle':'Miss','Ms':'Miss','Mme':'Mrs'})
    df['Title'] = t.where(t.isin(['Mr','Mrs','Miss','Master']), 'Rare')
for df in (train, test): add_title(df)
age_group = train.groupby(['Title','Pclass']).Age.median()
fare_class = train.groupby('Pclass').Fare.median()
port = train.Embarked.mode()[0]

def clean(df):
    df = df.copy()
    keys = pd.MultiIndex.from_frame(df[['Title','Pclass']])
    df['Age'] = df.Age.fillna(pd.Series(age_group.reindex(keys).values, index=df.index)).fillna(train.Age.median())
    df['Fare'] = df.Fare.fillna(df.Pclass.map(fare_class))
    df['Embarked'] = df.Embarked.fillna(port)
    df['HasCabin'] = df.Cabin.notna().astype(int)
    df['Deck'] = df.Cabin.str[0].fillna('Unknown')
    df['FamilySize'] = df.SibSp + df.Parch + 1
    df['AgeGroup'] = pd.cut(df.Age, [0,12,18,35,60,120], labels=['Child','Teen','Young adult','Adult','Senior'])
    return df.drop(columns='Cabin')
train, test = clean(train), clean(test)
train.to_csv('outputs/train_cleaned.csv', index=False); test.to_csv('outputs/test_cleaned.csv', index=False)
table(pd.DataFrame({'train':train.isna().sum(),'test':test.isna().sum()}).fillna(0).astype(int), '03_missing_after')

# %% Survival by group
for i, col in enumerate(['Sex','Pclass','Embarked','AgeGroup','FamilySize','Title','HasCabin'], 4):
    g = train.groupby(col, observed=True).Survived.agg(passengers='count', survival_pct='mean')
    g.survival_pct = (g.survival_pct*100).round(1)
    table(g, f'{i:02d}_survival_by_{col}')
    plt.figure(figsize=(7,4))
    ax = sns.barplot(x=g.index.astype(str), y=g.survival_pct, color='#4472c4'); ax.bar_label(ax.containers[0], fmt='%.1f%%')
    plt.ylabel('Survival (%)'); plt.xlabel(col); plt.ylim(0,100)
    chart(f'{i:02d}_survival_by_{col}', f'Survival rate by {col}')

# %% Distributions and relationships
plt.figure(figsize=(5,4)); sns.countplot(data=train, x='Survived'); chart('11_survival_count','0 = died, 1 = survived')
plt.figure(figsize=(7,4)); sns.histplot(data=train, x='Age', hue='Survived', bins=30, multiple='stack'); chart('12_age_distribution','Age by survival (after filling)')
plt.figure(figsize=(7,4)); sns.boxplot(data=train, x='Pclass', y='Fare'); plt.yscale('symlog'); chart('13_fare_by_class','Fare by class (log scale)')
both = (train.pivot_table(index='Pclass', columns='Sex', values='Survived')*100).round(1)
table(both, '14_survival_class_and_sex')
plt.figure(figsize=(6,4)); sns.heatmap(both, annot=True, fmt='.1f', cmap='Blues'); chart('14_class_and_sex','Survival % by class and sex')
corr = train.assign(Female=(train.Sex=='female').astype(int))[['Survived','Female','Pclass','Age','Fare','SibSp','Parch','FamilySize','HasCabin']].corr().round(2)
table(corr, '15_correlation')
plt.figure(figsize=(9,7)); sns.heatmap(corr, annot=True, cmap='coolwarm', center=0); chart('15_correlation','Correlation matrix')
