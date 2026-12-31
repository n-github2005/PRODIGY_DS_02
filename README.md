# Task 02: Data Cleaning and EDA (Titanic)

Dataset: Prodigy-InfoTech/data-science-datasets, Task 2.

## Run
    pip install pandas numpy matplotlib seaborn
    python eda.py
Or open Titanic_EDA.ipynb.

## Cleaning
- Age (177 train, 86 test missing): median by title and class, learned from train.
- Embarked (2 train): most common port.
- Fare (1 test): median of its class.
- Cabin (mostly missing): replaced by HasCabin and Deck.
- Added Title, FamilySize, AgeGroup. No duplicate rows in train.

## Findings (train data, 891 passengers, 38% survived)
- Sex: women 74.2% survived, men 18.9%.
- Class: 1st 63.0%, 2nd 47.3%, 3rd 24.2%.
- Class and sex: from 96.8% (1st class women) to 13.5% (3rd class men).
- Age group: children 57.5%, seniors 22.7% (only 22 seniors).
- Family size: 2 to 4 did better than solo travellers (30.4%) or most large families.
- Port: Cherbourg highest at 55.4%.
- A recorded cabin goes with higher survival (66.7% vs 30.0%), but it is tied closely to class.

These are associations, not proof of cause. test.csv has no Survived column, so it is cleaned only.

## Folders
- outputs/: cleaned CSVs
- outputs/charts/: one PNG per chart
- outputs/tables/: one CSV per result
