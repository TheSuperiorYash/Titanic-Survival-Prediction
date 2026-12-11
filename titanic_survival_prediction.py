"""
Titanic Survival Prediction using Random Forest

Expects train.csv and test.csv (from the Kaggle Titanic dataset)
in the same folder as this script. Writes resultfile.csv.
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
plt.style.use("fivethirtyeight")


def load_data():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    print("Train shape:", train.shape)
    train.info()
    print(train.isnull().sum())
    return train, test


def visualize(train):
    # Survivors vs. dead
    f, ax = plt.subplots(1, 2, figsize=(12, 4))
    train["Survived"].value_counts().plot.pie(
        explode=[0, 0.1], autopct="%1.1f%%", ax=ax[0], shadow=False
    )
    ax[0].set_title("Survivors (1) and the dead (0)")
    ax[0].set_ylabel("")
    sns.countplot(x="Survived", data=train, ax=ax[1])
    ax[1].set_ylabel("Quantity")
    ax[1].set_title("Survivors (1) and the dead (0)")
    plt.show()

    # Survival by sex
    f, ax = plt.subplots(1, 2, figsize=(12, 4))
    train[["Sex", "Survived"]].groupby(["Sex"]).mean().plot.bar(ax=ax[0])
    ax[0].set_title("Survivors by sex")
    sns.countplot(x="Sex", hue="Survived", data=train, ax=ax[1])
    ax[1].set_ylabel("Quantity")
    ax[1].set_title("Survived (1) and deceased (0): men and women")
    plt.show()


def engineer_features(train, test):
    # Drop low-value columns
    train = train.drop(["Cabin", "Ticket"], axis=1)
    test = test.drop(["Cabin", "Ticket"], axis=1)

    # Missing Embarked -> most common port 'S'
    train = train.fillna({"Embarked": "S"})

    # Age groups
    train["Age"] = train["Age"].fillna(-0.5)
    test["Age"] = test["Age"].fillna(-0.5)
    bins = [-1, 0, 5, 12, 18, 24, 35, 60, np.inf]
    labels = ["Unknown", "Baby", "Child", "Teenager",
              "Student", "Young Adult", "Adult", "Senior"]
    train["AgeGroup"] = pd.cut(train["Age"], bins, labels=labels)
    test["AgeGroup"] = pd.cut(test["Age"], bins, labels=labels)

    # Titles
    combine = [train, test]
    for ds in combine:
        ds["Title"] = ds.Name.str.extract(r" ([A-Za-z]+)\.", expand=False)
        ds["Title"] = ds["Title"].replace(
            ["Lady", "Capt", "Col", "Don", "Dr", "Major",
             "Rev", "Jonkheer", "Dona"], "Rare")
        ds["Title"] = ds["Title"].replace(["Countess", "Lady", "Sir"], "Royal")
        ds["Title"] = ds["Title"].replace("Mlle", "Miss")
        ds["Title"] = ds["Title"].replace("Ms", "Miss")
        ds["Title"] = ds["Title"].replace("Mme", "Mrs")

    title_mapping = {"Mr": 1, "Miss": 2, "Mrs": 3,
                     "Master": 4, "Royal": 5, "Rare": 6}
    for ds in combine:
        ds["Title"] = ds["Title"].map(title_mapping).fillna(0)

    # Fill unknown age groups using the title's typical group
    age_title_mapping = {0: "Young Adult", 1: "Young Adult", 2: "Student",
                         3: "Adult", 4: "Baby", 5: "Adult", 6: "Adult"}
    for ds in combine:
        ds["AgeGroup"] = ds["AgeGroup"].astype(object)
        unknown = ds["AgeGroup"] == "Unknown"
        ds.loc[unknown, "AgeGroup"] = ds.loc[unknown, "Title"].map(age_title_mapping)

    age_mapping = {"Baby": 1, "Child": 2, "Teenager": 3, "Student": 4,
                   "Young Adult": 5, "Adult": 6, "Senior": 7}
    train["AgeGroup"] = train["AgeGroup"].map(age_mapping)
    test["AgeGroup"] = test["AgeGroup"].map(age_mapping)

    train = train.drop(["Age", "Name"], axis=1)
    test = test.drop(["Age", "Name"], axis=1)

    # Encode Sex and Embarked
    sex_mapping = {"male": 0, "female": 1}
    train["Sex"] = train["Sex"].map(sex_mapping)
    test["Sex"] = test["Sex"].map(sex_mapping)

    embarked_mapping = {"S": 1, "C": 2, "Q": 3}
    train["Embarked"] = train["Embarked"].map(embarked_mapping)
    test["Embarked"] = test["Embarked"].map(embarked_mapping)

    # Missing test Fare -> mean fare of that Pclass in train
    for i in test.index[test["Fare"].isnull()]:
        pclass = test.loc[i, "Pclass"]
        test.loc[i, "Fare"] = round(
            train[train["Pclass"] == pclass]["Fare"].mean(), 4)

    # Fare bands
    train["FareBand"] = pd.qcut(train["Fare"], 4, labels=[1, 2, 3, 4])
    test["FareBand"] = pd.qcut(test["Fare"], 4, labels=[1, 2, 3, 4])
    train = train.drop(["Fare"], axis=1)
    test = test.drop(["Fare"], axis=1)

    return train, test


def train_model(train):
    predictors = train.drop(["Survived", "PassengerId"], axis=1)
    target = train["Survived"]
    x_train, x_val, y_train, y_val = train_test_split(
        predictors, target, test_size=0.2, random_state=0)

    model = RandomForestClassifier()
    model.fit(x_train, y_train)
    y_pred = model.predict(x_val)
    acc = round(accuracy_score(y_val, y_pred) * 100, 2)
    print(f"Validation accuracy: {acc}%")
    return model


def predict_and_save(model, test, path="resultfile.csv"):
    ids = test["PassengerId"]
    predictions = model.predict(test.drop("PassengerId", axis=1))
    output = pd.DataFrame({"PassengerId": ids, "Survived": predictions})
    output.to_csv(path, index=False)
    print(f"Saved predictions to {path}")


def main():
    train, test = load_data()
    visualize(train)
    train, test = engineer_features(train, test)
    model = train_model(train)
    predict_and_save(model, test)


if __name__ == "__main__":
    main()
