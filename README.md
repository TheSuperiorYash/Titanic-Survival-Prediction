# Titanic Survival Prediction

A machine learning project that predicts whether passengers aboard the
Titanic survived, using passenger attributes and a **Random Forest
Classifier** implemented with Python and scikit-learn.

> **Implementation note:** This README describes the uploaded
> `titanic_survival_prediction.py` script, which uses Random Forest. The
> accompanying academic report describes a separate Logistic Regression
> workflow and reports metrics for that model. Those Logistic Regression
> results are not attributed to this Random Forest script.

## Project Overview

The project uses the Kaggle Titanic dataset to perform binary
classification:

-   `0` --- Did not survive
-   `1` --- Survived

The script loads passenger data, explores survival patterns, engineers
features, trains a Random Forest model, evaluates it on a validation
split, and creates predictions for the unlabeled test dataset.

## Dataset

  File                        Rows Purpose
  ------------------------- ------ -------------------------------------------
  `train.csv`                  891 Passenger records with survival labels
  `test.csv`                   418 Passenger records without survival labels
  `gender_submission.csv`      418 Example Kaggle submission format

The dataset includes passenger class, name, sex, age, family
relationships aboard, ticket, fare, cabin and embarkation port. The
target column is `Survived` in the training data.

**Dataset source:** [Kaggle -- Titanic: Machine Learning from
Disaster](https://www.kaggle.com/c/titanic)

## Technologies

-   **Python** --- Project implementation
-   **Pandas** --- Data loading and manipulation
-   **NumPy** --- Numerical operations and feature engineering
-   **Matplotlib** --- Plotting
-   **Seaborn** --- Statistical visualizations
-   **Scikit-learn** --- Random Forest model, train-validation split and
    accuracy metric

## Workflow

1.  **Load data:** Read `train.csv` and `test.csv` using Pandas.
2.  **Inspect data:** Print the training dataset shape, data types and
    missing-value counts.
3.  **Visualize survival:** Plot the survival distribution and survival
    patterns by sex.
4.  **Feature engineering:**
    -   Drop `Cabin` and `Ticket`.
    -   Fill missing `Embarked` values in the training data with `S`.
    -   Group ages into categories.
    -   Extract passenger titles from names and map them into title
        categories.
    -   Infer missing age groups using title-based mappings.
    -   Encode `Sex` and `Embarked` as numeric values.
    -   Fill missing test fares using the mean fare for the passenger's
        class in the training data.
    -   Convert fares into quartile-based fare bands.
5.  **Train model:** Separate predictors and target, then split the
    labeled data into training and validation sets.
6.  **Evaluate:** Predict the validation labels and print accuracy.
7.  **Generate predictions:** Predict survival for the 418 rows in
    `test.csv`.
8.  **Export:** Save passenger IDs and predictions to `resultfile.csv`.

## Machine Learning Model

### Random Forest Classifier

The uploaded Python script uses
`sklearn.ensemble.RandomForestClassifier`.

Random Forest is an ensemble classification algorithm that combines
predictions from multiple decision trees. The script trains the
classifier using an 80:20 train-validation split with `random_state=0`.

The script prints the validation accuracy at runtime. The exact accuracy
depends on the executed code and environment, so no unverified score is
stated here.

## Visualizations

The script currently generates:

-   Survival distribution (pie chart and count plot)
-   Survival by sex (bar chart and count plot)

When running the script, the plots are displayed using Matplotlib. Save
the charts into an `assets/` folder and embed them using:

``` markdown
## Project Screenshots

### Survival Distribution
![Survival Distribution](assets/survival_distribution.png)

### Survival by Sex
![Survival by Sex](assets/survival_by_sex.png)
```

Replace the example image paths with the actual image filenames in your
repository.

## Installation and Execution

### 1. Clone the repository

``` bash
git clone https://github.com/TheSuperiorYash/Titanic-Survival-Prediction.git
cd Titanic-Survival-Prediction
```

### 2. Install dependencies

``` bash
pip install -r requirements.txt
```

### 3. Add the dataset files

Place `train.csv` and `test.csv` in the same directory as the Python
script.

`gender_submission.csv` is useful as a sample submission reference, but
the uploaded script does not read it.

### 4. Run the project

``` bash
python titanic_survival_prediction.py
```

### 5. Generated output

The script creates `resultfile.csv`, containing:

  Column          Description
  --------------- --------------------------------------------
  `PassengerId`   Passenger identifier from the test dataset
  `Survived`      Predicted class (`0` or `1`)

The generated file follows the basic Kaggle submission structure.

## Project Structure

``` text
Titanic-Survival-Prediction/
│
├── README.md
├── requirements.txt
├── titanic_survival_prediction.py
├── train.csv
├── test.csv
├── gender_submission.csv
├── ML_Project_Report_Titanic_Survival_Prediction1.pdf
├── assets/
│   ├── survival_distribution.png
│   └── survival_by_sex.png
└── resultfile.csv                 # generated when the script runs
```

The `assets/` images are optional. Add them after saving the plots or
capturing screenshots.

## Limitations and Possible Improvements

-   The uploaded script uses a single train-validation split;
    cross-validation could provide a more stable estimate.
-   The Random Forest is created with default hyperparameters; tuning
    could improve performance.
-   Additional feature engineering and systematic comparison with other
    classifiers could be explored.
-   The current script prints accuracy; precision, recall, F1-score and
    a confusion matrix could provide a more complete evaluation.
-   The test dataset has no ground-truth survival labels in the supplied
    files, so its true prediction accuracy cannot be calculated locally.

## Future Scope

-   Tune Random Forest hyperparameters using cross-validation.
-   Compare Logistic Regression, Decision Tree, k-Nearest Neighbors,
    Support Vector Machine and other classifiers.
-   Add ROC curves and AUC to model evaluation.
-   Improve feature engineering using family size, cabin deck and ticket
    groups.
-   Build a small web interface for interactive passenger survival
    predictions.

## References

-   [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)
-   [Scikit-learn Documentation](https://scikit-learn.org/stable/)
-   [Pandas Documentation](https://pandas.pydata.org/docs/)
-   [NumPy Documentation](https://numpy.org/doc/)
-   [Matplotlib Documentation](https://matplotlib.org/stable/)
-   [Seaborn Documentation](https://seaborn.pydata.org/)

------------------------------------------------------------------------

**Project:** Titanic Survival Prediction\
**Language:** Python\
**Model in uploaded script:** Random Forest Classifier\
**Task:** Supervised Binary Classification
