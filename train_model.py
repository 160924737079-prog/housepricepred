# ==========================================================
# Advanced House Price Prediction
# Machine Learning Model Training
# ==========================================================

import os
from pathlib import Path

import pandas as pd
import numpy as np

import joblib

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor
)

from sklearn.linear_model import (
    Ridge
)


# ==========================================================
# Paths
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent


DATASET_PATH = BASE_DIR / "house_price_dataset.csv"

MODEL_PATH = BASE_DIR / "house_price_model.pkl"

SCALER_PATH = BASE_DIR / "scaler.pkl"



# ==========================================================
# Load Dataset
# ==========================================================


print("\nLoading Dataset...")


df = pd.read_csv(DATASET_PATH)


print("\nDataset Shape:")
print(df.shape)


print("\nColumns:")
print(df.columns.tolist())



# ==========================================================
# Target Column Detection
# ==========================================================

target_candidates = [

    "price",
    "house_price",
    "property_price",
    "selling_price",
    "sale_price"

]


target_column = None


for col in target_candidates:

    if col in df.columns:

        target_column = col

        break



if target_column is None:

    raise Exception(
        """
Target column not found.

Expected one of:
price
house_price
property_price
selling_price
sale_price

Rename your target column.
"""
    )


print(
    "\nTarget Column:",
    target_column
)



# ==========================================================
# Split Features / Target
# ==========================================================


X = df.drop(
    target_column,
    axis=1
)


y = df[target_column]



# ==========================================================
# Remove ID Columns
# ==========================================================


remove_columns = [

    "id",
    "ID",
    "property_id",
    "serial_no"

]


for col in remove_columns:

    if col in X.columns:

        X.drop(
            col,
            axis=1,
            inplace=True
        )



# ==========================================================
# Detect Column Types
# ==========================================================


numeric_features = X.select_dtypes(
    include=[
        "int64",
        "float64"
    ]
).columns.tolist()



categorical_features = X.select_dtypes(
    include=[
        "object"
    ]
).columns.tolist()



print(
    "\nNumerical Features:",
    len(numeric_features)
)


print(
    "Categorical Features:",
    len(categorical_features)
)



# ==========================================================
# Preprocessing
# ==========================================================


numeric_pipeline = Pipeline(

    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),

        (
            "scaler",
            StandardScaler()
        )

    ]

)



categorical_pipeline = Pipeline(

    steps=[

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )

    ]

)



preprocessor = ColumnTransformer(

    transformers=[

        (
            "num",
            numeric_pipeline,
            numeric_features
        ),


        (
            "cat",
            categorical_pipeline,
            categorical_features
        )

    ]

)



# ==========================================================
# Train Test Split
# ==========================================================


X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42

)



print("\nTraining Samples:",len(X_train))

print(
    "Testing Samples:",
    len(X_test)
)



# ==========================================================
# Models
# ==========================================================


models = {


"Random Forest":

RandomForestRegressor(

    n_estimators=300,

    max_depth=25,

    random_state=42,

    n_jobs=-1

),



"Extra Trees":

ExtraTreesRegressor(

    n_estimators=300,

    random_state=42,

    n_jobs=-1

),



"Gradient Boosting":

GradientBoostingRegressor(

    n_estimators=250,

    learning_rate=0.05,

    max_depth=5,

    random_state=42

),



"Ridge":

Ridge(

    alpha=1.0

)


}



# ==========================================================
# Training
# ==========================================================


results = {}

best_model = None

best_score = -999



for name, model in models.items():


    print(
        "\nTraining:",
        name
    )


    pipeline = Pipeline(

        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "model",
                model
            )

        ]

    )


    pipeline.fit(

        X_train,

        y_train

    )



    predictions = pipeline.predict(

        X_test

    )


    r2 = r2_score(

        y_test,

        predictions

    )


    mae = mean_absolute_error(

        y_test,

        predictions

    )


    rmse = np.sqrt(

        mean_squared_error(

            y_test,

            predictions

        )

    )



    results[name] = r2



    print(
        "R2 Score:",
        round(r2,4)
    )

    print(
        "MAE:",
        round(mae,2)
    )


    print(
        "RMSE:",
        round(rmse,2)
    )



    if r2 > best_score:

        best_score = r2

        best_model = pipeline



# ==========================================================
# Save Model
# ==========================================================


joblib.dump(

    best_model,

    MODEL_PATH

)



print(
    "\nBest Model Saved:"
)

print(
    MODEL_PATH
)



# ==========================================================
# Save Scaler
# ==========================================================


joblib.dump(

    StandardScaler(),

    SCALER_PATH

)



print(
    "\nScaler Saved:"
)

print(
    SCALER_PATH
)



# ==========================================================
# Final Report
# ==========================================================


print(
    "\n=============================="
)

print(
    "TRAINING COMPLETED"
)

print(
    "=============================="
)


print(
    "\nModel Performance:"
)


for model, score in results.items():

    print(
        model,
        ":",
        round(score,4)
    )


print(
    "\nBest R2 Score:",
    round(best_score,4)
)
