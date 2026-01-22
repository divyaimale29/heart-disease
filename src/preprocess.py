import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess(path):
    df = pd.read_csv(path)

    # Convert target to binary
    df['num'] = df['num'].apply(lambda x: 0 if x == 0 else 1)

    # Drop non-informative columns
    df.drop(columns=['id', 'dataset'], inplace=True, errors='ignore')

    # Separate numeric and categorical columns
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = df.select_dtypes(include=['object', 'bool']).columns

    # Handle missing values
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df[cat_cols] = df[cat_cols].fillna("Unknown")

    # One-hot encoding
    X = pd.get_dummies(df.drop('num', axis=1), drop_first=True)
    y = df['num']

    # Replace infinite values if any
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, X.columns
