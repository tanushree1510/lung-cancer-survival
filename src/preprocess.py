import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_data(csv_path):
    df = pd.read_csv(csv_path)

    # Drop ID column if present
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Convert date columns to numeric (ordinal)
    for col in ["diagnosis_date", "end_treatment_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
            df[col] = df[col].apply(lambda x: x.toordinal() if pd.notnull(x) else 0)

    # Encode categorical columns
    encoders = {}
    for col in df.select_dtypes(include="object"):
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    # Split features and target
    X = df.drop("survived", axis=1)
    y = df["survived"]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, encoders
