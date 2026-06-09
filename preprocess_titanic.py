from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "titanic_raw.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
CLEAN_DATA_PATH = OUTPUT_DIR / "titanic_cleaned.csv"
REPORT_PATH = OUTPUT_DIR / "task2_cleaning_report.txt"


def cap_outliers_iqr(series: pd.Series) -> tuple[pd.Series, float, float, int]:
    """Cap numerical outliers using the IQR rule."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outlier_count = ((series < lower_bound) | (series > upper_bound)).sum()
    capped = series.clip(lower=lower_bound, upper=upper_bound)
    return capped, lower_bound, upper_bound, int(outlier_count)


def min_max_scale(series: pd.Series) -> pd.Series:
    minimum = series.min()
    maximum = series.max()
    if maximum == minimum:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - minimum) / (maximum - minimum)


def main() -> None:
    df = pd.read_csv(RAW_DATA_PATH)
    original_shape = df.shape

    df["embarked"] = df["embarked"].replace(r"^\s*$", np.nan, regex=True)
    missing_before = df.isnull().sum()
    duplicate_count = int(df.duplicated().sum())

    df = df.drop_duplicates().copy()

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["fare"] = pd.to_numeric(df["fare"], errors="coerce")
    df["survived"] = pd.to_numeric(df["survived"], errors="coerce").astype("Int64")
    df["pclass"] = pd.to_numeric(df["pclass"], errors="coerce").astype("Int64")
    df["sibsp"] = pd.to_numeric(df["sibsp"], errors="coerce").astype("Int64")
    df["parch"] = pd.to_numeric(df["parch"], errors="coerce").astype("Int64")

    age_median = df["age"].median()
    fare_median = df["fare"].median()
    embarked_mode = df["embarked"].mode(dropna=True)[0]

    df["age"] = df["age"].fillna(age_median)
    df["fare"] = df["fare"].fillna(fare_median)
    df["embarked"] = df["embarked"].fillna(embarked_mode)
    df["cabin"] = df["cabin"].fillna("Unknown")

    df["sex"] = df["sex"].str.strip().str.lower()
    df["embarked"] = df["embarked"].str.strip().str.upper()
    df["cabin"] = df["cabin"].str.strip()

    df["sex_encoded"] = df["sex"].map({"male": 0, "female": 1}).astype("Int64")
    df["embarked_encoded"] = df["embarked"].map({"C": 0, "Q": 1, "S": 2}).astype("Int64")

    df["age_capped"], age_lower, age_upper, age_outliers = cap_outliers_iqr(df["age"])
    df["fare_capped"], fare_lower, fare_upper, fare_outliers = cap_outliers_iqr(df["fare"])

    df["age_scaled"] = min_max_scale(df["age_capped"]).round(4)
    df["fare_scaled"] = min_max_scale(df["fare_capped"]).round(4)

    selected_columns = [
        "passenger_id",
        "survived",
        "pclass",
        "sex",
        "sex_encoded",
        "age",
        "age_capped",
        "age_scaled",
        "sibsp",
        "parch",
        "fare",
        "fare_capped",
        "fare_scaled",
        "cabin",
        "embarked",
        "embarked_encoded",
    ]
    cleaned_df = df[selected_columns].copy()
    cleaned_shape = cleaned_df.shape
    missing_after = cleaned_df.isnull().sum()

    OUTPUT_DIR.mkdir(exist_ok=True)
    cleaned_df.to_csv(CLEAN_DATA_PATH, index=False)

    lines = []
    lines.append("Edutech Solution Data Science Internship - Task 2")
    lines.append("=" * 58)
    lines.append("")
    lines.append("Task: Data Cleaning & Preprocessing using Titanic Dataset")
    lines.append("")
    lines.append("1. Dataset Shape")
    lines.append(f"Original shape: {original_shape[0]} rows x {original_shape[1]} columns")
    lines.append(f"Cleaned shape: {cleaned_shape[0]} rows x {cleaned_shape[1]} columns")
    lines.append("")
    lines.append("2. Missing Values Before Cleaning")
    lines.append(missing_before.to_string())
    lines.append("")
    lines.append("3. Duplicate Records")
    lines.append(f"Duplicate rows found and removed: {duplicate_count}")
    lines.append("")
    lines.append("4. Missing Value Treatment")
    lines.append(f"age: filled with median value {age_median:.2f}")
    lines.append(f"fare: filled with median value {fare_median:.2f}")
    lines.append(f"embarked: filled with mode value {embarked_mode}")
    lines.append("cabin: filled with 'Unknown'")
    lines.append("")
    lines.append("5. Data Type Conversion")
    lines.append("Converted age and fare to numeric.")
    lines.append("Converted survived, pclass, sibsp, and parch to integer-like nullable types.")
    lines.append("Standardized sex to lowercase and embarked to uppercase.")
    lines.append("")
    lines.append("6. Encoding")
    lines.append("sex_encoded: male = 0, female = 1")
    lines.append("embarked_encoded: C = 0, Q = 1, S = 2")
    lines.append("")
    lines.append("7. Outlier Handling")
    lines.append(f"age IQR bounds: {age_lower:.2f} to {age_upper:.2f}; outliers capped: {age_outliers}")
    lines.append(f"fare IQR bounds: {fare_lower:.2f} to {fare_upper:.2f}; outliers capped: {fare_outliers}")
    lines.append("")
    lines.append("8. Scaling")
    lines.append("age_scaled and fare_scaled were created using Min-Max scaling after outlier capping.")
    lines.append("")
    lines.append("9. Missing Values After Cleaning")
    lines.append(missing_after.to_string())
    lines.append("")
    lines.append("10. Cleaned Dataset Columns")
    lines.append(", ".join(cleaned_df.columns))
    lines.append("")
    lines.append(f"Clean dataset saved to: {CLEAN_DATA_PATH}")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print("")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
