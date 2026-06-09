# Edutech Solution Data Science Internship - Task 2

## Task

Task 2 ka topic hai **Data Cleaning & Preprocessing**. PDF ke according Titanic Dataset use karke ye steps complete karne the:

- Dataset Pandas se load karna
- Missing values handle karna
- Duplicate records remove karna
- Data types consistent banana
- Numerical features normalize/scale karna
- Outliers identify aur handle karna
- Final clean dataset CSV format mein export karna

## Dataset

Maine Titanic-style dataset use kiya hai:

```text
data/titanic_raw.csv
```

Dataset mein passenger-level information hai:

- passenger survival status
- passenger class
- gender
- age
- family count columns
- ticket fare
- cabin
- embarked port

Raw dataset mein intentionally real-world cleaning issues rakhe gaye hain:

- missing `age`
- missing `fare`
- missing `cabin`
- missing/blank `embarked`
- duplicate passenger row
- age and fare outliers
- inconsistent categorical formatting

## Files

```text
README.md
preprocess_titanic.py
requirements.txt
data/titanic_raw.csv
outputs/titanic_cleaned.csv
outputs/task2_cleaning_report.txt
```

## How I Completed The Task

### 1. Loaded Dataset

```python
df = pd.read_csv("data/titanic_raw.csv")
```

This loads the raw Titanic dataset into a Pandas DataFrame.

### 2. Checked Missing Values

```python
df.isnull().sum()
```

Missing values were found in:

- `age`
- `fare`
- `cabin`
- `embarked`

### 3. Removed Duplicate Records

```python
df = df.drop_duplicates()
```

One duplicate row was removed from the raw dataset.

### 4. Converted Data Types

The following columns were converted to numeric types:

```python
age
fare
survived
pclass
sibsp
parch
```

This step is important because machine learning models and numerical preprocessing require consistent numeric data.

### 5. Handled Missing Values

I used different strategies based on column type:

| Column | Type | Method Used |
|---|---|---|
| age | Numerical | Filled with median |
| fare | Numerical | Filled with median |
| embarked | Categorical | Filled with mode |
| cabin | Categorical | Filled with `Unknown` |

Median was used for numerical columns because it is less affected by outliers than mean.

Mode was used for `embarked` because it is a categorical column.

### 6. Standardized Categorical Values

```python
df["sex"] = df["sex"].str.strip().str.lower()
df["embarked"] = df["embarked"].str.strip().str.upper()
```

This makes values consistent. For example, `" male "`, `"Male"`, and `"male"` should be treated as the same value.

### 7. Encoded Categorical Columns

```python
sex_encoded: male = 0, female = 1
embarked_encoded: C = 0, Q = 1, S = 2
```

Encoding converts categorical data into numeric form so it can be used in machine learning models.

### 8. Identified And Handled Outliers

Outliers were handled using the IQR method:

```python
Q1 = df[column].quantile(0.25)
Q3 = df[column].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
```

Values below lower bound or above upper bound were capped instead of deleted. Capping keeps the row but reduces extreme impact.

Outlier handling was applied on:

- `age`
- `fare`

### 9. Scaled Numerical Features

Min-Max scaling was applied after outlier capping:

```python
scaled_value = (value - min_value) / (max_value - min_value)
```

Created scaled columns:

- `age_scaled`
- `fare_scaled`

Scaling converts numerical values into a common range from `0` to `1`.

### 10. Exported Clean Dataset

```python
cleaned_df.to_csv("outputs/titanic_cleaned.csv", index=False)
```

Final cleaned dataset:

```text
outputs/titanic_cleaned.csv
```

## Final Output

The script generates:

```text
outputs/titanic_cleaned.csv
outputs/task2_cleaning_report.txt
```

The cleaned dataset has:

- no duplicate rows
- no missing values in selected cleaned columns
- encoded categorical columns
- capped outliers
- scaled numerical features

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run preprocessing:

```bash
python preprocess_titanic.py
```

## Interview Questions And Answers

### 1. What is data cleaning and why is it important?

Data cleaning is the process of fixing or removing incorrect, incomplete, duplicate, inconsistent, or irrelevant data from a dataset.

It is important because raw real-world data usually contains problems such as missing values, duplicates, wrong data types, spelling inconsistencies, and outliers. If these problems are not handled, analysis and machine learning models can give wrong or biased results.

Example: If `age` has missing values and we train a model without handling them, many algorithms may fail or learn incorrect patterns.

### 2. How do you handle missing values in a real-world dataset?

First, check missing values:

```python
df.isnull().sum()
```

Then choose the method based on column type and business meaning:

- Numerical column: fill with mean or median
- Categorical column: fill with mode or `"Unknown"`
- Date/time column: fill based on nearby dates or business logic
- Row removal: if only very few rows are missing and dataset is large
- Column removal: if a column has too many missing values and is not useful

In this task:

- `age` was filled with median
- `fare` was filled with median
- `embarked` was filled with mode
- `cabin` was filled with `"Unknown"`

### 3. What are outliers and how do they affect model performance?

Outliers are values that are very different from most other values in the dataset.

Example: If most passenger ages are between 2 and 60 but one age is 120, that value is an outlier.

Outliers can affect model performance because:

- they can shift mean and standard deviation
- they can distort scaling
- they can make regression models learn wrong patterns
- they can reduce model accuracy

Common ways to handle outliers:

- remove outlier rows
- cap values using IQR method
- apply log transformation
- use robust scaling
- investigate whether the value is a real case or data-entry error

In this task, I used IQR capping because it keeps the passenger row but reduces the extreme effect.

## Submission Notes

Create a new GitHub repository for Task 2 and upload:

- `README.md`
- `preprocess_titanic.py`
- `requirements.txt`
- `data/titanic_raw.csv`
- `outputs/titanic_cleaned.csv`
- `outputs/task2_cleaning_report.txt`

Then paste the GitHub repository link in the given Google Form.
