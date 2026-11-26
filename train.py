import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

np.random.seed(42)

n = 500

age = np.random.randint(18, 65, n)
salary = np.random.randint(20000, 120000, n)
city = np.random.choice(
    ["Delhi", "Mumbai", "Bangalore"],
    n
)

# Generate synthetic purchase outcomes
score = (
    0.06 * (age - 35)
    + 0.00004 * (salary - 60000)
)

probability = 1 / (1 + np.exp(-score))

purchased = np.random.binomial(1, probability)

df = pd.DataFrame({
    "age": age,
    "salary": salary,
    "city": city,
    "purchased": purchased
})

# Introduce missing values
df.loc[10:20, "age"] = np.nan
df.loc[30:40, "salary"] = np.nan
df.loc[50:55, "city"] = None

# Separate features and target
X = df.drop("purchased", axis=1)
y = df["purchased"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Numerical preprocessing
numeric_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

# Categorical preprocessing
categorical_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )
)

# Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, ["age", "salary"]),
        ("cat", categorical_pipeline, ["city"])
    ]
)

# Fit on training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Apply learned transformations to test data
X_test_processed = preprocessor.transform(X_test)

# Complete ML pipeline
model = make_pipeline(
    preprocessor,
    LogisticRegression(max_iter=1000)
)

# Train using original training features
model.fit(X_train, y_train)

# Predict using original testing features
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

new_customers = pd.DataFrame({
    "age": [25, 40, 55],
    "salary": [30000, 75000, 100000],
    "city": ["Delhi", "Mumbai", "Chennai"]
})

predictions = model.predict(new_customers)
probabilities = model.predict_proba(new_customers)[:, 1]

results = new_customers.copy()
results["prediction"] = predictions
results["purchase_probability"] = probabilities.round(3)

print("\nNew Customer Predictions:")
print(results.to_string(index=False))

# Save the complete trained pipeline
joblib.dump(model, "customer_purchase_model.joblib")

print("\nModel saved successfully!")