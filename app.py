from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# Load dataset
df = pd.read_csv("C:/Users/Hp/Downloads/archive (2)/house.csv")

# Fill missing numerical values
df.fillna(df.median(numeric_only=True), inplace=True)

# Encode categorical columns
categorical_cols = ['number of floors', 'waterfront present', 'condition of the house',
                    'grade of the house', 'Number of schools nearby', 'Distance from the airport']

label = LabelEncoder()
for col in categorical_cols:
    df[col] = label.fit_transform(df[col].astype(str))

# Features and target
X = df.drop('Price', axis=1)
y = df['Price']

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Mapping dictionaries for categorical fields
distance_map = {"0-5 km": 0, "5-10 km": 1, "10-20 km": 2, "20+ km": 3}
waterfront_map = {"Yes": 1, "No": 0}
condition_map = {str(i): i for i in range(6)}  # Assuming 0-5
grade_map = {str(i): i for i in range(1, 14)}
schools_map = {str(i): i for i in range(11)}  # 0-10+
floors_map = {str(i): i for i in range(1, 6)}  # Example 1-5 floors

@app.route("/", methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        input_data = []

        for col in X.columns:
            val = request.form.get(col)

            if col == "Distance from the airport":
                val = distance_map.get(val, 0)
            elif col == "waterfront present":
                val = waterfront_map.get(val, 0)
            elif col == "condition of the house":
                val = condition_map.get(val, 0)
            elif col == "grade of the house":
                val = grade_map.get(val, 1)
            elif col == "Number of schools nearby":
                val = schools_map.get(val, 0)
            elif col == "number of floors":
                val = floors_map.get(val, 1)
            else:
                val = float(val) if val else 0

            input_data.append(val)

        input_array = np.array([input_data])
        prediction = rf.predict(input_array)[0]
        return render_template("result.html", prediction=round(prediction, 2))

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# Load dataset (replace file name if different)
df = pd.read_csv("C:/Users/Hp/Downloads/archive (2)/house.csv")

# Look at first 5 rows
print(df.head())

# Check shape
print("Dataset shape:", df.shape)

# Check column names
print("Columns:", df.columns)
# Check missing values
print(df.isnull().sum())

# Fill missing numerical values with median
df.fillna(df.median(numeric_only=True), inplace=True)

# Encode categorical columns
label = LabelEncoder()
df['number of floors'] = label.fit_transform(df['number of floors'])
df['Built Year'] = label.fit_transform(df['Built Year'])
# Suppose 'Price' is target column
X = df.drop('Price', axis=1)
y = df['Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
print("Linear Regression R²:", r2_score(y_test, y_pred))
print("Random Forest R²:", r2_score(y_test, y_pred_rf))

print("MAE:", mean_absolute_error(y_test, y_pred_rf))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_rf)))
plt.scatter(y_test, y_pred_rf)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()
