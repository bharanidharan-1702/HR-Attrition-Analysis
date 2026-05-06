# =====================================
# HR ATTRITION ANALYSIS - FINAL VERSION
# =====================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.utils import resample

# ===============================
# LOAD DATA
# ===============================
print("🚀 Loading Dataset...")
df = pd.read_csv("HR_Employee_Attrition.csv")

# ===============================
# BASIC INFO
# ===============================
print("\n📊 Dataset Info:")
print(df.info())

print("\n📈 First 5 Rows:")
print(df.head())

print("\n❗ Missing Values:")
print(df.isnull().sum())

# ===============================
# EDA (ALL GRAPHS IN ONE WINDOW)
# ===============================

plt.figure(figsize=(15, 10))

# 1. Attrition Count
plt.subplot(2, 3, 1)
sns.countplot(x='Attrition', data=df)
plt.title("Attrition Count")

# 2. Gender vs Attrition
plt.subplot(2, 3, 2)
sns.countplot(x='Gender', hue='Attrition', data=df)
plt.title("Gender vs Attrition")

# 3. Department vs Attrition
plt.subplot(2, 3, 3)
sns.countplot(x='Department', hue='Attrition', data=df)
plt.xticks(rotation=45)
plt.title("Department vs Attrition")

# 4. Income vs Attrition
plt.subplot(2, 3, 4)
sns.boxplot(x='Attrition', y='MonthlyIncome', data=df)
plt.title("Income vs Attrition")

# 5. Age Distribution
plt.subplot(2, 3, 5)
sns.histplot(df['Age'], kde=True)
plt.title("Age Distribution")

plt.tight_layout()
plt.show()

# ===============================
# HEATMAP (NUMERIC ONLY)
# ===============================
numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(10, 8))
sns.heatmap(numeric_df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# ===============================
# ENCODING
# ===============================
le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

# ===============================
# SPLIT FIRST (IMPORTANT)
# ===============================
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# BALANCE ONLY TRAIN DATA
# ===============================
train_data = pd.concat([X_train, y_train], axis=1)

df_majority = train_data[train_data['Attrition'] == 0]
df_minority = train_data[train_data['Attrition'] == 1]

df_minority_upsampled = resample(
    df_minority,
    replace=True,
    n_samples=len(df_majority),
    random_state=42
)

train_balanced = pd.concat([df_majority, df_minority_upsampled])

X_train = train_balanced.drop("Attrition", axis=1)
y_train = train_balanced["Attrition"]

# ===============================
# MODEL
# ===============================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)

# ===============================
# PREDICTION
# ===============================
y_pred = model.predict(X_test)

# ===============================
# RESULTS
# ===============================
print("\n🎯 Accuracy:")
print(accuracy_score(y_test, y_pred))

print("\n📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n✅ FINAL PROJECT COMPLETED SUCCESSFULLY!")