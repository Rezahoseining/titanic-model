#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
مدل پیش‌بینی بقای مسافران تایتانیک با Decision Tree
• پاک‌سازی داده
• آموزش مدل
• ارزیابی + ذخیره مدل
• رسم درخت تصمیم
مناسب برای GitHub
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import joblib
import matplotlib.pyplot as plt

# ایجاد پوشه‌های خروجی
os.makedirs('models', exist_ok=True)
os.makedirs('plots', exist_ok=True)

print("🤖 شروع مدل‌سازی: پیش‌بینی بقای مسافران تایتانیک...")

# 1. بارگذاری داده
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print(f"✅ داده بارگذاری شد. ردیف‌ها: {df.shape[0]}, ستون‌ها: {df.shape[1]}")

# 2. پاک‌سازی و آماده‌سازی
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Has_Cabin'] = df['Cabin'].notnull().astype(int)
df = df.drop(columns=['Cabin', 'PassengerId', 'Name', 'Ticket'])
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], prefix='Embarked')

print("🧹 داده پاک‌سازی و آماده شد.")

# 3. جداسازی ویژگی‌ها و هدف
X = df.drop('Survived', axis=1)
y = df['Survived']

# 4. تقسیم داده
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. آموزش مدل
model = DecisionTreeClassifier(
    random_state=42,
    max_depth=5,          # جلوگیری از overfitting
    min_samples_split=10,
    min_samples_leaf=5
)
model.fit(X_train, y_train)

# 6. پیش‌بینی و ارزیابی
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 دقت مدل: {accuracy:.4f} → {accuracy*100:.1f}%")

# ذخیره گزارش به فایل
report = classification_report(y_test, y_pred)
print("\n📋 گزارش طبقه‌بندی:")
print(report)

with open('classification_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

# 7. ویژگی‌های مهم
importances = pd.DataFrame({
    'feature': X.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n📈 مهم‌ترین ویژگی‌ها:")
print(importances.to_string(index=False))

importances.to_csv('feature_importances.csv', index=False)

# 8. ذخیره مدل
joblib.dump(model, 'models/titanic_decision_tree.pkl')
print("\n💾 مدل با موفقیت در 'models/titanic_decision_tree.pkl' ذخیره شد.")

# 9. رسم درخت تصمیم
plt.figure(figsize=(20, 10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Not Survived', 'Survived'],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("درخت تصمیم: پیش‌بینی بقای مسافران تایتانیک", fontsize=16)
plt.savefig('plots/decision_tree.png', dpi=150, bbox_inches='tight')
plt.close()
print("🖼️ درخت تصمیم در 'plots/decision_tree.png' ذخیره شد.")

print("\n🎉 مدل‌سازی با موفقیت به پایان رسید!")
print("📂 خروجی‌ها در پوشه‌های 'models/' و 'plots/' ذخیره شدند.")