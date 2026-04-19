import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid")

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, r2_score, mean_absolute_error

df = pd.read_csv("C:/Users/shiwa/OneDrive/Dokumen/Desktop/EXCEL SHEET DATA/AgroShopReadyExcel(Project7).csv")
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
df['Date']  = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
df['Month'] = df['Date'].dt.month

#Line Plot

monthly = df.groupby('Month')['Total Sale'].sum().reset_index()

plt.figure(figsize=(7, 5))
plt.plot(monthly['Month'], monthly['Total Sale'],
         marker='o', color='#378add', linewidth=2.5, markersize=8)
plt.fill_between(monthly['Month'], monthly['Total Sale'],
                 alpha=0.12, color='#378add')
plt.title('Monthly Revenue Trend', fontsize=14, fontweight='bold', pad=12)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Total Sale (₹)', fontsize=12)
plt.xticks(monthly['Month'], ['Jan', 'Feb', 'Mar', 'Apr'][:len(monthly)])
plt.tight_layout()
plt.savefig('chart1_monthly_trend.png', dpi=150)
plt.show()
print("chart1_monthly_trend.png saved.")

#Pie Chart
stock = df['Stock Status'].value_counts()
colors = ['#1d9e75', '#ef9f27', '#e24b4a']
explode = [0.03] * len(stock)

plt.figure(figsize=(6, 6))
wedges, texts, autotexts = plt.pie(
    stock.values, labels=stock.index,
    autopct='%1.1f%%', colors=colors[:len(stock)],
    startangle=140, explode=explode,
    wedgeprops={'edgecolor': 'white', 'linewidth': 2})
for at in autotexts:
    at.set_fontsize(11)
    at.set_fontweight('bold')
plt.title('Stock Status Distribution', fontsize=14, fontweight='bold', pad=14)
plt.tight_layout()
plt.savefig('chart3_stock_status.png', dpi=150)
plt.show()
print("chart3_stock_status.png   saved.")

#Box Plot
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x='Season', y='Total Sale',
            palette={'Rabi': '#378add', 'Kharif': '#1d9e75', 'Zaid': '#d85a30'},
            width=0.5, linewidth=1.5,
            order=['Rabi', 'Zaid', 'Kharif'])
plt.title('Total Sale by Season (Boxplot)', fontsize=14, fontweight='bold', pad=12)
plt.xlabel('Season', fontsize=12)
plt.ylabel('Total Sale (₹)', fontsize=12)
plt.tight_layout()
plt.savefig('chart5_boxplot.png', dpi=150)
plt.show()
print("chart5_boxplot.png        saved.")

#Histogram
plt.figure(figsize=(7, 5))
plt.hist(df['Qty Sold'], bins=10, color='#7f77dd',
         edgecolor='white', linewidth=1.5, rwidth=0.85)
plt.title('Qty Sold Distribution', fontsize=14, fontweight='bold', pad=12)
plt.xlabel('Qty Sold', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.xticks(range(1, 11))
plt.tight_layout()
plt.savefig('chart6_histogram.png', dpi=150)
plt.show()
print("chart6_histogram.png saved.")


#Linear Regression
X = df[['Qty Sold']]
y = df['Total Sale']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

plt.figure(figsize=(7, 5))
plt.scatter(X_test, y_test,
            color='#378add', alpha=0.6, s=50,
            edgecolors='white', linewidths=0.4, label='Actual')
plt.plot(X_test.sort_values('Qty Sold'),
         model.predict(X_test.sort_values('Qty Sold')),
         color='#e24b4a', linewidth=2.5, label='Regression Line')
plt.title('Linear Regression: Qty Sold vs Total Sale',
          fontsize=14, fontweight='bold', pad=12)
plt.xlabel('Qty Sold', fontsize=12)
plt.ylabel('Total Sale (₹)', fontsize=12)
plt.legend(fontsize=10)
plt.annotate(f'R² = {r2:.3f}\nMAE = ₹{mae:.0f}',
             xy=(0.05, 0.85), xycoords='axes fraction',
             fontsize=11, color='#333',
             bbox=dict(boxstyle='round,pad=0.4',
                       facecolor='#f0f4ff', edgecolor='#378add'))
plt.tight_layout()
plt.savefig('chart7_linear_regression.png', dpi=150)
plt.show()
print("chart7_linear_regression.png saved.")

#Confusion Matrix
# Stock Status ko classify karne ke liye
# Feature: Qty Sold, Total Sale | Target: Stock Status (Low/Medium/High)

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['Stock_Encoded'] = le.fit_transform(df['Stock Status'])

X_clf = df[['Qty Sold', 'Total Sale']]
y_clf = df['Stock_Encoded']

X_tr, X_te, y_tr, y_te = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_tr, y_tr)
y_clf_pred = clf.predict(X_te)

cm = confusion_matrix(y_te, y_clf_pred)
labels = le.classes_

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels,
            linewidths=0.5, linecolor='white',
            annot_kws={"size": 13, "weight": "bold"})
plt.title('Confusion Matrix: Stock Status Prediction',
          fontsize=14, fontweight='bold', pad=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.tight_layout()
plt.savefig('chart8_confusion_matrix.png', dpi=150)
plt.show()
