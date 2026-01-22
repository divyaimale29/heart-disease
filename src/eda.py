import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/heart_disease_uci.csv")
df['num'] = df['num'].apply(lambda x: 0 if x == 0 else 1)

# Target distribution
sns.countplot(x='num', data=df)
plt.title("Heart Disease Distribution")
plt.show()

# Numerical features vs target
num_features = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']

for col in num_features:
    sns.boxplot(x='num', y=col, data=df)
    plt.title(f"{col} vs Heart Disease")
    plt.show()

# Chest pain analysis
sns.countplot(x='cp', hue='num', data=df)
plt.xticks(rotation=30)
plt.title("Chest Pain Type vs Heart Disease")
plt.show()

# Correlation heatmap
corr = df[num_features + ['num']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
