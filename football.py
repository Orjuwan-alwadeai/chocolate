
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


# 1. Read the dataset
df = pd.read_csv('football.csv')

# 2. Check missing values
df.replace(r'^\s*$', np.nan, regex=True, inplace=True)
print("Missing values:")
# print(df.isnull().sum())

# Remove missing values
df.dropna(inplace=True)

# 3. Explore the dataset

# Number of tuples
print("Number of tuples:")
print(len(df))

# Number of tournaments
print("Number of tournaments:")
print(df['tournament'].nunique())

# 4. Convert date and count matches in 2018
df['date'] = pd.to_datetime(df['date'])

print("Matches played in 2018:")
print((df['date'].dt.year == 2018).sum())

# 5. Team statistics

home_wins = (df['home_score'] > df['away_score']).sum()
home_losses = (df['home_score'] < df['away_score']).sum()
draws = (df['home_score'] == df['away_score']).sum()

print("Home wins:", home_wins)
print("Home losses:", home_losses)
print("Draws:", draws)

# 6. Visualizations

# Pie chart: Home team results
labels = ['Home Wins', 'Home Losses', 'Draws']
values = [home_wins, home_losses, draws]

plt.pie(values, labels=labels, autopct='%1.1f%%')
plt.title('Home Team Match Results')
plt.show()

# Pie chart: Neutral matches
df['neutral'].value_counts().plot.pie(autopct='%1.1f%%')
plt.title('Neutral vs Non-Neutral Matches')
plt.ylabel('')
plt.show()
