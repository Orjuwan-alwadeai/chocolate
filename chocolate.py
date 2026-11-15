import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


df = pd.read_csv('flavors_of_cacao.csv')

#Does the dataset include any missing values? 
df.replace(r'^\s*$', np.nan, regex=True, inplace=True)

# print(df.isnull().sum())

print("Missing values:")
print(df.isna().sum())

#delete the missing value entries!
df.dropna(inplace=True)

# How many tuples are there in the dataset?
print("Number of tuples in the dataset:")
print(len(df))


# How many unique company names are there in the dataset?
print("Number of unique company names:")
df.columns = df.columns.str.replace('\xa0', ' ', regex=False).str.replace(r'\s+', ' ', regex=True).str.strip()
print(df['Company (Maker-if known)'].nunique())


# How many reviews are made in 2013 in the dataset?
print("Number of reviews made in 2013:")
print((df['Review Date'] == 2013).sum())

# In the BeanType Column, how many missing values are there?
print("Missing values in Bean Type column:")
df.replace(r'^\s*$', np.nan, regex=True, inplace=True)
print(df['Bean Type'].isna().sum())

# Visualize the rating column with a histogram!
plt.hist(df['Rating'], bins=10, edgecolor='black')
plt.xlabel('Rating')
plt.ylabel('Frequency')
plt.title('Distribution of Chocolate Ratings')

plt.show()

# Comment on the resulting figure!
'''
There is no strong positive relationship between 
cocoa percentage and chocolate rating. Higher cocoa 
content does not necessarily result in higher ratings. 
Other factors may influence chocolate quality and consumer preferences.
'''


# Convert and Visualize.

# Convert the Column Percent.

# Change the type of values in the column percent from string values to numerical values.
df['Cocoa Percent'] = df['Cocoa Percent'].str.replace('%', '').astype(float)

# Plot the converted numerical Cocoa Percent values against the Rating values!
# From what you see, does more cocoa in a bar correspond to a higher rating?
# Hint: Try a scatter plot with small alpha, e.g., 0.1, to flush out the density of each point.
plt.scatter(df['Cocoa Percent'], df['Rating'], alpha=0.1)
plt.xlabel('Cocoa Percentage')
plt.ylabel('Rating')
plt.title('Distribution of Cocoa Percentage')
plt.show()

#Normalize the Rating Column and print the results.

scaler = MinMaxScaler()
df['Rating_Normalized'] = scaler.fit_transform(df[['Rating']])
print("Normalized Rating Column:")
print(df['Rating_Normalized'])

# List the companies ordered by their average score (averaged over each company’s reviews).
company_avg = df.groupby('Company (Maker-if known)')['Rating'].mean()
company_avg = company_avg.sort_values(ascending=False)

print("Companies ordered by their average score:")
print(company_avg)

# # Suppose we are interested in the company’s names and locations for some collective analysis. Encode the two categorical columns with the encoder you think is best for the job!
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

encoded_data = encoder.fit_transform(
    df[['Company (Maker-if known)', 'Company Location']]
)

print("Encoded Company Names and Locations:")
print(encoded_data)