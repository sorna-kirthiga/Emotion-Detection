# Import necessary libraries
import pandas as pd
import numpy as np
import os  # Used to create directories

# Import train_test_split from scikit-learn
from sklearn.model_selection import train_test_split

# Load the dataset from the provided GitHub URL
df = pd.read_csv('https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv')

# Drop the 'tweet_id' column since it's not useful for sentiment classification
df.drop(columns=['tweet_id'], inplace=True)

# Filter the dataset to only include rows where sentiment is either 'happiness' or 'sadness'
final_df = df[df['sentiment'].isin(['happiness', 'sadness'])]

# Convert sentiment labels to binary:
# happiness → 1, sadness → 0
final_df['sentiment'] = final_df['sentiment'].replace({'happiness': 1, 'sadness': 0})

# Split the data into training and test sets (80% train, 20% test)
train_data, test_data = train_test_split(final_df, test_size=0.2, random_state=42)

# Create a directory to store the raw data if it doesn't already exist
os.makedirs('data/raw', exist_ok=True)

# Save the training data to a CSV file
train_data.to_csv("data/raw/train.csv", index=False)

# Save the test data to a separate CSV file
test_data.to_csv("data/raw/test.csv", index=False)
