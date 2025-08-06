import numpy as np
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load training dataset (Bag-of-Words features with labels)
train_data = pd.read_csv("data/interim/train_bow.csv")

# Separate features (X) and target labels (y)
x_train = train_data.drop(columns=['label']).values   # Feature matrix
y_train = train_data['label'].values                  # Target labels

# Initialize Random Forest classifier
# n_estimators=100 → number of trees
# random_state=42 → ensures reproducibility
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model on training data
model.fit(x_train, y_train)

# Save the trained model using pickle for later use
with open("models/random_forest_model.pkl", "wb") as model_file:
    pickle.dump(model,model_file)