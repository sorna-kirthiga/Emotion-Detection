# Import necessary evaluation metrics from scikit-learn
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score, roc_auc_score

# Import pandas for data manipulation, and pickle & json for file handling
import pandas as pd
import pickle   
import json

# Load the trained model from the pickle file
# 'rb' means "read binary"
with open("models/random_forest_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)  # Deserialize the model object

# Load test data from a CSV file
# This data will be used to evaluate the model
test_data = pd.read_csv("data\\interim\\test_bow.csv")  # Note the double backslash for Windows paths

# Separate features (x_test) and labels (y_test)
x_test = test_data.drop(columns=['label']).values  # Drop the label column to get the feature matrix
y_test = test_data['label'].values  # Target labels

# Use the trained model to make predictions on test data
y_pred = model.predict(x_test)

# Calculate various evaluation metrics
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),         # Overall correctness
    "precision": precision_score(y_test, y_pred),       # How many predicted positives were actually correct
    "recall": recall_score(y_test, y_pred),             # How many actual positives were captured
    "roc_auc": roc_auc_score(y_test, y_pred)            # Area under ROC curve for classification
}

# Save the metrics to a JSON file for later review or reporting
with open("reports/evaluation-metrics.json", "w") as metrics_file:
    json.dump(metrics, metrics_file, indent=4)  # Save in a readable format
