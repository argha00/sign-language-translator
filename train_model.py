import os
import csv
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

DATASET_PATH = "dataset"
LABELS = [
    "A","B","C","I","L","M","Q","S","T","V","W","Y"
]


X = []
y = []

for label in LABELS:
    folder_path = os.path.join(DATASET_PATH, label)
    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            file_path = os.path.join(folder_path, file)
            with open(file_path, "r") as f:
                reader = csv.reader(f)
                row = next(reader)
                X.append([float(val) for val in row])
                y.append(label)

X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Model accuracy:", acc)

# Save model
os.makedirs("models", exist_ok=True)
with open("models/gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved as models/gesture_model.pkl")
