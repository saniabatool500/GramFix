
import pandas as pd
import os

from sklearn.model_selection import train_test_split

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset path
dataset_path = os.path.join(
    BASE_DIR, "dataset", "grammar_dataset.csv"
)

# Load dataset
data = pd.read_csv(dataset_path)

# Remove missing values and duplicates
data = data.dropna()
data = data.drop_duplicates()

# First split: 80% training, 20% remaining
train_data, remaining_data = train_test_split(
    data,
    test_size=0.20,
    random_state=42
)

# Second split: 10% validation, 10% testing
val_data, test_data = train_test_split(
    remaining_data,
    test_size=0.50,
    random_state=42
)

# Save all datasets
train_data.to_csv(
    os.path.join(BASE_DIR, "dataset", "train.csv"),
    index=False
)

val_data.to_csv(
    os.path.join(BASE_DIR, "dataset", "validation.csv"),
    index=False
)

test_data.to_csv(
    os.path.join(BASE_DIR, "dataset", "test.csv"),
    index=False
)

print("Dataset splitting completed!")

print("Training records:", len(train_data))
print("Validation records:", len(val_data))
print("Testing records:", len(test_data))

print("\nAll datasets saved successfully!")
