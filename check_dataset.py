
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(
    BASE_DIR,
    "dataset",
    "grammar_dataset.csv"
)

if os.path.exists(file_path):

    data = pd.read_csv(file_path)

    print("Dataset found successfully!")
    print("Total sentence pairs:", len(data))

    print("\nDataset columns:")
    print(data.columns.tolist())

    print("\nFirst 10 records:")
    print(data.head(10))

    print("\nMissing values:")
    print(data.isnull().sum())

else:
    print("Dataset file not found!")
    print("Expected location:", file_path)
