"""Application configuration for the Customer Segmentation System."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
SAMPLE_DATASET_PATH = os.path.join(DATA_DIR, "sample_customers.csv")
UPLOAD_FOLDER = os.path.join(DATA_DIR, "uploads")

DATABASE_PATH = os.path.join(BASE_DIR, "database", "customers.db")
CHART_DIR = os.path.join(BASE_DIR, "static", "charts")

ALLOWED_EXTENSIONS = {"csv"}
DEFAULT_CLUSTERS = 5
MIN_CLUSTERS = 2
MAX_CLUSTERS = 8
RANDOM_STATE = 42

REQUIRED_COLUMNS = [
    "Customer_ID",
    "Name",
    "Gender",
    "Age",
    "Annual_Income",
    "Spending_Score",
    "Purchase_Frequency",
    "Total_Spending",
    "Preferred_Category",
]
