'''
This config file sets up global constants
It will be used for easier access to file paths and common parameters
'''

# Data Directories
RAW_DATA = "data/raw/creditcard.csv"
PROCESSED_DATA = "data/processed"
MODELS_DIR = "models/"
REPORTS_DIR = "reports/"

# Parameters for Dataset
TARGET = "Class" # Target column in the dataset
TEST_SIZE = 0.2 # Allows for 80% data to be for training and 20% for testing
RANDOM_STATE = 42 # To ensure same across all tests

# Columns for scaling/transformation
NUMERIC_FEATURES = ["Time", "Amount"]