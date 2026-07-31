'''
preprocessing.py
Author: Adil Chaudhry, 32023993

This file contains helper functions for data preprocessing 
These functions are used in notebooks such as 01_preprocess_adil.ipynb
'''

# imports
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.config import RAW_DATA, PROCESSED_DATA, TARGET, TEST_SIZE, RANDOM_STATE, NUMERIC_FEATURES

'''
Helper Function load_data - This function reads the file path for creditcard.csv
It also prints the shape of the dataset
'''
def load_data():
    # load dataset
    df = pd.read_csv(RAW_DATA)
    # check shape of dataset
    print("Shape of dataset: ", df.shape)
    # return the dataframe
    return df

'''
Helper function exp_data(df) - This function goes through some explatory data analysis
It prints basic information from the dataset
'''
def exp_data(df):
    # print some basic information of the dataset
    print("Basic Dataset Information: ")
    df.info(verbose=False)
    print("Missing values (NaNs):", df.isna().sum().sum())
    print("Class distributions: ")
    print (df[TARGET].value_counts(normalize=True))

    # deal with duplicates
    # count current number of duplicates
    num_rows = df.shape[0]
    count_dupes = df.duplicated().sum()
    print (f"Duplicated rows: {count_dupes}")

    # remove all duplicates
    df = df.drop_duplicates()
    drop_dupes = num_rows - df.shape[0]
    print(f"Duplicates removed: {drop_dupes}")
    # print the new shape
    print(f"Dataset shape after removing duplicates: {df.shape}")
    
    # Check statistics of Numeric Features 
    print(df[['Time', 'Amount']].describe())    
    
    # return the dataframe
    return df

'''
Helper function split_data(df) - This function splits the dataset into training and testing sets
As per the config.py file training is done on 80% of the dataset whilst testing is done on the remaining 20%
"stratify=y" used to make sure the proportion of values in the training is the same as in the testing
'''
def split_data(df):
    # drop Target from X only so no data leakage
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=float(TEST_SIZE), random_state=RANDOM_STATE, stratify=y)

    # print length of results for train and test splits
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # return train/test values
    return X_train, X_test, y_train, y_test

'''
Helper function scale_features(X_train, X_test) - This function scales the numerical features
This includes Time and Amount
Fits only on the training data to avoid data leakage
'''
def scale_features(X_train, X_test):
    scaler = StandardScaler()
    # create copies of X_train and X_test to not affect the whole dataset
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    # scale the numeric features in the training and test datasets 
    X_train_scaled.loc[:, NUMERIC_FEATURES] = scaler.fit_transform(X_train[NUMERIC_FEATURES])
    X_test_scaled.loc[:, NUMERIC_FEATURES] = scaler.transform(X_test[NUMERIC_FEATURES])

    # print std and mean for training set
    print(f"Scaled columns: {NUMERIC_FEATURES}")
    print("Train means: ", X_train_scaled[NUMERIC_FEATURES].mean().tolist())
    print("Train std: ", X_train_scaled[NUMERIC_FEATURES].std().tolist())
    


    # return the scaled datasets
    return X_train_scaled, X_test_scaled, scaler

'''
Helper function save_processed_data(X_train, X_test, y_train, y_test) - This function saves the processed train/test data 
They are saved as a .csv file in data/processed so that they can be used for both Machine Learning (ML) and Deep Learning (DL) models
This ensures consistency across the models as both use the same preprocessed datasets
'''
def save_processed_data(X_train, X_test, y_train, y_test):
    # make sure data/processed actually exists
    os.makedirs(PROCESSED_DATA, exist_ok=True)

    # save train/test split to PROCESSED_DATA (this = data/processed in config.py)
    X_train.to_csv(f"{PROCESSED_DATA}/X_train.csv", index=False)
    X_test.to_csv(f"{PROCESSED_DATA}/X_test.csv", index=False)
    y_train.to_csv(f"{PROCESSED_DATA}/y_train.csv", index=False)
    y_test.to_csv(f"{PROCESSED_DATA}/y_test.csv", index=False)

    # print confirmation message
    print(f"The processed data has been saved to: {PROCESSED_DATA}")