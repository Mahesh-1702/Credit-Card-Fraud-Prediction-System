'''
creating the class
creating a constructor and main processor
check the null values
divide the data into X and y
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import logging
import sys
import os
import warnings
warnings.filterwarnings('ignore')


from logging_code import setup_logging
logger = setup_logging('Main')

from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from Random_Sample_Imputation import handling_missing_values
from var_tran_outlier import variable_outlier
from filter_methods import filter_method
from Cat_to_num import c_t_n
from feature_scaling import f_s


class CREDIT:
    def __init__(self,path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path) # loading the data into varibale
            logger.info(f"Total data_size : {self.df.shape}")
            self.df = self.df.drop([150000,150001],axis=0)
            self.df = self.df.drop(['MonthlyIncome.1'],axis=1)
            logger.info(f"Null values : \n : {self.df.isnull().sum()}")
            self.X = self.df.iloc[: , :-1] # indepednent
            self.y = self.df.iloc[: , -1] # dependent

            self.X_train,self.X_test,self.y_train,self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=42)

            self.y_train = self.y_train.map({'Good': 1, 'Bad': 0}).astype(int)
            self.y_test = self.y_test.map({'Good': 1, 'Bad': 0}).astype(int)
            logger.info(f"Train Data Size : {len(self.X_train)} : {len(self.y_train)} \n: total train data : {self.X_train.shape}")
            logger.info(f"Test Data Size : {len(self.X_test)} : {len(self.y_test)} \n: total test data : {self.X_test.shape}")

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def missing_values(self):
        try:
            logger.info(
                f"Before Handling NUll values X_train Column names and shape : {self.X_train.shape} \n : {self.X_train.columns} : {self.X_train.isnull().sum()}")
            logger.info(
                f"Before Handling NUll values X_test Column names and shape : {self.X_test.shape} \n : {self.X_test.columns} : {self.X_test.isnull().sum()}")
            self.X_train['NumberOfDependents'] = pd.to_numeric(self.X_train['NumberOfDependents'])
            self.X_test['NumberOfDependents'] = pd.to_numeric(self.X_test['NumberOfDependents'])
            self.X_train,self.X_test = handling_missing_values(self.X_train,self.X_test)
            logger.info(
                f"After Handling NUll values X_train Column names and shape : {self.X_train.shape} \n : {self.X_train.columns} : {self.X_train.isnull().sum()}")
            logger.info(
                f"After Handling NUll values X_test Column names and shape : {self.X_test.shape} \n : {self.X_test.columns} : {self.X_test.isnull().sum()}")
        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def data_splitting(self):
        try:
            logger.info(f"before splitting the X_train Cols : {self.X_train.columns}")
            logger.info(f"before splitting the X_test Cols : {self.X_test.columns}")
            self.X_train_num_cols = self.X_train.select_dtypes(exclude='object')
            self.X_test_num_cols = self.X_test.select_dtypes(exclude='object')

            self.X_train_cat_cols = self.X_train.select_dtypes(include='object')
            self.X_test_cat_cols = self.X_test.select_dtypes(include='object')

            logger.info(f"{self.X_train_num_cols.columns} : {self.X_train_num_cols.shape}")
            logger.info(f"{self.X_test_num_cols.columns} : {self.X_test_num_cols.shape}")
            logger.info(f"==============================================================================")
            logger.info(f"{self.X_train_cat_cols.columns} : {self.X_train_cat_cols.shape}")
            logger.info(f"{self.X_test_cat_cols.columns} : {self.X_test_cat_cols.shape}")

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def variable_transformation(self):
        try:
            logger.info(f"Before Train Column Name : {self.X_train_num_cols.columns}")
            logger.info(f"Before Test Column Name : {self.X_test_num_cols.columns}")
            self.X_train_num_cols, self.X_test_num_cols=variable_outlier(self.X_train_num_cols,self.X_test_num_cols)
            logger.info(f"After Train Column Name : {self.X_train_num_cols.columns}")
            logger.info(f"After Test Column Name : {self.X_test_num_cols.columns}")

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def feature_selection(self):
        try:
            self.X_train_num_cols,self.X_test_num_cols=filter_method(self.X_train_num_cols,self.X_test_num_cols, self.y_train, self.y_test)


        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

    def Categorical_to_numerical(self):
        try:
            logger.info(f'the train data num {self.X_train_num_cols.columns} and train cat {self.X_train_cat_cols.columns}')
            logger.info(f'the test data {self.X_test_num_cols.columns} and it is shape {self.X_test_cat_cols.columns}')
            self.X_train_cat_cols,self.X_test_cat_cols=c_t_n(self.X_train_cat_cols,self.X_test_cat_cols)

            self.X_train_num_cols.reset_index(drop=True, inplace=True)
            self.X_train_cat_cols.reset_index(drop=True, inplace=True)
            self.X_test_num_cols.reset_index(drop=True, inplace=True)
            self.X_test_cat_cols.reset_index(drop=True, inplace=True)

            self.training_data = pd.concat([self.X_train_num_cols, self.X_train_cat_cols],axis=1)
            self.testing_data = pd.concat([self.X_test_num_cols, self.X_test_cat_cols],axis=1)

            logger.info(f'final data training is {self.training_data.columns}')
            logger.info(f'final data testing is {self.testing_data.columns}')

            logger.info(f' final training data is {self.training_data} \n and it shape {self.training_data.shape}')
            logger.info(f' final testing data is {self.testing_data} \n and it shape {self.testing_data.shape}')


        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")


    def data_balancing(self):
        try:
            logger.info(f'check how many are good rows {1} {sum(self.y_train == 1)}')
            logger.info(f'check how many are bad rows {0} {sum(self.y_train == 0)}')
            logger.info(f'training data shape {self.training_data.shape}')

            sm = SMOTE(random_state=42)

            self.training_data_bal, self.y_train_bal = sm.fit_resample(self.training_data,self.y_train)

            logger.info(f'check how many are good rows {1} {sum(self.y_train_bal == 1)}')
            logger.info(f'check how many are bad rows {0} {sum(self.y_train_bal == 0)}')
            logger.info(f'training data shape {self.training_data_bal.shape}')

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")


    def feature_scal(self):
        try:
            f_s(self.training_data_bal, self.y_train_bal, self.testing_data, self.y_test)
        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

if __name__ == '__main__':    # processor
    obj=CREDIT('creditcard.csv')
    obj.missing_values()
    obj.data_splitting()
    obj.variable_transformation()
    obj.feature_selection()
    obj.Categorical_to_numerical()
    obj.data_balancing()
    obj.feature_scal()
