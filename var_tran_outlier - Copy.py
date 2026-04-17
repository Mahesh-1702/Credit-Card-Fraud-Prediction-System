
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import logging
import sys
import os
import warnings

from scipy.stats import yeojohnson
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split


from logging_code import setup_logging
logger = setup_logging('var_tran_outlier')

def variable_outlier(X_train_num,X_test_num):
    try:
        for i in X_train_num:
            #variable transformation
            X_train_num[i+'_yeo'], lambda_value= yeojohnson(X_train_num[i])
            X_test_num[i+'_yeo'], lambda_value = yeojohnson(X_test_num[i])

            X_train_num = X_train_num.drop([i],axis=1)
            X_test_num = X_test_num.drop([i], axis=1)

            #outlier
            #trimming

            iqr = X_train_num[i+'_yeo'].quantile(0.75) - X_train_num[i+'_yeo'].quantile(0.25)
            lower_limit= X_train_num[i+'_yeo'].quantile(0.25) - (1.5 * iqr)
            upper_limit= X_train_num[i+'_yeo'].quantile(0.75) + (1.5 * iqr)

            X_train_num[i+'_trim'] = np.where(X_train_num[i+'_yeo'] > upper_limit, upper_limit,
                                                np.where(X_train_num[i+'_yeo'] < lower_limit, lower_limit,
                                                         X_train_num[i+'_yeo']))

            X_test_num[i+'_trim'] = np.where(X_test_num[i+'_yeo'] > upper_limit, upper_limit,
                                               np.where(X_test_num[i+'_yeo'] < lower_limit, lower_limit,
                                                        X_test_num[i+'_yeo']))

            X_train_num = X_train_num.drop([i + '_yeo'], axis=1)
            X_test_num = X_test_num.drop([i + '_yeo'], axis=1)
        logger.info(f"After Train Column Name : {X_train_num.columns}")
        logger.info(f"AFter Test Column Name : {X_test_num.columns}")

        return X_train_num, X_test_num

    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")

