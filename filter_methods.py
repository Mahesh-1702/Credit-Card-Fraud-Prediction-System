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
logger = setup_logging('filter_methods')

from sklearn.feature_selection import VarianceThreshold

from scipy.stats import pearsonr

def filter_method(X_train_num,X_test_num, y_train, y_test):

    try:
        logger.info(f'before train {X_train_num.shape} : {X_train_num.columns}')
        logger.info(f'before test {X_test_num.shape} : {X_test_num.columns}')
        logger.info(f'==========================Constant and quasi constant===============================')
        reg = VarianceThreshold(threshold=0.01)
        reg.fit(X_train_num)

        logger.info(f'Bad train columns  {X_train_num.shape} : {X_train_num.columns[~reg.get_support()]}')
        logger.info(f'Bad test columns  {X_test_num.shape} : {X_test_num.columns[~reg.get_support()]}')

        X_train_num = X_train_num.drop(['NPA Status_trim', 'NumberOfTime30-59DaysPastDueNotWorse_trim',
                                        'NumberOfTimes90DaysLate_trim','NumberOfTime60-89DaysPastDueNotWorse_trim'], axis=1)

        X_test_num = X_test_num.drop(['NPA Status_trim', 'NumberOfTime30-59DaysPastDueNotWorse_trim','NumberOfTimes90DaysLate_trim',
                                      'NumberOfTime60-89DaysPastDueNotWorse_trim'],axis=1)

        logger.info(f'after train removing the var : {X_train_num.shape} : {X_train_num.columns}')
        logger.info(f'after test removing the var  : {X_test_num.shape} : {X_test_num.columns}')


        logger.info(f'======================Hypothesis testing==============================')

        c=[]
        for i in X_train_num.columns:
            results = pearsonr(X_train_num[i], y_train)
            c.append((results))
        t=np.array(c)

        p_values = pd.Series(t[:,1], index=X_train_num.columns)
        logger.info(f'the pvalue is {p_values}')

        p=0
        f=[]
        for i in p_values:
            if i < 0.05:
                f.append(X_train_num.columns[p])
            p=p+1
        logger.info(f'the train columns asre {X_train_num.columns}')
        logger.info(f'the f values which is less than p value {f}')

        X_train_num.drop(['DebtRatio_trim'], axis=1)
        X_test_num.drop(['DebtRatio_trim'], axis=1)

        return X_train_num,X_test_num

    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in line no : {er_line.tb_lineno} due to : {er_msg}")
