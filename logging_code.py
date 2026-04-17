import logging
import sys
import os


def setup_logging(script_name):
    try:
        logger = logging.getLogger(script_name)
        if not logger.handlers:
            logger.setLevel(logging.DEBUG)
            handler = logging.FileHandler(f'C:\\Credit_Card_Project\\logs\\{script_name}.log',mode='w')

            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.propagate = False

        return logger

    except Exception as e:
        er_msg,er_line,er_type = sys.exc_info()
        logger.info(er_msg)

