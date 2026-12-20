import logging
from logging.handlers import RotatingFileHandler
from backend.config import LOG_DIR
def get_logger():
    logger=logging.getLogger('paper_analyser')
    if logger.handlers:return logger
    logger.setLevel(logging.INFO); logger.propagate=False
    fmt=logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    fh=RotatingFileHandler(LOG_DIR/'paper_analyser.log',maxBytes=5_000_000,backupCount=4,encoding='utf-8'); fh.setFormatter(fmt)
    sh=logging.StreamHandler(); sh.setFormatter(fmt); logger.addHandler(fh); logger.addHandler(sh); return logger
logger=get_logger()
def log_stage(run_id,stage,status,message=''):
    logger.info('run_id=%s | stage=%s | status=%s | %s',run_id,stage,status,message)
