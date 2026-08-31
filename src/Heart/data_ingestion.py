import sys
from pathlib import Path

# Ensure src directory is in sys.path
src_dir = Path(__file__).resolve().parent.parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from Heart.components.data_ingestion import DataIngestion
from Heart.logger import logger
from Heart.exception import CustomException

if __name__ == "__main__":
    try:
        logger.info("Executing DVC Stage: Data Ingestion")
        data_ingestion = DataIngestion()
        train_data, test_data, raw_data = data_ingestion.initiate_data_ingestion()
        logger.info(f"DVC Data Ingestion completed. Train: {train_data}, Test: {test_data}")
    except Exception as e:
        logger.error(f"Failed DVC Stage Data Ingestion: {str(e)}")
        raise CustomException(e, sys)
