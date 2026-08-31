import sys
from pathlib import Path

# Ensure src directory is in sys.path
src_dir = Path(__file__).resolve().parent.parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from Heart.components.data_transformation import DataTransformation
from Heart.logger import logger
from Heart.exception import CustomException

if __name__ == "__main__":
    try:
        logger.info("Executing DVC Stage: Data Transformation")
        data_transformation = DataTransformation()
        train_arr, test_arr, preprocessor_path = (
            data_transformation.initiate_data_transformation(
                train_path="Artifacts/data_ingestion/train.csv",
                test_path="Artifacts/data_ingestion/test.csv",
            )
        )
        logger.info(f"DVC Data Transformation completed. Saved preprocessor at: {preprocessor_path}")
    except Exception as e:
        logger.error(f"Failed DVC Stage Data Transformation: {str(e)}")
        raise CustomException(e, sys)
