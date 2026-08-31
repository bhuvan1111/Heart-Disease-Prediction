import sys
from pathlib import Path

# Ensure src directory is in sys.path
src_dir = Path(__file__).resolve().parent.parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from Heart.components.model_trainer import ModelTrainer
from Heart.utils import load_numpy_array_data
from Heart.logger import logger
from Heart.exception import CustomException

if __name__ == "__main__":
    try:
        logger.info("Executing DVC Stage: Model Trainer")
        train_arr = load_numpy_array_data("Artifacts/data_transformation/train_transformed.npy")
        test_arr = load_numpy_array_data("Artifacts/data_transformation/test_transformed.npy")

        model_trainer = ModelTrainer()
        best_name, details, model_path = model_trainer.initiate_model_trainer(
            train_array=train_arr,
            test_array=test_arr,
        )
        logger.info(f"DVC Model Trainer completed. Best Model: {best_name}, Saved at: {model_path}")
    except Exception as e:
        logger.error(f"Failed DVC Stage Model Trainer: {str(e)}")
        raise CustomException(e, sys)
