import sys
from pathlib import Path

# Ensure src directory is in sys.path
src_dir = Path(__file__).resolve().parent.parent
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from Heart.components.model_evaluation import ModelEvaluation
from Heart.utils import load_numpy_array_data
from Heart.logger import logger
from Heart.exception import CustomException

if __name__ == "__main__":
    try:
        logger.info("Executing DVC Stage: Model Evaluation")
        test_arr = load_numpy_array_data("Artifacts/data_transformation/test_transformed.npy")
        model_path = "Artifacts/model_trainer/model.pkl"

        model_evaluation = ModelEvaluation()
        metrics = model_evaluation.initiate_model_evaluation(
            test_array=test_arr,
            model_path=model_path,
            model_name="Heart_Disease_Classifier",
        )
        logger.info(f"DVC Model Evaluation completed. Metrics: {metrics}")
    except Exception as e:
        logger.error(f"Failed DVC Stage Model Evaluation: {str(e)}")
        raise CustomException(e, sys)
