import sys
from Heart.exception import CustomException
from Heart.logger import logger
from Heart.components.data_ingestion import DataIngestion
from Heart.components.data_transformation import DataTransformation
from Heart.components.model_trainer import ModelTrainer
from Heart.components.model_evaluation import ModelEvaluation


class TrainingPipeline:
    """
    Orchestrates the complete Machine Learning training lifecycle:
    Ingestion -> Transformation -> Model Training -> Model Evaluation.
    """

    def __init__(self, config_path: str = "params.yaml"):
        self.config_path = config_path

    def run_pipeline(self):
        """
        Executes all training pipeline stages sequentially.
        """
        try:
            logger.info("==================================================")
            logger.info("Starting Full Heart Disease Training Pipeline")
            logger.info("==================================================")

            # Stage 1: Data Ingestion
            data_ingestion = DataIngestion(config_path=self.config_path)
            train_data_path, test_data_path, raw_data_path = (
                data_ingestion.initiate_data_ingestion()
            )

            # Stage 2: Data Transformation
            data_transformation = DataTransformation(config_path=self.config_path)
            train_arr, test_arr, preprocessor_path = (
                data_transformation.initiate_data_transformation(
                    train_path=train_data_path,
                    test_path=test_data_path,
                )
            )

            # Stage 3: Model Trainer
            model_trainer = ModelTrainer(config_path=self.config_path)
            best_model_name, best_model_details, model_path = (
                model_trainer.initiate_model_trainer(
                    train_array=train_arr,
                    test_array=test_arr,
                )
            )

            # Stage 4: Model Evaluation
            model_evaluation = ModelEvaluation(config_path=self.config_path)
            evaluation_metrics = model_evaluation.initiate_model_evaluation(
                test_array=test_arr,
                model_path=model_path,
                model_name=best_model_name,
            )

            logger.info("==================================================")
            logger.info("Training Pipeline Completed Successfully!")
            logger.info(f"Selected Best Model: {best_model_name}")
            logger.info(f"Test Accuracy: {evaluation_metrics['accuracy'] * 100:.2f}%")
            logger.info(f"ROC-AUC: {evaluation_metrics['roc_auc']:.4f}")
            logger.info(f"F1-Score: {evaluation_metrics['f1_score']:.4f}")
            logger.info("==================================================")

            return evaluation_metrics

        except Exception as e:
            logger.error(f"Error occurred in training pipeline: {str(e)}")
            raise CustomException(e, sys)


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run_pipeline()
