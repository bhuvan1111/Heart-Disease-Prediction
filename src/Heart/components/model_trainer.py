import os
import sys
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from Heart.exception import CustomException
from Heart.logger import logger
from Heart.utils import save_object, evaluate_models, read_yaml


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: Path = Path("Artifacts/model_trainer/model.pkl")


class ModelTrainer:
    """
    Component for training, fine-tuning, evaluating, and selecting best classification model.
    """

    def __init__(self, config_path: str = "params.yaml"):
        self.model_trainer_config = ModelTrainerConfig()
        try:
            self.params = read_yaml(config_path)
        except Exception:
            self.params = {
                "base": {"random_state": 42},
                "model_trainer": {"model_name": "RandomForestClassifier"},
            }

    def initiate_model_trainer(
        self, train_array: np.ndarray, test_array: np.ndarray
    ) -> tuple:
        """
        Trains multiple classifiers, selects the best model, saves it to artifacts directory.
        """
        logger.info(">>> Starting Model Trainer Component <<<")
        try:
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            models = {
                "RandomForestClassifier": RandomForestClassifier(
                    n_estimators=100,
                    max_depth=6,
                    min_samples_split=4,
                    min_samples_leaf=2,
                    random_state=42,
                ),
                "LogisticRegression": LogisticRegression(
                    C=1.0,
                    solver="liblinear",
                    max_iter=500,
                    random_state=42,
                ),
                "GradientBoostingClassifier": GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=3,
                    random_state=42,
                ),
                "SVC": SVC(
                    C=1.0,
                    kernel="rbf",
                    probability=True,
                    random_state=42,
                ),
                "DecisionTreeClassifier": DecisionTreeClassifier(
                    max_depth=5,
                    min_samples_split=4,
                    random_state=42,
                ),
                "KNeighborsClassifier": KNeighborsClassifier(
                    n_neighbors=5,
                    weights="distance",
                ),
                "AdaBoostClassifier": AdaBoostClassifier(
                    n_estimators=50,
                    learning_rate=0.1,
                    random_state=42,
                ),
            }

            hyperparams = {
                "RandomForestClassifier": {
                    "n_estimators": [50, 100, 150],
                    "max_depth": [4, 6, 8, None],
                },
                "LogisticRegression": {
                    "C": [0.01, 0.1, 1.0, 10.0],
                },
                "GradientBoostingClassifier": {
                    "n_estimators": [50, 100],
                    "learning_rate": [0.01, 0.05, 0.1],
                },
                "SVC": {
                    "C": [0.1, 1.0, 10.0],
                    "gamma": ["scale", "auto"],
                },
                "DecisionTreeClassifier": {
                    "max_depth": [3, 5, 7],
                },
                "KNeighborsClassifier": {
                    "n_neighbors": [3, 5, 7, 9],
                },
                "AdaBoostClassifier": {
                    "n_estimators": [30, 50, 100],
                },
            }

            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                params=hyperparams,
            )

            # Select best model based on test ROC-AUC & F1-score
            best_model_name = max(
                model_report,
                key=lambda k: (
                    model_report[k]["test_roc_auc"] + model_report[k]["test_f1"]
                )
                / 2,
            )

            best_model_details = model_report[best_model_name]
            best_model = best_model_details["best_model"]
            best_score = best_model_details["test_roc_auc"]

            logger.info(
                f"Selected Best Model: [{best_model_name}] with ROC-AUC: {best_score:.4f} "
                f"and Test Accuracy: {best_model_details['test_accuracy']:.4f}"
            )

            if best_score < 0.60:
                raise ValueError(
                    f"No suitable model found. Best model score {best_score} is below threshold 0.60"
                )

            # Ensure parent directories exist and save model
            self.model_trainer_config.trained_model_file_path.parent.mkdir(
                parents=True, exist_ok=True
            )
            save_object(
                file_path=str(self.model_trainer_config.trained_model_file_path),
                obj=best_model,
            )

            logger.info(">>> Model Trainer Completed Successfully <<<")

            return (
                best_model_name,
                best_model_details,
                str(self.model_trainer_config.trained_model_file_path),
            )

        except Exception as e:
            logger.error(f"Exception in Model Trainer: {str(e)}")
            raise CustomException(e, sys)
