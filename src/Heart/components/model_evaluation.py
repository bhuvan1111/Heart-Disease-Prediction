import os
import sys
import json
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CI environments
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
import mlflow
import mlflow.sklearn

from Heart.exception import CustomException
from Heart.logger import logger
from Heart.utils import load_object, save_json, read_yaml


@dataclass
class ModelEvaluationConfig:
    metrics_file_path: Path = Path("Artifacts/model_evaluation/metrics.json")
    confusion_matrix_path: Path = Path(
        "Artifacts/model_evaluation/confusion_matrix.png"
    )
    roc_curve_path: Path = Path("Artifacts/model_evaluation/roc_curve.png")


class ModelEvaluation:
    """
    Component for evaluating trained model, computing metrics, and logging to MLflow.
    """

    def __init__(self, config_path: str = "params.yaml"):
        self.evaluation_config = ModelEvaluationConfig()
        try:
            self.params = read_yaml(config_path)
        except Exception:
            self.params = {
                "model_evaluation": {
                    "mlflow_experiment_name": "Heart-Disease-Prediction"
                }
            }

    def initiate_model_evaluation(
        self,
        test_array: np.ndarray,
        model_path: str,
        model_name: str = "Classifier",
    ) -> dict:
        """
        Calculates classification metrics, logs tracking to MLflow, and generates evaluation artifacts.
        """
        logger.info(">>> Starting Model Evaluation Component <<<")
        try:
            X_test, y_test = test_array[:, :-1], test_array[:, -1]
            model = load_object(model_path)

            logger.info("Generating predictions on test dataset")
            y_pred = model.predict(X_test)

            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                y_proba = model.decision_function(X_test)
            else:
                y_proba = y_pred

            # Calculate classification metrics
            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            auc = float(roc_auc_score(y_test, y_proba))
            cm = confusion_matrix(y_test, y_pred).tolist()

            metrics = {
                "model_name": model_name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(auc, 4),
                "confusion_matrix": cm,
            }

            logger.info(f"Evaluation Metrics: {json.dumps(metrics, indent=2)}")

            # Create artifacts directory
            self.evaluation_config.metrics_file_path.parent.mkdir(
                parents=True, exist_ok=True
            )

            # Save metrics JSON
            save_json(str(self.evaluation_config.metrics_file_path), metrics)

            # Generate and save Confusion Matrix Plot
            plt.figure(figsize=(6, 5))
            sns.heatmap(
                np.array(cm),
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["No Disease (0)", "Disease (1)"],
                yticklabels=["No Disease (0)", "Disease (1)"],
            )
            plt.title(f"Confusion Matrix - {model_name}")
            plt.ylabel("Actual")
            plt.xlabel("Predicted")
            plt.tight_layout()
            plt.savefig(self.evaluation_config.confusion_matrix_path)
            plt.close()

            # Generate and save ROC Curve Plot
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            plt.figure(figsize=(6, 5))
            plt.plot(
                fpr,
                tpr,
                color="crimson",
                lw=2,
                label=f"ROC curve (AUC = {auc:.3f})",
            )
            plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve - {model_name}")
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(self.evaluation_config.roc_curve_path)
            plt.close()

            # MLflow Tracking
            experiment_name = self.params.get("model_evaluation", {}).get(
                "mlflow_experiment_name", "Heart-Disease-Prediction"
            )

            mlflow.set_experiment(experiment_name)

            with mlflow.start_run(run_name=f"Run_{model_name}"):
                # Log model parameters
                if hasattr(model, "get_params"):
                    params_to_log = {
                        k: v
                        for k, v in model.get_params().items()
                        if isinstance(v, (int, float, str, bool))
                    }
                    mlflow.log_params(params_to_log)

                # Log metrics
                mlflow.log_metric("accuracy", acc)
                mlflow.log_metric("precision", prec)
                mlflow.log_metric("recall", rec)
                mlflow.log_metric("f1_score", f1)
                mlflow.log_metric("roc_auc", auc)

                # Log plots, metrics, and model artifact
                mlflow.log_artifact(str(self.evaluation_config.metrics_file_path))
                mlflow.log_artifact(str(self.evaluation_config.confusion_matrix_path))
                mlflow.log_artifact(str(self.evaluation_config.roc_curve_path))
                mlflow.log_artifact(model_path)

                # Attempt sklearn model flavor logging with cloudpickle serialization
                try:
                    mlflow.sklearn.log_model(
                        sk_model=model,
                        artifact_path="model",
                        serialization_format="cloudpickle",
                    )
                except Exception as log_err:
                    logger.warning(
                        f"Standard sklearn log_model notice: {log_err}. Artifact file logged directly."
                    )

                logger.info(
                    f"MLflow Run successfully logged under experiment: {experiment_name}"
                )

            logger.info(">>> Model Evaluation Completed Successfully <<<")
            return metrics

        except Exception as e:
            logger.error(f"Exception in Model Evaluation: {str(e)}")
            raise CustomException(e, sys)
