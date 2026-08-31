import os
import sys
import json
import yaml
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV

from Heart.exception import CustomException
from Heart.logger import logger


def read_yaml(file_path: str) -> Dict[str, Any]:
    """
    Reads a YAML file and returns contents as a dictionary.
    """
    try:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"YAML file not found at: {file_path}")
        with open(path, "r", encoding="utf-8") as yaml_file:
            content = yaml.safe_load(yaml_file)
            logger.info(f"Loaded YAML file successfully from: {file_path}")
            return content
    except Exception as e:
        raise CustomException(e, sys)


def save_object(file_path: str, obj: Any) -> None:
    """
    Serializes and saves a Python object to disk using joblib.
    """
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, path)
        logger.info(f"Saved object successfully at: {file_path}")
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path: str) -> Any:
    """
    Loads a serialized object from disk using joblib.
    """
    try:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Object file not found at: {file_path}")
        obj = joblib.load(path)
        logger.info(f"Loaded object successfully from: {file_path}")
        return obj
    except Exception as e:
        raise CustomException(e, sys)


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    """
    Saves a numpy array to a file.
    """
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, array)
        logger.info(f"Saved numpy array at: {file_path}")
    except Exception as e:
        raise CustomException(e, sys)


def load_numpy_array_data(file_path: str) -> np.ndarray:
    """
    Loads a numpy array from a file.
    """
    try:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Numpy array file not found at: {file_path}")
        return np.load(path)
    except Exception as e:
        raise CustomException(e, sys)


def save_json(file_path: str, data: Dict[str, Any]) -> None:
    """
    Saves dictionary data to a JSON file.
    """
    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        logger.info(f"Saved JSON file at: {file_path}")
    except Exception as e:
        raise CustomException(e, sys)


def load_json(file_path: str) -> Dict[str, Any]:
    """
    Loads a JSON file as dictionary.
    """
    try:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found at: {file_path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models: Dict[str, Any],
    params: Dict[str, Any] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Trains and evaluates multiple classification models with optional hyperparameter tuning.
    Returns a dictionary with comprehensive performance metrics for each model.
    """
    try:
        report = {}
        for model_name, model in models.items():
            logger.info(f"Training and tuning model: {model_name}")

            param_grid = params.get(model_name, {}) if params else {}

            if param_grid:
                gs = GridSearchCV(
                    estimator=model,
                    param_grid=param_grid,
                    cv=5,
                    n_jobs=-1,
                    scoring="roc_auc",
                )
                gs.fit(X_train, y_train)
                best_model = gs.best_estimator_
            else:
                model.fit(X_train, y_train)
                best_model = model

            # Predictions
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)

            if hasattr(best_model, "predict_proba"):
                y_test_proba = best_model.predict_proba(X_test)[:, 1]
            elif hasattr(best_model, "decision_function"):
                y_test_proba = best_model.decision_function(X_test)
            else:
                y_test_proba = y_test_pred

            train_accuracy = accuracy_score(y_train, y_train_pred)
            test_accuracy = accuracy_score(y_test, y_test_pred)
            test_precision = precision_score(y_test, y_test_pred, zero_division=0)
            test_recall = recall_score(y_test, y_test_pred, zero_division=0)
            test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
            test_roc_auc = roc_auc_score(y_test, y_test_proba)

            report[model_name] = {
                "best_model": best_model,
                "train_accuracy": float(train_accuracy),
                "test_accuracy": float(test_accuracy),
                "test_precision": float(test_precision),
                "test_recall": float(test_recall),
                "test_f1": float(test_f1),
                "test_roc_auc": float(test_roc_auc),
            }

            logger.info(
                f"Model [{model_name}] - Accuracy: {test_accuracy:.4f}, "
                f"F1-Score: {test_f1:.4f}, ROC-AUC: {test_roc_auc:.4f}"
            )

        return report
    except Exception as e:
        raise CustomException(e, sys)
