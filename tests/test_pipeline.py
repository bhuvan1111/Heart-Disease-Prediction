import os
import pytest
import pandas as pd
from pathlib import Path

from Heart.components.data_ingestion import DataIngestion
from Heart.components.data_transformation import DataTransformation
from Heart.components.model_trainer import ModelTrainer
from Heart.components.model_evaluation import ModelEvaluation
from Heart.pipeline.prediction_pipeline import CustomData, PredictPipeline


def test_data_ingestion():
    data_ingestion = DataIngestion()
    train_path, test_path, raw_path = data_ingestion.initiate_data_ingestion()

    assert Path(train_path).exists()
    assert Path(test_path).exists()
    assert Path(raw_path).exists()

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    assert len(df_train) > 0
    assert len(df_test) > 0
    assert "target" in df_train.columns


def test_data_transformation():
    data_ingestion = DataIngestion()
    train_path, test_path, _ = data_ingestion.initiate_data_ingestion()

    data_transformation = DataTransformation()
    train_arr, test_arr, preprocessor_path = (
        data_transformation.initiate_data_transformation(
            train_path=train_path,
            test_path=test_path,
        )
    )

    assert train_arr.shape[0] > 0
    assert test_arr.shape[0] > 0
    assert Path(preprocessor_path).exists()


def test_model_trainer_and_evaluation():
    data_ingestion = DataIngestion()
    train_path, test_path, _ = data_ingestion.initiate_data_ingestion()

    data_transformation = DataTransformation()
    train_arr, test_arr, _ = data_transformation.initiate_data_transformation(
        train_path=train_path,
        test_path=test_path,
    )

    model_trainer = ModelTrainer()
    best_name, details, model_path = model_trainer.initiate_model_trainer(
        train_array=train_arr,
        test_array=test_arr,
    )

    assert Path(model_path).exists()
    assert details["test_roc_auc"] >= 0.60

    model_evaluation = ModelEvaluation()
    metrics = model_evaluation.initiate_model_evaluation(
        test_array=test_arr,
        model_path=model_path,
        model_name=best_name,
    )

    assert "accuracy" in metrics
    assert "roc_auc" in metrics
    assert metrics["accuracy"] > 0.60


def test_custom_data_and_prediction():
    custom_data = CustomData(
        age=58,
        sex=1,
        cp=2,
        trestbps=140,
        chol=211,
        fbs=1,
        restecg=0,
        thalach=165,
        exang=0,
        oldpeak=0.0,
        slope=2,
        ca=0,
        thal=2,
    )

    df = custom_data.get_data_as_data_frame()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1

    predict_pipeline = PredictPipeline()
    pred_class, pred_prob = predict_pipeline.predict(df)

    assert pred_class in [0, 1]
    assert 0.0 <= pred_prob <= 1.0
