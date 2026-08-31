import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from Heart.exception import CustomException
from Heart.logger import logger
from Heart.utils import save_object, save_numpy_array_data, read_yaml


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: Path = Path(
        "Artifacts/data_transformation/preprocessor.pkl"
    )
    train_transformed_path: Path = Path(
        "Artifacts/data_transformation/train_transformed.npy"
    )
    test_transformed_path: Path = Path(
        "Artifacts/data_transformation/test_transformed.npy"
    )


class DataTransformation:
    """
    Component for data preprocessing, imputation, scaling, and feature transformation.
    """

    def __init__(self, config_path: str = "params.yaml"):
        self.data_transformation_config = DataTransformationConfig()
        try:
            self.params = read_yaml(config_path)
        except Exception:
            self.params = {
                "base": {"target_column": "target"},
                "data_transformation": {
                    "imputation_strategy_num": "median",
                    "scaling": "standard",
                },
            }

    def get_data_transformer_object(self) -> ColumnTransformer:
        """
        Creates and returns a scikit-learn ColumnTransformer preprocessing object.
        """
        try:
            logger.info("Building data transformation preprocessor pipeline")

            # Numerical continuous features
            numerical_columns = ["age", "trestbps", "chol", "thalach", "oldpeak"]
            # Categorical & discrete binary/ordinal features
            categorical_columns = [
                "sex",
                "cp",
                "fbs",
                "restecg",
                "exang",
                "slope",
                "ca",
                "thal",
            ]

            num_imputer_strategy = self.params.get("data_transformation", {}).get(
                "imputation_strategy_num", "median"
            )

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy=num_imputer_strategy)),
                    ("scaler", StandardScaler()),
                ]
            )

            cat_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("scaler", StandardScaler(with_mean=False)),
                ]
            )

            logger.info(f"Numerical columns: {numerical_columns}")
            logger.info(f"Categorical / Discrete columns: {categorical_columns}")

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_columns),
                    ("cat_pipeline", cat_pipeline, categorical_columns),
                ],
                remainder="passthrough",
            )

            return preprocessor

        except Exception as e:
            logger.error(f"Error in creating transformer pipeline: {str(e)}")
            raise CustomException(e, sys)

    def initiate_data_transformation(
        self, train_path: str, test_path: str
    ) -> tuple:
        """
        Fits preprocessor on training data, transforms train and test sets, and serializes objects.
        """
        logger.info(">>> Starting Data Transformation Component <<<")
        try:
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
            logger.info("Loaded train and test dataframes for transformation")

            target_column = self.params.get("base", {}).get(
                "target_column", "target"
            )

            if target_column not in train_df.columns:
                raise ValueError(
                    f"Target column '{target_column}' missing in training data"
                )

            # Separate features and target
            input_feature_train_df = train_df.drop(columns=[target_column], axis=1)
            target_feature_train_df = train_df[target_column]

            input_feature_test_df = test_df.drop(columns=[target_column], axis=1)
            target_feature_test_df = test_df[target_column]

            logger.info("Obtaining preprocessor pipeline object")
            preprocessing_obj = self.get_data_transformer_object()

            logger.info("Applying preprocessing pipeline on training and testing data")
            input_feature_train_arr = preprocessing_obj.fit_transform(
                input_feature_train_df
            )
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            # Combine transformed features with targets
            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            test_arr = np.c_[
                input_feature_test_arr, np.array(target_feature_test_df)
            ]

            # Save transformed arrays
            save_numpy_array_data(
                str(self.data_transformation_config.train_transformed_path),
                train_arr,
            )
            save_numpy_array_data(
                str(self.data_transformation_config.test_transformed_path),
                test_arr,
            )

            # Save serialized preprocessor
            save_object(
                file_path=str(
                    self.data_transformation_config.preprocessor_obj_file_path
                ),
                obj=preprocessing_obj,
            )

            logger.info(">>> Data Transformation Completed Successfully <<<")

            return (
                train_arr,
                test_arr,
                str(self.data_transformation_config.preprocessor_obj_file_path),
            )

        except Exception as e:
            logger.error(f"Exception in Data Transformation: {str(e)}")
            raise CustomException(e, sys)
