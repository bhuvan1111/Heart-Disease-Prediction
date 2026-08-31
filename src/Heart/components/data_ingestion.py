import os
import sys
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from sklearn.model_selection import train_test_split

from Heart.exception import CustomException
from Heart.logger import logger
from Heart.utils import read_yaml


@dataclass
class DataIngestionConfig:
    raw_data_path: Path = Path("Artifacts/data_ingestion/raw.csv")
    train_data_path: Path = Path("Artifacts/data_ingestion/train.csv")
    test_data_path: Path = Path("Artifacts/data_ingestion/test.csv")


class DataIngestion:
    """
    Component for reading raw dataset and splitting into train and test datasets.
    """

    def __init__(self, config_path: str = "params.yaml"):
        self.ingestion_config = DataIngestionConfig()
        try:
            self.params = read_yaml(config_path)
        except Exception:
            self.params = {
                "base": {"target_column": "target", "random_state": 42},
                "data_ingestion": {
                    "raw_data_path": "data/heart.csv",
                    "test_size": 0.2,
                    "stratify": True,
                },
            }

    def initiate_data_ingestion(self) -> tuple:
        """
        Executes data ingestion process: reads data, splits train/test, and saves artifacts.
        """
        logger.info(">>> Starting Data Ingestion Component <<<")
        try:
            source_path = self.params.get("data_ingestion", {}).get(
                "raw_data_path", "data/heart.csv"
            )
            test_size = self.params.get("data_ingestion", {}).get("test_size", 0.2)
            random_state = self.params.get("base", {}).get("random_state", 42)
            target_col = self.params.get("base", {}).get("target_column", "target")

            logger.info(f"Reading dataset from source: {source_path}")
            df = pd.read_csv(source_path)
            logger.info(f"Dataset loaded with shape: {df.shape}")

            # Ensure parent directories exist
            self.ingestion_config.raw_data_path.parent.mkdir(parents=True, exist_ok=True)

            # Save raw dataset artifact
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)
            logger.info(f"Saved raw data artifact at: {self.ingestion_config.raw_data_path}")

            # Train-Test Split with stratification
            stratify_col = df[target_col] if target_col in df.columns else None
            train_set, test_set = train_test_split(
                df,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify_col,
            )

            train_set.to_csv(
                self.ingestion_config.train_data_path, index=False, header=True
            )
            test_set.to_csv(
                self.ingestion_config.test_data_path, index=False, header=True
            )

            logger.info(f"Train dataset saved: {self.ingestion_config.train_data_path} (Shape: {train_set.shape})")
            logger.info(f"Test dataset saved: {self.ingestion_config.test_data_path} (Shape: {test_set.shape})")
            logger.info(">>> Data Ingestion Completed Successfully <<<")

            return (
                str(self.ingestion_config.train_data_path),
                str(self.ingestion_config.test_data_path),
                str(self.ingestion_config.raw_data_path),
            )

        except Exception as e:
            logger.error(f"Exception occurred in Data Ingestion: {str(e)}")
            raise CustomException(e, sys)
