import os
import sys
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, Any

from Heart.exception import CustomException
from Heart.logger import logger
from Heart.utils import load_object


class PredictPipeline:
    """
    Pipeline for loading serialized preprocessor and model artifacts to make inference.
    """

    def __init__(
        self,
        model_path: str = "Artifacts/model_trainer/model.pkl",
        preprocessor_path: str = "Artifacts/data_transformation/preprocessor.pkl",
    ):
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)

    def predict(self, features: pd.DataFrame) -> Tuple[int, float]:
        """
        Transforms raw input features and runs model prediction.
        Returns:
            prediction (int): 0 for No Heart Disease, 1 for Heart Disease Detected.
            probability (float): Confidence score (0.0 to 1.0) of heart disease presence.
        """
        try:
            logger.info("Executing prediction pipeline")
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained model artifact not found at: {self.model_path}"
                )
            if not self.preprocessor_path.exists():
                raise FileNotFoundError(
                    f"Preprocessor artifact not found at: {self.preprocessor_path}"
                )

            preprocessor = load_object(str(self.preprocessor_path))
            model = load_object(str(self.model_path))

            logger.info(f"Input features dataframe shape: {features.shape}")
            data_scaled = preprocessor.transform(features)

            preds = model.predict(data_scaled)
            pred_class = int(preds[0])

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(data_scaled)
                pred_prob = float(probabilities[0][1])
            else:
                pred_prob = 1.0 if pred_class == 1 else 0.0

            logger.info(
                f"Prediction result: Class={pred_class}, Risk Probability={pred_prob:.4f}"
            )
            return pred_class, pred_prob

        except Exception as e:
            logger.error(f"Error in prediction pipeline: {str(e)}")
            raise CustomException(e, sys)


class CustomData:
    """
    Maps user interface or API inputs to structured DataFrame matching model requirements.
    """

    def __init__(
        self,
        age: float,
        sex: int,
        cp: int,
        trestbps: float,
        chol: float,
        fbs: int,
        restecg: int,
        thalach: float,
        exang: int,
        oldpeak: float,
        slope: int,
        ca: int,
        thal: int,
    ):
        self.age = float(age)
        self.sex = int(sex)
        self.cp = int(cp)
        self.trestbps = float(trestbps)
        self.chol = float(chol)
        self.fbs = int(fbs)
        self.restecg = int(restecg)
        self.thalach = float(thalach)
        self.exang = int(exang)
        self.oldpeak = float(oldpeak)
        self.slope = int(slope)
        self.ca = int(ca)
        self.thal = int(thal)

    def get_data_as_data_frame(self) -> pd.DataFrame:
        """
        Converts the patient attributes into a Pandas DataFrame.
        """
        try:
            custom_data_input_dict: Dict[str, Any] = {
                "age": [self.age],
                "sex": [self.sex],
                "cp": [self.cp],
                "trestbps": [self.trestbps],
                "chol": [self.chol],
                "fbs": [self.fbs],
                "restecg": [self.restecg],
                "thalach": [self.thalach],
                "exang": [self.exang],
                "oldpeak": [self.oldpeak],
                "slope": [self.slope],
                "ca": [self.ca],
                "thal": [self.thal],
            }

            df = pd.DataFrame(custom_data_input_dict)
            logger.info(
                f"Generated input dataframe with columns: {list(df.columns)}"
            )
            return df

        except Exception as e:
            logger.error(f"Error converting custom data to dataframe: {str(e)}")
            raise CustomException(e, sys)
