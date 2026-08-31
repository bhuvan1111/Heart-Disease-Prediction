"""
Project Template Generator for Heart Disease Prediction
Automatically scaffolds the complete directory and file structure.
"""

import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="[%(asctime)s]: %(message)s:")

project_name = "Heart"

list_of_files = [
    ".github/workflows/ci.yml",
    ".dvc/.gitignore",
    f"src/{project_name}/__init__.py",
    f"src/{project_name}/components/__init__.py",
    f"src/{project_name}/components/data_ingestion.py",
    f"src/{project_name}/components/data_transformation.py",
    f"src/{project_name}/components/model_trainer.py",
    f"src/{project_name}/components/model_evaluation.py",
    f"src/{project_name}/pipeline/__init__.py",
    f"src/{project_name}/pipeline/training_pipeline.py",
    f"src/{project_name}/pipeline/prediction_pipeline.py",
    f"src/{project_name}/data_ingestion.py",
    f"src/{project_name}/data_transformation.py",
    f"src/{project_name}/model_trainer.py",
    f"src/{project_name}/model_evaluation.py",
    f"src/{project_name}/exception.py",
    f"src/{project_name}/logger.py",
    f"src/{project_name}/utils.py",
    "Notebook_Experiments/EDA.ipynb",
    "Notebook_Experiments/Model_Experimentation.ipynb",
    "Notebook_Experiments/Model_Comparison.ipynb",
    "templates/index.html",
    "static/style.css",
    "Artifacts/.gitkeep",
    "data/heart.csv",
    ".dvcignore",
    ".gitignore",
    "Dockerfile",
    "LICENSE",
    "README.md",
    "app.py",
    "dvc.yaml",
    "params.yaml",
    "requirements.txt",
    "setup.py",
]

def create_project_structure():
    for filepath in list_of_files:
        filepath = Path(filepath)
        filedir, filename = os.path.split(filepath)

        if filedir != "":
            os.makedirs(filedir, exist_ok=True)
            logging.info(f"Created directory: {filedir} for file: {filename}")

        if (not os.path.exists(filepath)) or (os.path.getsize(filepath) == 0):
            with open(filepath, "w") as f:
                pass
            logging.info(f"Created empty file: {filepath}")
        else:
            logging.info(f"File already exists: {filepath}")

if __name__ == "__main__":
    create_project_structure()
