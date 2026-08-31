from setuptools import find_packages, setup
from typing import List

HYPHEN_E_DOT = "-e ."


def get_requirements(file_path: str) -> List[str]:
    """
    Reads the requirements file and returns a clean list of requirements.
    """
    requirements = []
    with open(file_path, "r", encoding="utf-8") as file_obj:
        requirements = file_obj.readlines()
        requirements = [req.replace("\n", "").strip() for req in requirements]

        if HYPHEN_E_DOT in requirements:
            requirements.remove(HYPHEN_E_DOT)

    return [req for req in requirements if req and not req.startswith("#")]


setup(
    name="HeartDiseasePrediction",
    version="0.0.1",
    author="Data Science & ML Team",
    author_email="contact@datascience.org",
    description="Production-Ready End-to-End Machine Learning System for Heart Disease Prediction",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=get_requirements("requirements.txt"),
)
