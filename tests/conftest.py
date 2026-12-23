import pytest

from healthpredict.config import DEFAULT_MODEL_PATH, Settings
from healthpredict.model import DiabetesModel
from healthpredict.web import create_app

HIGH_RISK = {"Pregnancies": 6, "Glucose": 190, "BloodPressure": 80, "SkinThickness": 40,
             "Insulin": 300, "BMI": 42.0, "DiabetesPedigreeFunction": 1.2, "Age": 55}
LOW_RISK = {"Pregnancies": 0, "Glucose": 85, "BloodPressure": 66, "SkinThickness": 20,
            "Insulin": 60, "BMI": 22.0, "DiabetesPedigreeFunction": 0.2, "Age": 24}


@pytest.fixture(scope="session")
def model():
    return DiabetesModel.load(DEFAULT_MODEL_PATH)


@pytest.fixture()
def client(model):
    app = create_app(Settings.from_env(), model=model)
    app.testing = True
    return app.test_client()
