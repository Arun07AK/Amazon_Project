"""The dashboard must give an order the same prediction as the training pipeline."""

import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
LABELS = ["On-Time", "At-Risk", "Delayed"]

sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def data():
    """The committed dataset, and the scaled test rows the pipeline made from it."""
    processed = pd.read_csv(PROCESSED / "processed_data.csv")
    X_train = pd.read_csv(PROCESSED / "X_train.csv")
    y_train = pd.read_csv(PROCESSED / "y_train.csv").to_numpy().ravel()
    X_test = pd.read_csv(PROCESSED / "X_test.csv")
    return processed, X_train, y_train, X_test


@pytest.fixture(scope="module")
def model(data):
    """A small model of the same kind as the real one, which is not in the repository."""
    _, X_train, y_train, _ = data
    return XGBClassifier(n_estimators=20, max_depth=6, random_state=42, n_jobs=1).fit(X_train, y_train)


@pytest.fixture(scope="module")
def held_out_orders(data):
    """The orders behind X_test, as they were before scaling."""
    from sklearn.model_selection import train_test_split

    processed = data[0]
    return train_test_split(processed, test_size=0.2, random_state=42, stratify=processed["delivery_status"])[1]


def test_new_orders_are_prepared_like_the_training_data(data, model, held_out_orders):
    from data_preprocessing import OrderPreprocessor

    processed, _, _, X_test = data
    inputs = ["agent_age", "agent_rating", "distance_km", "day_of_week", "month", "order_hour",
              "pickup_delay_mins", "weather", "traffic", "vehicle", "area", "category"]
    preprocessor = OrderPreprocessor(processed)

    prepared = preprocessor.scale(preprocessor.features(held_out_orders[inputs]))

    assert list(prepared.columns) == list(X_test.columns)
    np.testing.assert_allclose(prepared.to_numpy(dtype=float), X_test.to_numpy(dtype=float), atol=1e-9)
    np.testing.assert_array_equal(model.predict(prepared), model.predict(X_test))


def test_unknown_category_is_refused(data, held_out_orders):
    from data_preprocessing import OrderPreprocessor

    order = held_out_orders.head(1).assign(weather="Snow")
    with pytest.raises(ValueError):
        OrderPreprocessor(data[0]).features(order)


@pytest.fixture
def predict_page(tmp_path, monkeypatch, model):
    """The real dashboard on its prediction page, with the small model as the trained one."""
    (tmp_path / "data").mkdir()
    shutil.copytree(PROCESSED, tmp_path / "data" / "processed")
    (tmp_path / "models").mkdir()
    joblib.dump(model, tmp_path / "models" / "best_model.joblib")
    joblib.dump({"model_name": "XGBoost", "cv_score": 0.5}, tmp_path / "models" / "model_info.joblib")
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120).run()
    page = next(option for option in app.sidebar.radio[0].options if "Predict" in option)
    app.sidebar.radio[0].set_value(page).run()
    return app


def test_dashboard_shows_the_pipeline_prediction(predict_page, data, model, held_out_orders):
    X_test = data[3]
    on_page = ((held_out_orders["pickup_delay_mins"] == 0) & held_out_orders["distance_km"].between(0.1, 50)
               & held_out_orders["agent_age"].between(18, 60) & (held_out_orders["agent_rating"] <= 5)
               & held_out_orders["category"].isin(["Electronics", "Clothing", "Sports", "Cosmetics", "Toys",
                                               "Grocery", "Books", "Kitchen", "Home", "Shoes"]))
    expected = pd.Series(model.predict(X_test), index=held_out_orders.index)[on_page]
    # Four orders of each predicted class
    chosen = pd.concat([expected[expected == label].head(4) for label in range(3)])
    assert len(chosen) == 12

    shown = []
    for i in chosen.index:
        order = held_out_orders.loc[i]
        widgets = {
            "Agent Age": int(order["agent_age"]),
            "Agent Rating": float(order["agent_rating"]),
            "Distance (km)": float(order["distance_km"]),
            "Order Hour": int(order["order_hour"]),
            "Weather": order["weather"],
            "Traffic": order["traffic"],
            "Vehicle Type": order["vehicle"],
            "Area Type": order["area"],
            "Product Category": order["category"],
            "Day of Week": int(order["day_of_week"]),
            "Month": int(order["month"]),
            "Weekend Delivery": bool(order["is_weekend"]),
            "Rush Hour (8-10 AM or 5-7 PM)": bool(order["is_rush_hour"]),
        }
        page = predict_page
        for widget in [*page.main.slider, *page.main.selectbox, *page.main.checkbox]:
            widget.set_value(widgets[widget.label])
        page.main.button[0].click().run()
        assert not page.exception
        result = next(m.value for m in page.markdown if "Predicted Status" in m.value)
        shown.append(next(label for label in LABELS if f"Predicted Status: {label}" in result))

    assert shown == [LABELS[label] for label in chosen]
