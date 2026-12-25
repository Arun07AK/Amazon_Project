import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from explainability import delayed_class_values, importance_table


def test_importance_stays_with_its_feature():
    """The table used to give each feature the numbers of another one."""
    names = ["age", "rating", "distance", "weekend"]
    # 5 orders x 4 features x 3 classes. Only the Delayed class (2) counts here.
    values = np.full((5, 4, 3), 9.0)
    values[:, :, 2] = [0.1, -0.7, 0.4, 0.0]
    model_importances = [0.2, 0.3, 0.4, 0.1]

    for shap_values in (values, [values[:, :, c] for c in range(3)]):
        table = importance_table(delayed_class_values(shap_values), names, model_importances)

        assert table["Feature"].tolist() == ["rating", "distance", "age", "weekend"]
        np.testing.assert_allclose(table["SHAP_Importance"], [0.7, 0.4, 0.1, 0.0])
        assert table["Model_Importance"].tolist() == [0.3, 0.4, 0.2, 0.1]
