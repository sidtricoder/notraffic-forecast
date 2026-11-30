import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.pca_poly_enet import build


def test_pipeline_orders_pca_before_polynomial_expansion_and_fits():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=[f"x{i}" for i in range(6)])
    y = 2 * X.x0 - X.x1 + 0.2 * X.x2**2
    model = build({"degree": 2, "l1": 1.0, "l2": 0.001}).fit(X, y)
    assert list(model.named_steps) == ["scale_in", "pca", "poly", "scale", "model"]
    assert isinstance(model.named_steps["pca"], PCA)
    assert isinstance(model.named_steps["poly"], PolynomialFeatures)
    assert model.named_steps["pca"].n_components_ <= X.shape[1]
    assert model.named_steps["poly"].n_output_features_ == model.named_steps["pca"].n_components_ * (model.named_steps["pca"].n_components_ + 3) // 2
    assert np.isfinite(model.predict(X)).all()


def test_pipeline_rejects_degrees_above_two():
    try:
        build({"degree": 3, "l1": 1.0, "l2": 0.001})
    except ValueError:
        pass
    else:
        raise AssertionError("degree 3 must be rejected")
