# Reproducing model selection

```mermaid
flowchart TD
  A["Flask benchmark request"] --> B["Shared split"]
  B["Shared split"] --> C["Cross-validation on training rows"]
  C["Cross-validation on training rows"] --> D["Held-out evaluation"]
```

[flask_project/app.py](flask_project/app.py) · [flask_project/model.py](flask_project/model.py) · [tests/test_model_bundle.py](tests/test_model_bundle.py)

Follow /api/benchmark to benchmark and _evaluate_model. The selected classifier depends on the runtime. Check the environment before changing a failing model expectation.

## Reproduce the check

Run from the repository root after installing the project dependencies.

```sh
python -c "import sklearn; print(sklearn.__version__)"
python -m pytest -q
```

The Linux Python 3.12 run passed all 99 tests with scikit-learn 1.9.0. With 1.8.0 eight tests failed, including model selection and calibration checks. These tests check reproducibility on repository data. They cannot predict outcomes at another institution.
