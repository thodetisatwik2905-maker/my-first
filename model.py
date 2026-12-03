import csv
from pathlib import Path

import numpy as np


DATASET_PATH = Path(__file__).with_name("dataset.csv")
FEATURE_COLUMNS = ("Age", "Storage")
TARGET_COLUMN = "Price"


class PhonePriceModel:
    """Linear regression models trained on the configured phone-price CSV."""

    def __init__(self, dataset_path: Path = DATASET_PATH) -> None:
        required_columns = {*FEATURE_COLUMNS, TARGET_COLUMN, "Data_Source"}
        with dataset_path.open("r", newline="", encoding="utf-8-sig") as dataset_file:
            reader = csv.DictReader(dataset_file)
            columns = set(reader.fieldnames or ())
            missing_columns = required_columns.difference(columns)
            if missing_columns:
                missing = ", ".join(sorted(missing_columns))
                raise ValueError(f"Dataset is missing required columns: {missing}")
            rows = list(reader)

        if len(rows) < 3:
            raise ValueError("Dataset must contain at least three training rows.")

        try:
            features = np.array(
                [
                    [float(row[column]) for column in FEATURE_COLUMNS]
                    for row in rows
                ],
                dtype=float,
            )
            prices = np.array(
                [float(row[TARGET_COLUMN]) for row in rows], dtype=float
            )
        except (TypeError, ValueError) as error:
            raise ValueError("Dataset features and prices must be numeric.") from error
        if not np.isfinite(features).all() or not np.isfinite(prices).all():
            raise ValueError("Dataset features and prices must all be finite numbers.")
        if (features < 0).any() or (prices < 0).any():
            raise ValueError("Dataset ages, storage, and prices cannot be negative.")

        self.is_demo_data = any(
            "DEMO" in row["Data_Source"].upper() for row in rows
        )
        self.data_source = (
            "synthetic_demo_dataset" if self.is_demo_data else "configured_dataset"
        )
        self.features = features
        self.prices = prices

        self.feature_mean = features.mean(axis=0)
        self.feature_scale = features.std(axis=0)
        self.feature_scale[self.feature_scale == 0] = 1.0
        standardized_features = (features - self.feature_mean) / self.feature_scale

        self.price_mean = float(prices.mean())
        self.price_scale = float(prices.std())
        if self.price_scale == 0:
            self.price_scale = 1.0
        standardized_prices = (prices - self.price_mean) / self.price_scale
        design_matrix = np.column_stack(
            (np.ones(len(standardized_features)), standardized_features)
        )

        # The pseudoinverse also handles datasets with redundant feature columns.
        self.normal_equation_weights = (
            np.linalg.pinv(design_matrix) @ standardized_prices
        )
        self.gradient_descent_weights = self._fit_gradient_descent(
            design_matrix, standardized_prices
        )

    @staticmethod
    def _fit_gradient_descent(
        design_matrix: np.ndarray,
        standardized_prices: np.ndarray,
        learning_rate: float = 0.05,
        iterations: int = 5000,
    ) -> np.ndarray:
        weights = np.zeros(design_matrix.shape[1], dtype=float)
        row_count = len(standardized_prices)

        for _ in range(iterations):
            errors = design_matrix @ weights - standardized_prices
            gradient = (2.0 / row_count) * (design_matrix.T @ errors)
            weights -= learning_rate * gradient

        return weights

    def _predict_with_weights(
        self, age: float, storage: float, weights: np.ndarray
    ) -> float:
        features = np.array([age, storage], dtype=float)
        standardized_features = (features - self.feature_mean) / self.feature_scale
        design_row = np.concatenate(([1.0], standardized_features))
        standardized_price = float(design_row @ weights)
        return self.price_mean + self.price_scale * standardized_price

    def predict(self, age: float, storage: float) -> dict[str, int]:
        normal_price = self._predict_with_weights(
            age, storage, self.normal_equation_weights
        )
        gradient_price = self._predict_with_weights(
            age, storage, self.gradient_descent_weights
        )
        normal_rounded = round(normal_price)
        gradient_rounded = round(gradient_price)

        return {
            "normal_equation_price": normal_rounded,
            "gradient_descent_price": gradient_rounded,
            "estimated_price": round((normal_price + gradient_price) / 2),
            "difference": abs(normal_rounded - gradient_rounded),
        }

    def compare(self) -> dict[str, float]:
        normal_errors = [
            abs(
                self._predict_with_weights(age, storage, self.normal_equation_weights)
                - actual
            )
            for (age, storage), actual in zip(self.features, self.prices)
        ]
        gradient_errors = [
            abs(
                self._predict_with_weights(
                    age, storage, self.gradient_descent_weights
                )
                - actual
            )
            for (age, storage), actual in zip(self.features, self.prices)
        ]
        return {
            "normal_equation_mae": round(float(np.mean(normal_errors)), 2),
            "gradient_descent_mae": round(float(np.mean(gradient_errors)), 2),
        }

    def analytics(self) -> dict[str, list[dict[str, int | float | str]]]:
        age_values = sorted(set(self.features[:, 0]))
        storage_values = sorted(set(self.features[:, 1]))
        counts, edges = np.histogram(self.prices, bins=5)

        return {
            "age_vs_price": [
                {
                    "age": float(age),
                    "price": round(
                        float(np.mean(self.prices[self.features[:, 0] == age]))
                    ),
                }
                for age in age_values
            ],
            "storage_vs_price": [
                {
                    "storage": int(storage),
                    "price": round(
                        float(np.mean(self.prices[self.features[:, 1] == storage]))
                    ),
                }
                for storage in storage_values
            ],
            "price_distribution": [
                {
                    "range": (
                        f"₹{round(edges[index] / 1000)}k–"
                        f"₹{round(edges[index + 1] / 1000)}k"
                    ),
                    "count": int(count),
                }
                for index, count in enumerate(counts)
            ],
        }


price_model = PhonePriceModel()
