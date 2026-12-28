import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from returnguard.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)
from returnguard.entity.config_entity import DataTransformationConfig
from returnguard.utils.common import save_json, save_object
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger


class DataTransformation:
    """Feature engineering, stratified splitting, and preprocessing pipeline builder."""

    def __init__(
        self,
        config: DataTransformationConfig,
        ingestion_artifact: DataIngestionArtifact,
        validation_artifact: DataValidationArtifact,
    ) -> None:
        self.config = config
        self.ingestion_artifact = ingestion_artifact
        self.validation_artifact = validation_artifact

    @staticmethod
    def engineer_features(
        df: pd.DataFrame,
        category_price_medians: Optional[Dict[str, float]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Compute domain-specific return velocity and price ratio features."""
        out = df.copy()
        out["return_to_order_ratio"] = (
            out["historical_returns_count"] / np.maximum(out["total_orders_count"], 1)
        ).round(4)

        if category_price_medians is None:
            category_price_medians = (
                out.groupby("product_category")["item_price"].median().to_dict()
            )

        global_median = float(np.median(list(category_price_medians.values()))) if category_price_medians else 45.0
        mapped_medians = out["product_category"].map(category_price_medians).fillna(global_median)
        out["price_to_category_ratio"] = (out["item_price"] / np.maximum(mapped_medians, 1.0)).round(4)

        out["has_original_tags"] = out["has_original_tags"].astype(int)
        out["receipt_provided"] = out["receipt_provided"].astype(int)
        return out, category_price_medians

    def _build_preprocessor(self) -> ColumnTransformer:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        binary_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, self.config.numerical_features),
                ("cat", categorical_pipeline, self.config.categorical_features),
                ("bin", binary_pipeline, self.config.binary_features),
            ],
            remainder="drop",
        )
        return preprocessor

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            logger.info("=== Starting Stage 3: Data Transformation & Feature Engineering ===")
            if not self.validation_artifact.validation_status:
                raise ReturnGuardException(
                    "Data Validation failed! Aborting Data Transformation stage.", sys
                )

            raw_df = pd.read_csv(self.ingestion_artifact.merged_dataset_path)

            # Stratified split: 70% Train, 15% Val, 15% Test
            train_df, temp_df = train_test_split(
                raw_df,
                test_size=0.30,
                stratify=raw_df[self.config.multiclass_column],
                random_state=self.config.random_seed,
            )
            val_df, test_df = train_test_split(
                temp_df,
                test_size=0.50,
                stratify=temp_df[self.config.multiclass_column],
                random_state=self.config.random_seed,
            )

            # Fit category price medians on training split only to avoid leakage
            train_df, cat_medians = self.engineer_features(train_df, None)
            val_df, _ = self.engineer_features(val_df, cat_medians)
            test_df, _ = self.engineer_features(test_df, cat_medians)

            preprocessor = self._build_preprocessor()
            preprocessor.fit(train_df)

            # Extract human-readable transformed feature names
            ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
            cat_feature_names = list(ohe.get_feature_names_out(self.config.categorical_features))
            feature_names: List[str] = (
                list(self.config.numerical_features)
                + cat_feature_names
                + list(self.config.binary_features)
            )

            # Save split CSVs and preprocessing bundle
            train_df.to_csv(self.config.train_file, index=False)
            val_df.to_csv(self.config.val_file, index=False)
            test_df.to_csv(self.config.test_file, index=False)

            bundle = {
                "preprocessor": preprocessor,
                "category_price_medians": cat_medians,
                "feature_names": feature_names,
                "numerical_features": self.config.numerical_features,
                "categorical_features": self.config.categorical_features,
                "binary_features": self.config.binary_features,
            }
            save_object(self.config.preprocessor_path, bundle)
            save_json(self.config.feature_names_path, {"feature_names": feature_names, "count": len(feature_names)})

            logger.info(
                f"Data Transformation complete: Train={len(train_df)}, Val={len(val_df)}, "
                f"Test={len(test_df)}, Features={len(feature_names)}"
            )

            return DataTransformationArtifact(
                train_file_path=self.config.train_file,
                val_file_path=self.config.val_file,
                test_file_path=self.config.test_file,
                preprocessor_path=self.config.preprocessor_path,
                feature_names_path=self.config.feature_names_path,
                num_features=len(feature_names),
            )
        except Exception as e:
            raise ReturnGuardException(f"Data Transformation failed: {e}", sys) from e
