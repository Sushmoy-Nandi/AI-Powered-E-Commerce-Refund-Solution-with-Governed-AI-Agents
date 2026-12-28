import sys
from typing import Any, Dict, List

import pandas as pd

from returnguard.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from returnguard.entity.config_entity import DataValidationConfig
from returnguard.utils.common import save_json
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger


class DataValidation:
    """Data-Quality Gate for validating dataset schema, missingness, domain ranges, and integrity."""

    def __init__(self, config: DataValidationConfig, ingestion_artifact: DataIngestionArtifact) -> None:
        self.config = config
        self.ingestion_artifact = ingestion_artifact

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            logger.info("=== Starting Stage 2: Data Validation (Data-Quality Gate) ===")
            df = pd.read_csv(self.ingestion_artifact.merged_dataset_path)

            missing_columns: List[str] = [
                col for col in self.config.required_columns if col not in df.columns
            ]

            null_ratios: Dict[str, float] = {
                col: round(float(df[col].isna().mean()), 5) for col in df.columns
            }
            high_null_cols = [
                col for col, ratio in null_ratios.items() if ratio > self.config.max_missing_ratio
            ]

            # Domain range assertions
            domain_checks = {
                "positive_item_price": bool((df["item_price"] > 0).all()) if "item_price" in df else False,
                "non_negative_days_since_delivery": bool((df["days_since_delivery"] >= 0).all())
                if "days_since_delivery" in df
                else False,
                "valid_image_match_score": bool(df["image_match_score"].between(0.0, 1.0).all())
                if "image_match_score" in df
                else False,
                "valid_ai_image_prob": bool(df["ai_generated_image_prob"].between(0.0, 1.0).all())
                if "ai_generated_image_prob" in df
                else False,
                "no_duplicate_order_ids": bool(df["order_id"].is_unique) if "order_id" in df else False,
            }

            all_domain_passed = all(domain_checks.values())
            validation_status = (len(missing_columns) == 0) and (len(high_null_cols) == 0) and all_domain_passed

            passed_checks_count = sum(domain_checks.values()) + (1 if not missing_columns else 0) + (1 if not high_null_cols else 0)
            total_checks_count = len(domain_checks) + 2
            quality_score = round(passed_checks_count / total_checks_count, 4)

            label_distribution = (
                df["behavior_label"].value_counts(normalize=True).round(4).to_dict()
                if "behavior_label" in df
                else {}
            )
            binary_distribution = (
                df["is_fraud_or_abuse"].value_counts(normalize=True).round(4).to_dict()
                if "is_fraud_or_abuse" in df
                else {}
            )

            report: Dict[str, Any] = {
                "validation_status": validation_status,
                "quality_score": quality_score,
                "total_rows": len(df),
                "total_columns": df.shape[1],
                "missing_required_columns": missing_columns,
                "high_null_columns": high_null_cols,
                "domain_constraint_checks": domain_checks,
                "behavior_label_distribution": label_distribution,
                "binary_target_distribution": {str(k): v for k, v in binary_distribution.items()},
                "null_ratios": null_ratios,
            }

            save_json(self.config.report_file, report)
            logger.info(
                f"Data validation completed: status={validation_status}, quality_score={quality_score:.2%}"
            )

            return DataValidationArtifact(
                validation_status=validation_status,
                report_file_path=self.config.report_file,
                missing_columns=missing_columns,
                quality_score=quality_score,
            )
        except Exception as e:
            raise ReturnGuardException(f"Data Validation failed: {e}", sys) from e
