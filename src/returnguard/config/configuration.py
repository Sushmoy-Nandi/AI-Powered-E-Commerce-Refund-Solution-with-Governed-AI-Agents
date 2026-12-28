from pathlib import Path

from returnguard.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    GovernanceConfig,
    ModelEvaluationConfig,
    ModelMonitoringConfig,
    ModelTrainerConfig,
)
from returnguard.utils.common import create_directories, read_yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class ConfigurationManager:
    """Centralized manager that parses YAML configurations into typed dataclass entities."""

    def __init__(self, config_filepath: Path | str = DEFAULT_CONFIG_PATH) -> None:
        cfg_path = Path(config_filepath)
        if not cfg_path.exists() and not cfg_path.is_absolute():
            cfg_path = PROJECT_ROOT / cfg_path
        self.config = read_yaml(cfg_path)
        self.random_seed: int = int(self.config.get("project", {}).get("random_seed", 42))

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        cfg = self.config["data_ingestion"]
        create_directories([cfg["raw_data_dir"], cfg["interim_data_dir"]])
        return DataIngestionConfig(
            raw_data_dir=Path(cfg["raw_data_dir"]),
            interim_data_dir=Path(cfg["interim_data_dir"]),
            olist_orders_file=Path(cfg["olist_orders_file"]),
            olist_items_file=Path(cfg["olist_items_file"]),
            olist_payments_file=Path(cfg["olist_payments_file"]),
            olist_reviews_file=Path(cfg["olist_reviews_file"]),
            olist_category_translation_file=Path(cfg["olist_category_translation_file"]),
            return_abuse_file=Path(cfg["return_abuse_file"]),
            merged_dataset_file=Path(cfg["merged_dataset_file"]),
            sample_size=int(cfg["sample_size"]),
            train_ratio=float(cfg["train_ratio"]),
            val_ratio=float(cfg["val_ratio"]),
            test_ratio=float(cfg["test_ratio"]),
            random_seed=self.random_seed,
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        cfg = self.config["data_validation"]
        create_directories([cfg["report_dir"]])
        return DataValidationConfig(
            report_dir=Path(cfg["report_dir"]),
            report_file=Path(cfg["report_file"]),
            max_missing_ratio=float(cfg["max_missing_ratio"]),
            required_columns=list(cfg["required_columns"]),
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        cfg = self.config["data_transformation"]
        create_directories([cfg["processed_data_dir"], Path(cfg["preprocessor_path"]).parent])
        return DataTransformationConfig(
            processed_data_dir=Path(cfg["processed_data_dir"]),
            train_file=Path(cfg["train_file"]),
            val_file=Path(cfg["val_file"]),
            test_file=Path(cfg["test_file"]),
            preprocessor_path=Path(cfg["preprocessor_path"]),
            feature_names_path=Path(cfg["feature_names_path"]),
            numerical_features=list(cfg["numerical_features"]),
            categorical_features=list(cfg["categorical_features"]),
            binary_features=list(cfg["binary_features"]),
            target_column=str(cfg["target_column"]),
            multiclass_column=str(cfg["multiclass_column"]),
            random_seed=self.random_seed,
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        cfg = self.config["model_trainer"]
        create_directories([cfg["models_dir"]])
        return ModelTrainerConfig(
            models_dir=Path(cfg["models_dir"]),
            best_model_path=Path(cfg["best_model_path"]),
            dl_model_path=Path(cfg["dl_model_path"]),
            logistic_regression_params=dict(cfg["logistic_regression"]),
            random_forest_params=dict(cfg["random_forest"]),
            xgboost_params=dict(cfg["xgboost"]),
            deep_learning_params=dict(cfg["deep_learning"]),
            random_seed=self.random_seed,
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        cfg = self.config["model_evaluation"]
        create_directories([cfg["evaluation_dir"]])
        return ModelEvaluationConfig(
            evaluation_dir=Path(cfg["evaluation_dir"]),
            report_file=Path(cfg["report_file"]),
            roc_plot_path=Path(cfg["roc_plot_path"]),
            cm_plot_path=Path(cfg["cm_plot_path"]),
            shap_plot_path=Path(cfg["shap_plot_path"]),
            dl_curve_plot_path=Path(cfg["dl_curve_plot_path"]),
            calibration_plot_path=Path(cfg["calibration_plot_path"]),
            min_f1_threshold=float(cfg["min_f1_threshold"]),
            min_roc_auc_threshold=float(cfg["min_roc_auc_threshold"]),
        )

    def get_model_monitoring_config(self) -> ModelMonitoringConfig:
        cfg = self.config["model_monitoring"]
        create_directories([cfg["monitoring_dir"]])
        return ModelMonitoringConfig(
            monitoring_dir=Path(cfg["monitoring_dir"]),
            drift_report_file=Path(cfg["drift_report_file"]),
            drift_plot_path=Path(cfg["drift_plot_path"]),
            psi_warning_threshold=float(cfg["psi_warning_threshold"]),
            psi_critical_threshold=float(cfg["psi_critical_threshold"]),
            ks_alpha=float(cfg["ks_alpha"]),
        )

    def get_governance_config(self) -> GovernanceConfig:
        cfg = self.config["governance"]
        create_directories([Path(cfg["audit_log_path"]).parent, Path(cfg["sqlite_db_path"]).parent])
        return GovernanceConfig(
            return_window_days=int(cfg["return_window_days"]),
            late_delivery_grace_days=int(cfg["late_delivery_grace_days"]),
            auto_approve_max_amount=float(cfg["auto_approve_max_amount"]),
            auto_approve_max_risk_score=float(cfg["auto_approve_max_risk_score"]),
            high_risk_threshold=float(cfg["high_risk_threshold"]),
            max_ai_image_prob=float(cfg["max_ai_image_prob"]),
            min_clip_image_match=float(cfg["min_clip_image_match"]),
            require_human_for_deny=bool(cfg["require_human_for_deny"]),
            non_returnable_categories=list(cfg["non_returnable_categories"]),
            audit_log_path=Path(cfg["audit_log_path"]),
            sqlite_db_path=Path(cfg["sqlite_db_path"]),
        )
