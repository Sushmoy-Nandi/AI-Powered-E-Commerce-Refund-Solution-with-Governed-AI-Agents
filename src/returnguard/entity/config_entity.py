from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass(frozen=True)
class DataIngestionConfig:
    raw_data_dir: Path
    interim_data_dir: Path
    olist_orders_file: Path
    olist_items_file: Path
    olist_payments_file: Path
    olist_reviews_file: Path
    olist_category_translation_file: Path
    return_abuse_file: Path
    merged_dataset_file: Path
    sample_size: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    random_seed: int


@dataclass(frozen=True)
class DataValidationConfig:
    report_dir: Path
    report_file: Path
    max_missing_ratio: float
    required_columns: List[str]


@dataclass(frozen=True)
class DataTransformationConfig:
    processed_data_dir: Path
    train_file: Path
    val_file: Path
    test_file: Path
    preprocessor_path: Path
    feature_names_path: Path
    numerical_features: List[str]
    categorical_features: List[str]
    binary_features: List[str]
    target_column: str
    multiclass_column: str
    random_seed: int


@dataclass(frozen=True)
class ModelTrainerConfig:
    models_dir: Path
    best_model_path: Path
    dl_model_path: Path
    logistic_regression_params: Dict[str, Any]
    random_forest_params: Dict[str, Any]
    xgboost_params: Dict[str, Any]
    deep_learning_params: Dict[str, Any]
    random_seed: int


@dataclass(frozen=True)
class ModelEvaluationConfig:
    evaluation_dir: Path
    report_file: Path
    roc_plot_path: Path
    cm_plot_path: Path
    shap_plot_path: Path
    dl_curve_plot_path: Path
    calibration_plot_path: Path
    min_f1_threshold: float
    min_roc_auc_threshold: float


@dataclass(frozen=True)
class ModelMonitoringConfig:
    monitoring_dir: Path
    drift_report_file: Path
    drift_plot_path: Path
    psi_warning_threshold: float
    psi_critical_threshold: float
    ks_alpha: float


@dataclass(frozen=True)
class GovernanceConfig:
    return_window_days: int
    late_delivery_grace_days: int
    auto_approve_max_amount: float
    auto_approve_max_risk_score: float
    high_risk_threshold: float
    max_ai_image_prob: float
    min_clip_image_match: float
    require_human_for_deny: bool
    non_returnable_categories: List[str]
    audit_log_path: Path
    sqlite_db_path: Path
