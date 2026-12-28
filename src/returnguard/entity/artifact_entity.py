from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass(frozen=True)
class DataIngestionArtifact:
    olist_orders_path: Path
    olist_items_path: Path
    olist_payments_path: Path
    olist_reviews_path: Path
    return_abuse_path: Path
    merged_dataset_path: Path
    total_records: int


@dataclass(frozen=True)
class DataValidationArtifact:
    validation_status: bool
    report_file_path: Path
    missing_columns: List[str]
    quality_score: float


@dataclass(frozen=True)
class DataTransformationArtifact:
    train_file_path: Path
    val_file_path: Path
    test_file_path: Path
    preprocessor_path: Path
    feature_names_path: Path
    num_features: int


@dataclass(frozen=True)
class ModelTrainerArtifact:
    logistic_regression_path: Path
    random_forest_path: Path
    xgboost_path: Path
    dl_model_path: Path
    best_model_path: Path
    best_model_name: str
    val_metrics: Dict[str, Dict[str, float]]


@dataclass(frozen=True)
class ModelEvaluationArtifact:
    is_model_accepted: bool
    best_model_name: str
    evaluation_report_path: Path
    roc_plot_path: Path
    cm_plot_path: Path
    shap_plot_path: Path
    dl_curve_plot_path: Path
    calibration_plot_path: Path
    test_metrics: Dict[str, Dict[str, Any]]


@dataclass(frozen=True)
class ModelMonitoringArtifact:
    overall_drift_detected: bool
    max_psi_score: float
    drifted_features: List[str]
    drift_report_path: Path
    drift_plot_path: Path
