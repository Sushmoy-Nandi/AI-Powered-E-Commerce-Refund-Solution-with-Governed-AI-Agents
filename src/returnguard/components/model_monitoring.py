import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from returnguard.entity.artifact_entity import ModelMonitoringArtifact
from returnguard.entity.config_entity import ModelMonitoringConfig
from returnguard.utils.common import load_object, save_json
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger


class ModelMonitoring:
    """Data Drift (PSI, KS-Test), Concept Drift, and Prediction Distribution Monitoring Engine."""

    def __init__(
        self,
        config: ModelMonitoringConfig,
        reference_data_path: Path = Path("data/processed/train.csv"),
        current_data_path: Path = Path("data/processed/test.csv"),
        preprocessor_path: Path = Path("artifacts/transformation/preprocessor.pkl"),
        model_path: Path = Path("artifacts/models/best_model.pkl"),
    ) -> None:
        self.config = config
        self.reference_data_path = reference_data_path
        self.current_data_path = current_data_path
        self.preprocessor_path = preprocessor_path
        self.model_path = model_path

    @staticmethod
    def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        """Calculate Population Stability Index (PSI) between reference and current arrays."""
        eps = 1e-6
        quantiles = np.linspace(0, 100, bins + 1)
        bin_edges = np.percentile(expected, quantiles)
        bin_edges[0] -= 1e-5
        bin_edges[-1] += 1e-5
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 3:
            return 0.0

        expected_counts, _ = np.histogram(expected, bins=bin_edges)
        actual_counts, _ = np.histogram(actual, bins=bin_edges)

        expected_pct = np.clip(expected_counts / max(len(expected), 1), eps, 1.0)
        actual_pct = np.clip(actual_counts / max(len(actual), 1), eps, 1.0)

        psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
        return round(float(max(0.0, psi_value)), 5)

    def _plot_drift_dashboard(
        self,
        feature_drift: Dict[str, Dict[str, Any]],
        ref_probs: np.ndarray,
        cur_probs: np.ndarray,
        stressed_probs: np.ndarray,
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=160)

        # Left: PSI per feature (normal test stream vs simulated holiday fraud wave)
        features = list(feature_drift.keys())
        normal_psi = [feature_drift[f]["psi_normal_stream"] for f in features]
        stress_psi = [feature_drift[f]["psi_holiday_surge_stream"] for f in features]

        y_pos = np.arange(len(features))
        height = 0.36
        ax1 = axes[0]
        ax1.barh(y_pos - height / 2, normal_psi, height=height, label="Current Production Stream", color="#2563eb")
        ax1.barh(y_pos + height / 2, stress_psi, height=height, label="Simulated Holiday Fraud Surge", color="#dc2626", alpha=0.82)
        ax1.axvline(self.config.psi_warning_threshold, color="#d97706", linestyle="--", label="Warning Threshold (0.10)")
        ax1.axvline(self.config.psi_critical_threshold, color="#991b1b", linestyle=":", label="Critical Drift (0.25)")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(features, fontsize=9)
        ax1.set_xlabel("Population Stability Index (PSI)")
        ax1.set_title("Feature Drift Monitor (PSI Score by Feature)", fontsize=12, fontweight="bold")
        ax1.legend(loc="lower right", fontsize=8.5)
        ax1.grid(True, axis="x", alpha=0.25)

        # Right: Model Risk Score Distribution Shift
        ax2 = axes[1]
        ax2.hist(ref_probs, bins=25, density=True, alpha=0.45, color="#059669", label="Reference Train Distribution")
        ax2.hist(cur_probs, bins=25, density=True, alpha=0.45, color="#2563eb", label="Current Production Stream")
        ax2.hist(stressed_probs, bins=25, density=True, histtype="step", linewidth=2.2, color="#dc2626", label="Simulated Fraud Wave")
        ax2.set_title("Predicted Fraud Probability Distribution Shift", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Predicted Fraud Risk Probability")
        ax2.set_ylabel("Density")
        ax2.legend(loc="upper center", fontsize=8.5)
        ax2.grid(True, alpha=0.25)

        plt.tight_layout()
        fig.savefig(self.config.drift_plot_path)
        plt.close(fig)

    def initiate_model_monitoring(
        self,
        custom_current_df: Optional[pd.DataFrame] = None,
    ) -> ModelMonitoringArtifact:
        try:
            logger.info("=== Starting Stage 6: Model & Data Drift Monitoring ===")
            ref_df = pd.read_csv(self.reference_data_path)
            cur_df = custom_current_df if custom_current_df is not None else pd.read_csv(self.current_data_path)

            bundle = load_object(self.preprocessor_path)
            preprocessor = bundle["preprocessor"]
            numerical_features: List[str] = bundle["numerical_features"]
            model = load_object(self.model_path)

            # Create a stressed counterfactual stream (simulating a coordinated bot/AI-image return fraud wave)
            rng = np.random.default_rng(42)
            stressed_df = cur_df.copy()
            stressed_df["return_velocity_30d"] = stressed_df["return_velocity_30d"] + rng.integers(1, 4, size=len(stressed_df))
            stressed_df["ai_generated_image_prob"] = np.clip(
                stressed_df["ai_generated_image_prob"] + rng.uniform(0.15, 0.35, size=len(stressed_df)), 0.0, 1.0
            )
            stressed_df["item_price"] = stressed_df["item_price"] * rng.uniform(1.10, 1.45, size=len(stressed_df))

            feature_drift: Dict[str, Dict[str, Any]] = {}
            drifted_features: List[str] = []

            for col in numerical_features:
                ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
                cur_vals = cur_df[col].dropna().to_numpy(dtype=float)
                stress_vals = stressed_df[col].dropna().to_numpy(dtype=float)

                psi_norm = self.calculate_psi(ref_vals, cur_vals)
                psi_stress = self.calculate_psi(ref_vals, stress_vals)
                ks_stat, ks_pval = ks_2samp(ref_vals, cur_vals)

                status = "STABLE"
                if psi_norm >= self.config.psi_critical_threshold or ks_pval < self.config.ks_alpha:
                    status = "DRIFT_DETECTED"
                    drifted_features.append(col)
                elif psi_norm >= self.config.psi_warning_threshold:
                    status = "WARNING"

                feature_drift[col] = {
                    "psi_normal_stream": psi_norm,
                    "psi_holiday_surge_stream": psi_stress,
                    "ks_statistic": round(float(ks_stat), 4),
                    "ks_p_value": round(float(ks_pval), 5),
                    "ref_mean": round(float(np.mean(ref_vals)), 4),
                    "cur_mean": round(float(np.mean(cur_vals)), 4),
                    "status": status,
                }

            X_ref = np.asarray(preprocessor.transform(ref_df), dtype=np.float32)
            X_cur = np.asarray(preprocessor.transform(cur_df), dtype=np.float32)
            X_stress = np.asarray(preprocessor.transform(stressed_df), dtype=np.float32)

            ref_probs = model.predict_proba(X_ref)[:, 1]
            cur_probs = model.predict_proba(X_cur)[:, 1]
            stress_probs = model.predict_proba(X_stress)[:, 1]

            prediction_psi_normal = self.calculate_psi(ref_probs, cur_probs)
            prediction_psi_stress = self.calculate_psi(ref_probs, stress_probs)

            self._plot_drift_dashboard(feature_drift, ref_probs, cur_probs, stress_probs)

            max_psi = max((d["psi_normal_stream"] for d in feature_drift.values()), default=0.0)
            overall_drift = len(drifted_features) > 0 or (prediction_psi_normal >= self.config.psi_critical_threshold)

            report = {
                "overall_drift_detected": overall_drift,
                "max_feature_psi": max_psi,
                "prediction_psi_normal_stream": prediction_psi_normal,
                "prediction_psi_holiday_surge_stream": prediction_psi_stress,
                "drifted_features": drifted_features,
                "thresholds": {
                    "psi_warning": self.config.psi_warning_threshold,
                    "psi_critical": self.config.psi_critical_threshold,
                    "ks_alpha": self.config.ks_alpha,
                },
                "feature_metrics": feature_drift,
            }
            save_json(self.config.drift_report_file, report)
            logger.info(
                f"Model Monitoring complete: overall_drift={overall_drift}, "
                f"max_psi={max_psi:.4f}, prediction_psi={prediction_psi_normal:.4f}"
            )

            return ModelMonitoringArtifact(
                overall_drift_detected=overall_drift,
                max_psi_score=max_psi,
                drifted_features=drifted_features,
                drift_report_path=self.config.drift_report_file,
                drift_plot_path=self.config.drift_plot_path,
            )
        except Exception as e:
            raise ReturnGuardException(f"Model Monitoring failed: {e}", sys) from e
