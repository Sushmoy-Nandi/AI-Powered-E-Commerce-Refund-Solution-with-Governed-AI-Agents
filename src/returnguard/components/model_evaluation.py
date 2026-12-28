import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from returnguard.components.model_trainer import ReturnRiskNet
from returnguard.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from returnguard.entity.config_entity import ModelEvaluationConfig
from returnguard.utils.common import load_json, load_object, save_json
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger


class ModelEvaluation:
    """Comprehensive benchmark evaluation, SHAP explainability, and diagnostic visualization generator."""

    def __init__(
        self,
        config: ModelEvaluationConfig,
        transformation_artifact: DataTransformationArtifact,
        trainer_artifact: ModelTrainerArtifact,
    ) -> None:
        self.config = config
        self.transformation_artifact = transformation_artifact
        self.trainer_artifact = trainer_artifact

    @staticmethod
    def _load_dl_model(dl_path: Any) -> ReturnRiskNet:
        checkpoint = torch.load(dl_path, map_location="cpu", weights_only=True)
        model = ReturnRiskNet(
            input_dim=int(checkpoint["input_dim"]),
            hidden_dims=list(checkpoint["hidden_dims"]),
            dropout=float(checkpoint["dropout"]),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model

    def _plot_roc_and_pr_curves(
        self,
        y_test: np.ndarray,
        model_probs: Dict[str, np.ndarray],
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=160)
        colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]

        # Left: ROC Curve
        ax_roc = axes[0]
        for (name, probs), color in zip(model_probs.items(), colors):
            fpr, tpr, _ = roc_curve(y_test, probs)
            auc_val = roc_auc_score(y_test, probs)
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", linewidth=2.2, color=color)
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
        ax_roc.set_title("ROC Curves — Return Fraud & Abuse Detection", fontsize=12, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate (FPR)")
        ax_roc.set_ylabel("True Positive Rate (TPR)")
        ax_roc.legend(loc="lower right", frameon=True)
        ax_roc.grid(True, alpha=0.25)

        # Right: Precision-Recall Curve
        ax_pr = axes[1]
        for (name, probs), color in zip(model_probs.items(), colors):
            prec, rec, _ = precision_recall_curve(y_test, probs)
            pr_auc = average_precision_score(y_test, probs)
            ax_pr.plot(rec, prec, label=f"{name} (PR-AUC = {pr_auc:.4f})", linewidth=2.2, color=color)
        ax_pr.set_title("Precision-Recall Curves — Held-Out Test Split", fontsize=12, fontweight="bold")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend(loc="lower left", frameon=True)
        ax_pr.grid(True, alpha=0.25)

        plt.tight_layout()
        fig.savefig(self.config.roc_plot_path)
        plt.close(fig)

    def _plot_confusion_matrices(
        self,
        y_test: np.ndarray,
        model_probs: Dict[str, np.ndarray],
    ) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=160)
        axes_flat = axes.flatten()

        for ax, (name, probs) in zip(axes_flat, model_probs.items()):
            preds = (probs >= 0.50).astype(int)
            cm = confusion_matrix(y_test, preds)
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Legitimate (0)", "Fraud/Abuse (1)"],
                yticklabels=["Legitimate (0)", "Fraud/Abuse (1)"],
                ax=ax,
                annot_kws={"size": 12, "weight": "bold"},
            )
            f1 = f1_score(y_test, preds)
            ax.set_title(f"{name} (F1 = {f1:.4f})", fontsize=11, fontweight="bold")
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Ground-Truth Label")

        plt.tight_layout()
        fig.savefig(self.config.cm_plot_path)
        plt.close(fig)

    def _plot_shap_feature_importance(
        self,
        xgb_model: Any,
        X_test: np.ndarray,
        feature_names: List[str],
    ) -> List[Dict[str, Any]]:
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_test[:300])
        if isinstance(shap_values, list):
            shap_arr = np.asarray(shap_values[1])
        else:
            shap_arr = np.asarray(shap_values)

        mean_abs_shap = np.abs(shap_arr).mean(axis=0)
        top_indices = np.argsort(mean_abs_shap)[::-1][:15]

        top_features = [
            {
                "feature": feature_names[idx] if idx < len(feature_names) else f"f_{idx}",
                "mean_abs_shap": round(float(mean_abs_shap[idx]), 4),
            }
            for idx in top_indices
        ]

        fig, ax = plt.subplots(figsize=(10, 6.5), dpi=160)
        labels = [item["feature"] for item in reversed(top_features)]
        scores = [item["mean_abs_shap"] for item in reversed(top_features)]
        bars = ax.barh(labels, scores, color="#2563eb", edgecolor="#1e40af", height=0.68)
        for bar, s in zip(bars, scores):
            ax.text(
                bar.get_width() + 0.008,
                bar.get_y() + bar.get_height() / 2,
                f"{s:.3f}",
                va="center",
                fontsize=9,
            )
        ax.set_title("Top 15 Global Feature Attributions (SHAP Mean |Value| — XGBoost)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Mean |SHAP Value| (Impact on Fraud Log-Odds)")
        ax.grid(True, axis="x", alpha=0.25)
        plt.tight_layout()
        fig.savefig(self.config.shap_plot_path)
        plt.close(fig)

        return top_features

    def _plot_dl_training_curves(self) -> None:
        history_path = self.trainer_artifact.dl_model_path.parent / "dl_training_history.json"
        if not history_path.exists():
            return
        history = load_json(history_path)
        epochs = list(range(1, len(history["train_loss"]) + 1))

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
        axes[0].plot(epochs, history["train_loss"], label="Train BCE Loss", color="#2563eb", linewidth=2)
        axes[0].plot(epochs, history["val_loss"], label="Validation BCE Loss", color="#dc2626", linewidth=2)
        axes[0].set_title("PyTorch ReturnRiskNet — Loss Curve", fontsize=12, fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Weighted BCE Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.25)

        axes[1].plot(epochs, history["train_auc"], label="Train ROC-AUC", color="#059669", linewidth=2)
        axes[1].plot(epochs, history["val_auc"], label="Validation ROC-AUC", color="#7c3aed", linewidth=2)
        axes[1].set_title("PyTorch ReturnRiskNet — ROC-AUC Progression", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("ROC-AUC")
        axes[1].legend(loc="lower right")
        axes[1].grid(True, alpha=0.25)

        plt.tight_layout()
        fig.savefig(self.config.dl_curve_plot_path)
        plt.close(fig)

    def _plot_calibration_curves(
        self,
        y_test: np.ndarray,
        model_probs: Dict[str, np.ndarray],
    ) -> None:
        fig, ax = plt.subplots(figsize=(8.5, 6), dpi=160)
        colors = ["#2563eb", "#059669", "#d97706", "#7c3aed"]

        for (name, probs), color in zip(model_probs.items(), colors):
            prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10)
            brier = brier_score_loss(y_test, probs)
            ax.plot(prob_pred, prob_true, marker="o", linewidth=2, color=color, label=f"{name} (Brier={brier:.4f})")

        ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfectly Calibrated")
        ax.set_title("Probability Calibration (Reliability Curves)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Mean Predicted Fraud Probability")
        ax.set_ylabel("Empirical Fraction of Positives")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        fig.savefig(self.config.calibration_plot_path)
        plt.close(fig)

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            logger.info("=== Starting Stage 5: Model Evaluation & SHAP Explainability ===")
            bundle = load_object(self.transformation_artifact.preprocessor_path)
            preprocessor = bundle["preprocessor"]
            feature_names: List[str] = bundle["feature_names"]

            test_df = pd.read_csv(self.transformation_artifact.test_file_path)
            X_test = np.asarray(preprocessor.transform(test_df), dtype=np.float32)
            y_test = test_df["is_fraud_or_abuse"].to_numpy(dtype=int)

            lr_model = load_object(self.trainer_artifact.logistic_regression_path)
            rf_model = load_object(self.trainer_artifact.random_forest_path)
            xgb_model = load_object(self.trainer_artifact.xgboost_path)
            dl_model = self._load_dl_model(self.trainer_artifact.dl_model_path)

            models_map = {
                "Logistic Regression": lr_model,
                "Random Forest": rf_model,
                "XGBoost": xgb_model,
            }

            model_probs: Dict[str, np.ndarray] = {}
            test_metrics: Dict[str, Dict[str, Any]] = {}

            for name, m in models_map.items():
                t0 = time.perf_counter()
                probs = m.predict_proba(X_test)[:, 1]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                model_probs[name] = probs
                preds = (probs >= 0.50).astype(int)
                cm = confusion_matrix(y_test, preds)
                test_metrics[name] = {
                    "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                    "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                    "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                    "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                    "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
                    "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
                    "batch_latency_ms": round(elapsed_ms, 2),
                    "per_sample_latency_ms": round(elapsed_ms / len(X_test), 4),
                    "confusion_matrix": cm.tolist(),
                }

            # Evaluate PyTorch Deep Learning ReturnRiskNet
            t0 = time.perf_counter()
            with torch.no_grad():
                dl_logits = dl_model(torch.tensor(X_test, dtype=torch.float32))
                dl_probs = torch.sigmoid(dl_logits).cpu().numpy()
            dl_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            dl_name = "PyTorch Deep ReturnRiskNet"
            model_probs[dl_name] = dl_probs
            dl_preds = (dl_probs >= 0.50).astype(int)
            dl_cm = confusion_matrix(y_test, dl_preds)
            test_metrics[dl_name] = {
                "accuracy": round(float(accuracy_score(y_test, dl_preds)), 4),
                "precision": round(float(precision_score(y_test, dl_preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, dl_preds, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, dl_preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, dl_probs)), 4),
                "pr_auc": round(float(average_precision_score(y_test, dl_probs)), 4),
                "brier_score": round(float(brier_score_loss(y_test, dl_probs)), 4),
                "batch_latency_ms": round(dl_elapsed_ms, 2),
                "per_sample_latency_ms": round(dl_elapsed_ms / len(X_test), 4),
                "confusion_matrix": dl_cm.tolist(),
            }

            # Generate diagnostic visualizations
            self._plot_roc_and_pr_curves(y_test, model_probs)
            self._plot_confusion_matrices(y_test, model_probs)
            top_shap_features = self._plot_shap_feature_importance(xgb_model, X_test, feature_names)
            self._plot_dl_training_curves()
            self._plot_calibration_curves(y_test, model_probs)

            best_name = self.trainer_artifact.best_model_name
            best_f1 = test_metrics[best_name]["f1_score"]
            best_auc = test_metrics[best_name]["roc_auc"]
            is_accepted = (best_f1 >= self.config.min_f1_threshold) and (
                best_auc >= self.config.min_roc_auc_threshold
            )

            evaluation_report = {
                "is_model_accepted": is_accepted,
                "selected_primary_model": best_name,
                "thresholds": {
                    "min_f1_threshold": self.config.min_f1_threshold,
                    "min_roc_auc_threshold": self.config.min_roc_auc_threshold,
                },
                "test_split_size": len(y_test),
                "models": test_metrics,
                "top_shap_features": top_shap_features,
            }
            save_json(self.config.report_file, evaluation_report)

            logger.info(
                f"Model Evaluation completed: Accepted={is_accepted}, "
                f"Primary={best_name} (Test F1={best_f1:.4f}, ROC-AUC={best_auc:.4f})"
            )

            return ModelEvaluationArtifact(
                is_model_accepted=is_accepted,
                best_model_name=best_name,
                evaluation_report_path=self.config.report_file,
                roc_plot_path=self.config.roc_plot_path,
                cm_plot_path=self.config.cm_plot_path,
                shap_plot_path=self.config.shap_plot_path,
                dl_curve_plot_path=self.config.dl_curve_plot_path,
                calibration_plot_path=self.config.calibration_plot_path,
                test_metrics=test_metrics,
            )
        except Exception as e:
            raise ReturnGuardException(f"Model Evaluation failed: {e}", sys) from e
