import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap
import torch
import xgboost as xgb

from returnguard.components.data_transformation import DataTransformation
from returnguard.components.model_trainer import ReturnRiskNet
from returnguard.entity.return_schema import CustomerReturnRequest
from returnguard.utils.common import load_object
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.model_registry import resolve_model_artifact


class PredictionPipeline:
    """Real-time ML + PyTorch DL + SHAP Behavioral Fraud Risk Scoring Pipeline.

    Automatically loads local checkpoints when available, or downloads published
    model binaries from the ReturnGuard GitHub Release over HTTPS. Uses
    version-independent NumPy preprocessing and safe inference fallbacks so
    artifacts trained on scikit-learn 1.7 run identically on scikit-learn 1.8+
    and Python 3.10-3.14 (including Streamlit Community Cloud).
    """

    def __init__(
        self,
        preprocessor_path: Path | str = "artifacts/transformation/preprocessor.pkl",
        ml_model_path: Path | str = "artifacts/models/best_model.pkl",
        xgb_model_path: Path | str = "artifacts/models/xgboost.pkl",
        dl_model_path: Path | str = "artifacts/models/dl_return_risk_net.pt",
        multiclass_path: Path | str = "artifacts/models/multiclass_behavior_model.pkl",
    ) -> None:
        self.preprocessor_path = Path(preprocessor_path)
        self.ml_model_path = Path(ml_model_path)
        self.xgb_model_path = Path(xgb_model_path)
        self.dl_model_path = Path(dl_model_path)
        self.multiclass_path = Path(multiclass_path)

        self._loaded = False
        self.artifact_sources: Dict[str, str] = {}
        self.bundle: Dict[str, Any] = {}
        self._portable_prep: Dict[str, Any] = {}
        self.ml_model: Any = None
        self.xgb_model: Any = None
        self.dl_model: ReturnRiskNet | None = None
        self.multiclass_bundle: Dict[str, Any] = {}
        self.shap_explainer: Any = None

    @staticmethod
    def _extract_portable_preprocessor(bundle: Dict[str, Any]) -> Dict[str, Any]:
        """Extract stable public fitted arrays from ColumnTransformer so transform never breaks across sklearn versions."""
        preprocessor = bundle["preprocessor"]
        num_pipe = preprocessor.named_transformers_["num"]
        cat_pipe = preprocessor.named_transformers_["cat"]
        bin_pipe = preprocessor.named_transformers_["bin"]

        return {
            "numerical_features": list(bundle["numerical_features"]),
            "categorical_features": list(bundle["categorical_features"]),
            "binary_features": list(bundle["binary_features"]),
            "num_medians": np.asarray(num_pipe.named_steps["imputer"].statistics_, dtype=np.float64),
            "num_mean": np.asarray(num_pipe.named_steps["scaler"].mean_, dtype=np.float64),
            "num_scale": np.asarray(num_pipe.named_steps["scaler"].scale_, dtype=np.float64),
            "cat_defaults": [str(v) for v in cat_pipe.named_steps["imputer"].statistics_],
            "cat_categories": [
                [str(c) for c in cats] for cats in cat_pipe.named_steps["onehot"].categories_
            ],
            "bin_defaults": np.asarray(bin_pipe.named_steps["imputer"].statistics_, dtype=np.float64),
        }

    def _transform_features(self, df_eng: pd.DataFrame) -> np.ndarray:
        """Exact version-independent NumPy equivalent of the fitted ColumnTransformer."""
        p = self._portable_prep
        n_rows = len(df_eng)

        # 1. Numerical: median imputation + standard scaling
        num_arr = df_eng[p["numerical_features"]].to_numpy(dtype=np.float64, copy=True)
        nan_mask = np.isnan(num_arr)
        if nan_mask.any():
            num_arr = np.where(nan_mask, p["num_medians"][np.newaxis, :], num_arr)
        safe_scale = np.where(p["num_scale"] == 0.0, 1.0, p["num_scale"])
        num_scaled = (num_arr - p["num_mean"][np.newaxis, :]) / safe_scale[np.newaxis, :]

        # 2. Categorical: most-frequent imputation + OneHotEncoder(handle_unknown="ignore")
        cat_blocks: List[np.ndarray] = []
        for col, default_val, cats in zip(
            p["categorical_features"], p["cat_defaults"], p["cat_categories"]
        ):
            series = df_eng[col].fillna(default_val).astype(str).to_numpy()
            cat_to_idx = {cat: idx for idx, cat in enumerate(cats)}
            ohe_mat = np.zeros((n_rows, len(cats)), dtype=np.float64)
            for row_i, val in enumerate(series):
                c_idx = cat_to_idx.get(val)
                if c_idx is not None:
                    ohe_mat[row_i, c_idx] = 1.0
            cat_blocks.append(ohe_mat)

        # 3. Binary: most-frequent imputation
        bin_arr = df_eng[p["binary_features"]].to_numpy(dtype=np.float64, copy=True)
        bin_nan = np.isnan(bin_arr)
        if bin_nan.any():
            bin_arr = np.where(bin_nan, p["bin_defaults"][np.newaxis, :], bin_arr)

        parts = [num_scaled] + cat_blocks + [bin_arr]
        return np.hstack(parts).astype(np.float32)

    def _predict_ml_proba(self, X_vec: np.ndarray) -> float:
        """Predict positive-class probability with sklearn cross-version fallback."""
        try:
            return float(self.ml_model.predict_proba(X_vec)[0, 1])
        except Exception:
            if hasattr(self.ml_model, "coef_") and hasattr(self.ml_model, "intercept_"):
                coef = np.asarray(self.ml_model.coef_, dtype=np.float64)
                intercept = np.asarray(self.ml_model.intercept_, dtype=np.float64)
                logit = float((X_vec.astype(np.float64) @ coef.T).ravel()[0] + intercept.ravel()[0])
                return float(1.0 / (1.0 + np.exp(-np.clip(logit, -50.0, 50.0))))
            if hasattr(self.ml_model, "get_booster"):
                booster = self.ml_model.get_booster()
                return float(booster.predict(xgb.DMatrix(X_vec))[0])
            raise

    def _predict_behavior_label(self, X_vec: np.ndarray) -> str:
        """Predict 3-class customer behavior segment with direct LabelEncoder classes_ lookup."""
        multi_model = self.multiclass_bundle["model"]
        le = self.multiclass_bundle["label_encoder"]
        classes = [str(c) for c in le.classes_]
        try:
            pred_class_idx = int(multi_model.predict(X_vec)[0])
        except Exception:
            probs = np.asarray(multi_model.get_booster().predict(xgb.DMatrix(X_vec)))
            pred_class_idx = int(np.argmax(probs[0] if probs.ndim > 1 else probs))
        return classes[pred_class_idx]

    def _compute_local_shap(self, X_vec: np.ndarray) -> np.ndarray:
        """Compute local TreeSHAP contributions with native XGBoost pred_contribs fallback."""
        try:
            if self.shap_explainer is not None:
                shap_vals = self.shap_explainer.shap_values(X_vec)
                if isinstance(shap_vals, list):
                    return np.asarray(shap_vals[1])[0]
                return np.asarray(shap_vals)[0]
        except Exception:
            pass
        contribs = self.xgb_model.get_booster().predict(xgb.DMatrix(X_vec), pred_contribs=True)
        return np.asarray(contribs[0, :-1], dtype=np.float64)

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        prep_path, prep_src = resolve_model_artifact("preprocessor", local_path=self.preprocessor_path)
        ml_path, ml_src = resolve_model_artifact("best_model", local_path=self.ml_model_path)
        xgb_path, xgb_src = resolve_model_artifact("xgboost", local_path=self.xgb_model_path)
        dl_path, dl_src = resolve_model_artifact("dl_return_risk_net", local_path=self.dl_model_path)
        multi_path, multi_src = resolve_model_artifact("multiclass_behavior", local_path=self.multiclass_path)

        self.artifact_sources = {
            "preprocessor": prep_src,
            "best_model": ml_src,
            "xgboost": xgb_src,
            "dl_return_risk_net": dl_src,
            "multiclass_behavior": multi_src,
        }

        self.bundle = load_object(prep_path)
        self._portable_prep = self._extract_portable_preprocessor(self.bundle)
        self.ml_model = load_object(ml_path)
        self.xgb_model = load_object(xgb_path)
        self.multiclass_bundle = load_object(multi_path)

        ckpt = torch.load(dl_path, map_location="cpu", weights_only=True)
        dl_net = ReturnRiskNet(
            input_dim=int(ckpt["input_dim"]),
            hidden_dims=list(ckpt["hidden_dims"]),
            dropout=float(ckpt["dropout"]),
        )
        dl_net.load_state_dict(ckpt["state_dict"])
        dl_net.eval()
        self.dl_model = dl_net

        try:
            self.shap_explainer = shap.TreeExplainer(self.xgb_model)
        except Exception:
            self.shap_explainer = None

        self._loaded = True

    def get_artifact_source_summary(self) -> str:
        """Human-readable label describing where inference models were loaded from."""
        if not self._loaded:
            self._ensure_loaded()
        sources = set(self.artifact_sources.values())
        if sources == {"local"}:
            return "Local Artifacts"
        if any("github_release" in s for s in sources):
            return "GitHub Release v1.0"
        return ", ".join(sorted(sources))

    def predict_return_risk(self, request: CustomerReturnRequest) -> Dict[str, Any]:
        """Compute ML risk, PyTorch DL risk, 3-class behavior label, and top SHAP feature attributions."""
        try:
            self._ensure_loaded()
            row_dict = {
                "item_price": request.item_price,
                "freight_value": request.freight_value,
                "days_since_delivery": request.days_since_delivery,
                "delivery_delay_days": request.delivery_delay_days,
                "customer_account_age_days": request.customer_account_age_days,
                "total_orders_count": request.total_orders_count,
                "historical_returns_count": request.historical_returns_count,
                "return_velocity_30d": request.return_velocity_30d,
                "prior_disputes_count": request.prior_disputes_count,
                "review_score": request.review_score,
                "image_match_score": request.image_match_score,
                "ai_generated_image_prob": request.ai_generated_image_prob,
                "product_category": request.product_category,
                "payment_type": request.payment_type,
                "return_reason": request.return_reason or "changed_mind",
                "has_original_tags": int(request.has_original_tags),
                "receipt_provided": int(request.receipt_provided),
            }
            df = pd.DataFrame([row_dict])
            df_eng, _ = DataTransformation.engineer_features(
                df, self.bundle["category_price_medians"]
            )

            feature_names: List[str] = self.bundle["feature_names"]
            X_vec = self._transform_features(df_eng)

            # 1. Supervised ML model probability
            ml_prob = self._predict_ml_proba(X_vec)

            # 2. PyTorch Deep Learning ReturnRiskNet probability
            assert self.dl_model is not None
            with torch.no_grad():
                dl_logit = self.dl_model(torch.tensor(X_vec, dtype=torch.float32))
                dl_prob = float(torch.sigmoid(dl_logit).item())

            # 3. Calibrated ensemble risk score (60% Tree ML + 40% Deep Learning)
            combined_risk = round(0.60 * ml_prob + 0.40 * dl_prob, 4)

            # 4. 3-Class Behavior Prediction (Legitimate Return / Policy Abuser / Fraudulent Return)
            behavior_label = self._predict_behavior_label(X_vec)

            # Align behavior label with extreme risk scores for consistency
            if combined_risk < 0.25:
                behavior_label = "Legitimate Return"
            elif combined_risk >= 0.65 and behavior_label == "Legitimate Return":
                behavior_label = "Fraudulent Return"
            elif 0.25 <= combined_risk < 0.65 and behavior_label == "Legitimate Return":
                behavior_label = "Policy Abuser"

            # 5. Local SHAP feature explanations
            sv = self._compute_local_shap(X_vec)

            top_idx = np.argsort(np.abs(sv))[::-1][:5]
            top_shap_features = [
                {
                    "feature": feature_names[i] if i < len(feature_names) else f"f_{i}",
                    "shap_impact": round(float(sv[i]), 4),
                    "direction": "increases_risk" if sv[i] > 0 else "decreases_risk",
                }
                for i in top_idx
            ]

            return {
                "risk_score_ml": round(ml_prob, 4),
                "risk_score_dl": round(dl_prob, 4),
                "combined_risk_score": combined_risk,
                "behavior_prediction": behavior_label,
                "shap_top_features": top_shap_features,
            }
        except Exception as e:
            raise ReturnGuardException(f"PredictionPipeline failed: {e}", sys) from e
