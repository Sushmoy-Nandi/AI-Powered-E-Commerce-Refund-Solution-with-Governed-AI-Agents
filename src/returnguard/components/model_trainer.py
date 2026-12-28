import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from returnguard.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact
from returnguard.entity.config_entity import ModelTrainerConfig
from returnguard.utils.common import load_object, save_json, save_object
from returnguard.utils.exceptions import ReturnGuardException
from returnguard.utils.logger import logger


class ReturnRiskNet(nn.Module):
    """Deep Residual Tabular Neural Network (PyTorch) for Return Fraud & Abuse Risk Scoring."""

    def __init__(self, input_dim: int, hidden_dims: List[int] = [128, 64, 32], dropout: float = 0.25) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Residual block on hidden_dims[0]
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
        )
        self.act = nn.GELU()

        # Compression layers
        self.hidden_layers = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.BatchNorm1d(hidden_dims[2]),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dims[2], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        h = self.act(h + self.res_block(h))
        h = self.hidden_layers(h)
        logits = self.head(h).squeeze(-1)
        return logits


class ModelTrainer:
    """Trains Classical ML (Logistic Regression, Random Forest, XGBoost) and Deep Learning (PyTorch ReturnRiskNet)."""

    def __init__(self, config: ModelTrainerConfig, transformation_artifact: DataTransformationArtifact) -> None:
        self.config = config
        self.transformation_artifact = transformation_artifact
        torch.manual_seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
        y_pred = (y_prob >= threshold).astype(int)
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        }

    def _train_pytorch_dl_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[ReturnRiskNet, Dict[str, List[float]], np.ndarray]:
        dl_cfg = self.config.deep_learning_params
        input_dim = X_train.shape[1]
        hidden_dims = list(dl_cfg.get("hidden_dims", [128, 64, 32]))
        dropout = float(dl_cfg.get("dropout", 0.25))
        lr = float(dl_cfg.get("learning_rate", 0.001))
        weight_decay = float(dl_cfg.get("weight_decay", 1e-4))
        batch_size = int(dl_cfg.get("batch_size", 64))
        epochs = int(dl_cfg.get("epochs", 35))

        model = ReturnRiskNet(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)

        # Positive class weight for imbalanced classification
        pos_count = max(float(y_train.sum()), 1.0)
        neg_count = max(float(len(y_train) - pos_count), 1.0)
        pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_auc": [],
            "val_auc": [],
        }

        best_val_auc = -1.0
        best_state_dict = None

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_losses = []
            all_train_probs = []
            all_train_targets = []

            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                epoch_losses.append(float(loss.item()))
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                all_train_probs.extend(probs)
                all_train_targets.extend(batch_y.cpu().numpy())

            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(X_val_tensor)
                val_loss = float(criterion(val_logits, y_val_tensor).item())
                val_probs = torch.sigmoid(val_logits).cpu().numpy()

            train_auc = float(roc_auc_score(all_train_targets, all_train_probs))
            val_auc = float(roc_auc_score(y_val, val_probs))

            history["train_loss"].append(round(float(np.mean(epoch_losses)), 5))
            history["val_loss"].append(round(val_loss, 5))
            history["train_auc"].append(round(train_auc, 5))
            history["val_auc"].append(round(val_auc, 5))

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        model.eval()
        with torch.no_grad():
            best_val_probs = torch.sigmoid(model(X_val_tensor)).cpu().numpy()

        torch.save(
            {
                "input_dim": input_dim,
                "hidden_dims": hidden_dims,
                "dropout": dropout,
                "state_dict": model.state_dict(),
            },
            self.config.dl_model_path,
        )
        save_json(self.config.models_dir / "dl_training_history.json", history)
        logger.info(f"Saved PyTorch ReturnRiskNet DL model to {self.config.dl_model_path} (Best Val AUC={best_val_auc:.4f})")

        return model, history, best_val_probs

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            logger.info("=== Starting Stage 4: Model Training (ML & PyTorch DL) ===")
            bundle = load_object(self.transformation_artifact.preprocessor_path)
            preprocessor = bundle["preprocessor"]

            train_df = pd.read_csv(self.transformation_artifact.train_file_path)
            val_df = pd.read_csv(self.transformation_artifact.val_file_path)

            X_train = np.asarray(preprocessor.transform(train_df), dtype=np.float32)
            y_train = train_df["is_fraud_or_abuse"].to_numpy(dtype=int)

            X_val = np.asarray(preprocessor.transform(val_df), dtype=np.float32)
            y_val = val_df["is_fraud_or_abuse"].to_numpy(dtype=int)

            # 1. Logistic Regression
            logger.info("Training Model 1/4: Logistic Regression...")
            lr_model = LogisticRegression(
                **self.config.logistic_regression_params,
                random_state=self.config.random_seed,
            )
            lr_model.fit(X_train, y_train)
            lr_val_probs = lr_model.predict_proba(X_val)[:, 1]
            lr_path = self.config.models_dir / "logistic_regression.pkl"
            save_object(lr_path, lr_model)

            # 2. Random Forest Classifier
            logger.info("Training Model 2/4: Random Forest Classifier...")
            rf_model = RandomForestClassifier(
                **self.config.random_forest_params,
                random_state=self.config.random_seed,
                n_jobs=-1,
            )
            rf_model.fit(X_train, y_train)
            rf_val_probs = rf_model.predict_proba(X_val)[:, 1]
            rf_path = self.config.models_dir / "random_forest.pkl"
            save_object(rf_path, rf_model)

            # 3. XGBoost Classifier
            logger.info("Training Model 3/4: XGBoost Classifier...")
            xgb_model = XGBClassifier(
                **self.config.xgboost_params,
                random_state=self.config.random_seed,
                n_jobs=-1,
            )
            xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            xgb_val_probs = xgb_model.predict_proba(X_val)[:, 1]
            xgb_path = self.config.models_dir / "xgboost.pkl"
            save_object(xgb_path, xgb_model)

            # 4. PyTorch Deep Learning Tabular Network (ReturnRiskNet)
            logger.info("Training Model 4/4: PyTorch Deep Residual Network (ReturnRiskNet)...")
            _, _, dl_val_probs = self._train_pytorch_dl_model(X_train, y_train, X_val, y_val)

            # 5. Multiclass Behavior Classifier (Legitimate Return vs Policy Abuser vs Fraudulent Return)
            logger.info("Training 3-Class Return Behavior Classifier (Legitimate / Policy Abuser / Fraudulent)...")
            le = LabelEncoder()
            y_train_multi = le.fit_transform(train_df["behavior_label"])
            multi_xgb = XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                random_state=self.config.random_seed,
                n_jobs=-1,
            )
            multi_xgb.fit(X_train, y_train_multi)
            save_object(
                self.config.models_dir / "multiclass_behavior_model.pkl",
                {"model": multi_xgb, "label_encoder": le},
            )

            val_metrics: Dict[str, Dict[str, float]] = {
                "Logistic Regression": self._compute_metrics(y_val, lr_val_probs),
                "Random Forest": self._compute_metrics(y_val, rf_val_probs),
                "XGBoost": self._compute_metrics(y_val, xgb_val_probs),
                "PyTorch Deep ReturnRiskNet": self._compute_metrics(y_val, dl_val_probs),
            }

            # Select best classical/tree model for primary sklearn/SHAP deployment alongside PyTorch DL
            classical_candidates = {
                "Logistic Regression": (lr_model, val_metrics["Logistic Regression"]["f1_score"]),
                "Random Forest": (rf_model, val_metrics["Random Forest"]["f1_score"]),
                "XGBoost": (xgb_model, val_metrics["XGBoost"]["f1_score"]),
            }
            best_name = max(classical_candidates, key=lambda k: classical_candidates[k][1])
            best_model_obj = classical_candidates[best_name][0]
            save_object(self.config.best_model_path, best_model_obj)

            for m_name, metrics in val_metrics.items():
                logger.info(
                    f"Validation [{m_name}]: Accuracy={metrics['accuracy']:.4f}, "
                    f"F1={metrics['f1_score']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}"
                )

            return ModelTrainerArtifact(
                logistic_regression_path=lr_path,
                random_forest_path=rf_path,
                xgboost_path=xgb_path,
                dl_model_path=self.config.dl_model_path,
                best_model_path=self.config.best_model_path,
                best_model_name=best_name,
                val_metrics=val_metrics,
            )
        except Exception as e:
            raise ReturnGuardException(f"Model Trainer failed: {e}", sys) from e
