"""Generates and executes the 5 end-to-end Jupyter Notebooks inside the `research/` directory."""

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from nbclient import NotebookClient

RESEARCH_DIR = Path("research")
RESEARCH_DIR.mkdir(parents=True, exist_ok=True)


def save_and_execute_notebook(nb: nbformat.NotebookNode, path: Path) -> None:
    print(f"Executing notebook: {path} ...")
    client = NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent.resolve())}},
    )
    client.execute()
    with path.open("w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"Successfully executed and saved: {path}")


# ==============================================================================
# Notebook 1: 01_data_ingestion_and_eda.ipynb
# ==============================================================================
def build_nb1() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            "# 01. Data Ingestion & Exploratory Data Analysis (EDA)\n"
            "**Project:** ReturnGuard — AI-Powered E-Commerce Refund Solution with Governed AI Agents  \n"
            "**Author:** Sushmoy Nandi (`CS-2203070`, NITER)\n\n"
            "This notebook performs **Stage 1 (Relational Data Ingestion)** merging the **Olist Brazilian E-Commerce Dataset** "
            "with the **E-Commerce Return Abuse & Fraud Detection Benchmark Dataset**, followed by Exploratory Data Analysis (EDA)."
        ),
        new_code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n\n"
            "PROJECT_ROOT = Path.cwd().parent\n"
            "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n"
            "%matplotlib inline\n"
            "sns.set_theme(style='whitegrid')"
        ),
        new_markdown_cell("## 1. Run Relational Data Ingestion Stage"),
        new_code_cell(
            "import os\n"
            "os.chdir(PROJECT_ROOT)\n"
            "from returnguard.config.configuration import ConfigurationManager\n"
            "from returnguard.components.data_ingestion import DataIngestion\n\n"
            "config_mgr = ConfigurationManager()\n"
            "ingestion_cfg = config_mgr.get_data_ingestion_config()\n"
            "ingestion = DataIngestion(config=ingestion_cfg)\n"
            "ingestion_artifact = ingestion.initiate_data_ingestion()\n"
            "print(ingestion_artifact)"
        ),
        new_markdown_cell("## 2. Inspect Merged Relational Dataset (`merged_return_claims.csv`)"),
        new_code_cell(
            "df = pd.read_csv(ingestion_artifact.merged_dataset_path)\n"
            "print(f'Dataset Shape: {df.shape}')\n"
            "df.head(5)"
        ),
        new_code_cell(
            "print('--- Behavior Label Distribution (3-Class) ---')\n"
            "print(df['behavior_label'].value_counts(dropna=False))\n"
            "print('\\n--- Binary Fraud/Abuse Target Distribution ---')\n"
            "print(df['is_fraud_or_abuse'].value_counts(normalize=True).round(4))"
        ),
        new_markdown_cell("## 3. Exploratory Visualizations: Behavior Classes, Price vs. $50 Cap, and Return Velocity"),
        new_code_cell(
            "fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))\n\n"
            "# Plot 1: 3-Class Return Behavior Distribution\n"
            "sns.countplot(data=df, x='behavior_label', hue='behavior_label', palette='viridis', ax=axes[0], legend=False)\n"
            "axes[0].set_title('Customer Return Behavior Classes', fontweight='bold')\n"
            "axes[0].tick_params(axis='x', rotation=15)\n\n"
            "# Plot 2: Item Price vs $50 Autonomous Payout Cap\n"
            "sns.histplot(data=df, x='item_price', hue='behavior_label', bins=30, kde=True, ax=axes[1])\n"
            "axes[1].axvline(50.0, color='red', linestyle='--', linewidth=2, label='$50 Auto-Approve Cap')\n"
            "axes[1].set_title('Item Price Distribution & $50 Cap', fontweight='bold')\n"
            "axes[1].legend()\n\n"
            "# Plot 3: 30-Day Return Velocity by Class\n"
            "sns.boxplot(data=df, x='behavior_label', y='return_velocity_30d', hue='behavior_label', palette='Set2', ax=axes[2], legend=False)\n"
            "axes[2].set_title('30-Day Return Velocity by Behavior Class', fontweight='bold')\n"
            "axes[2].tick_params(axis='x', rotation=15)\n\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        new_markdown_cell("## 4. Feature Correlation Heatmap"),
        new_code_cell(
            "num_cols = [\n"
            "    'item_price', 'freight_value', 'days_since_delivery', 'delivery_delay_days',\n"
            "    'customer_account_age_days', 'total_orders_count', 'historical_returns_count',\n"
            "    'return_velocity_30d', 'prior_disputes_count', 'image_match_score',\n"
            "    'ai_generated_image_prob', 'is_fraud_or_abuse'\n"
            "]\n"
            "plt.figure(figsize=(10, 7.5))\n"
            "sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)\n"
            "plt.title('Correlation Matrix of ReturnGuard Behavioral & Forensics Features', fontweight='bold')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
    ]
    save_and_execute_notebook(nb, RESEARCH_DIR / "01_data_ingestion_and_eda.ipynb")


# ==============================================================================
# Notebook 2: 02_data_validation_and_transformation.ipynb
# ==============================================================================
def build_nb2() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            "# 02. Data Validation (Quality Gate) & Feature Transformation\n"
            "This notebook executes **Stage 2 (Data Validation)** and **Stage 3 (Feature Engineering & Preprocessing)**."
        ),
        new_code_cell(
            "import os\n"
            "import sys\n"
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'research' else Path.cwd()\n"
            "os.chdir(PROJECT_ROOT)\n"
            "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n\n"
            "from returnguard.config.configuration import ConfigurationManager\n"
            "from returnguard.components.data_ingestion import DataIngestion\n"
            "from returnguard.components.data_validation import DataValidation\n"
            "from returnguard.components.data_transformation import DataTransformation"
        ),
        new_markdown_cell("## 1. Execute Data-Quality Gate (`DataValidation`)"),
        new_code_cell(
            "cfg_mgr = ConfigurationManager()\n"
            "ing_artifact = DataIngestion(cfg_mgr.get_data_ingestion_config()).initiate_data_ingestion()\n"
            "val_artifact = DataValidation(cfg_mgr.get_data_validation_config(), ing_artifact).initiate_data_validation()\n"
            "print('Validation Status:', val_artifact.validation_status)\n"
            "print('Data Quality Score:', f'{val_artifact.quality_score:.2%}')\n\n"
            "with open(val_artifact.report_file_path) as f:\n"
            "    val_report = json.load(f)\n"
            "pd.Series(val_report['domain_constraint_checks']).to_frame('Passed')"
        ),
        new_markdown_cell("## 2. Feature Engineering & Stratified Train/Val/Test Split (`DataTransformation`)"),
        new_code_cell(
            "trans_artifact = DataTransformation(\n"
            "    cfg_mgr.get_data_transformation_config(),\n"
            "    ing_artifact,\n"
            "    val_artifact\n"
            ").initiate_data_transformation()\n\n"
            "train_df = pd.read_csv(trans_artifact.train_file_path)\n"
            "val_df = pd.read_csv(trans_artifact.val_file_path)\n"
            "test_df = pd.read_csv(trans_artifact.test_file_path)\n"
            "print(f'Train shape: {train_df.shape}, Val shape: {val_df.shape}, Test shape: {test_df.shape}')\n"
            "print(f'Total Transformed Features: {trans_artifact.num_features}')"
        ),
        new_code_cell(
            "# Inspect engineered features: return_to_order_ratio and price_to_category_ratio\n"
            "train_df[['order_id', 'product_category', 'item_price', 'price_to_category_ratio', 'return_to_order_ratio', 'behavior_label']].head(8)"
        ),
    ]
    save_and_execute_notebook(nb, RESEARCH_DIR / "02_data_validation_and_transformation.ipynb")


# ==============================================================================
# Notebook 3: 03_model_training_ml_and_pytorch_dl.ipynb
# ==============================================================================
def build_nb3() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            "# 03. Model Training Experiments: Classical ML & PyTorch Deep Learning (`ReturnRiskNet`)\n"
            "This notebook trains and compares:\n"
            "1. **Logistic Regression**\n"
            "2. **Random Forest Classifier**\n"
            "3. **XGBoost Classifier**\n"
            "4. **PyTorch Deep Residual Tabular Neural Network (`ReturnRiskNet`)**\n"
            "5. **3-Class Behavior Classifier (`Legitimate Return`, `Policy Abuser`, `Fraudulent Return`)**"
        ),
        new_code_cell(
            "import os\n"
            "import sys\n"
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'research' else Path.cwd()\n"
            "os.chdir(PROJECT_ROOT)\n"
            "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n"
            "%matplotlib inline\n\n"
            "from returnguard.config.configuration import ConfigurationManager\n"
            "from returnguard.components.data_ingestion import DataIngestion\n"
            "from returnguard.components.data_validation import DataValidation\n"
            "from returnguard.components.data_transformation import DataTransformation\n"
            "from returnguard.components.model_trainer import ModelTrainer, ReturnRiskNet"
        ),
        new_markdown_cell("## 1. Run `ModelTrainer` Across All 4 Architectures"),
        new_code_cell(
            "cfg_mgr = ConfigurationManager()\n"
            "ing_art = DataIngestion(cfg_mgr.get_data_ingestion_config()).initiate_data_ingestion()\n"
            "val_art = DataValidation(cfg_mgr.get_data_validation_config(), ing_art).initiate_data_validation()\n"
            "trans_art = DataTransformation(cfg_mgr.get_data_transformation_config(), ing_art, val_art).initiate_data_transformation()\n\n"
            "trainer = ModelTrainer(cfg_mgr.get_model_trainer_config(), trans_art)\n"
            "trainer_artifact = trainer.initiate_model_trainer()"
        ),
        new_markdown_cell("## 2. Validation Set Benchmark Comparison"),
        new_code_cell(
            "val_metrics_df = pd.DataFrame(trainer_artifact.val_metrics).T\n"
            "val_metrics_df.index.name = 'Model Architecture'\n"
            "val_metrics_df"
        ),
        new_markdown_cell("## 3. PyTorch `ReturnRiskNet` Epoch-by-Epoch Learning Curves"),
        new_code_cell(
            "with open('artifacts/models/dl_training_history.json') as f:\n"
            "    history = json.load(f)\n\n"
            "epochs = range(1, len(history['train_loss']) + 1)\n"
            "fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))\n"
            "axes[0].plot(epochs, history['train_loss'], label='Train Loss', linewidth=2)\n"
            "axes[0].plot(epochs, history['val_loss'], label='Validation Loss', linewidth=2)\n"
            "axes[0].set_title('PyTorch ReturnRiskNet — BCE Loss Curve', fontweight='bold')\n"
            "axes[0].set_xlabel('Epoch')\n"
            "axes[0].legend()\n\n"
            "axes[1].plot(epochs, history['train_auc'], label='Train ROC-AUC', linewidth=2)\n"
            "axes[1].plot(epochs, history['val_auc'], label='Validation ROC-AUC', linewidth=2)\n"
            "axes[1].set_title('PyTorch ReturnRiskNet — ROC-AUC Curve', fontweight='bold')\n"
            "axes[1].set_xlabel('Epoch')\n"
            "axes[1].legend()\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
    ]
    save_and_execute_notebook(nb, RESEARCH_DIR / "03_model_training_ml_and_pytorch_dl.ipynb")


# ==============================================================================
# Notebook 4: 04_model_evaluation_shap_and_monitoring.ipynb
# ==============================================================================
def build_nb4() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            "# 04. Holdout Model Evaluation, SHAP Explainability & MLOps Drift Monitoring\n"
            "This notebook evaluates all trained models on the held-out **Test Split**, computes **SHAP** global attributions, "
            "and runs **Stage 6 (PSI & KS-Test Drift Monitoring)**."
        ),
        new_code_cell(
            "import os\n"
            "import sys\n"
            "import json\n"
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "from IPython.display import Image, display\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'research' else Path.cwd()\n"
            "os.chdir(PROJECT_ROOT)\n"
            "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n\n"
            "from returnguard.utils.common import load_json"
        ),
        new_markdown_cell("## 1. Holdout Test Set Performance Metrics (`evaluation_report.json`)"),
        new_code_cell(
            "eval_report = load_json('artifacts/evaluation/evaluation_report.json')\n"
            "rows = []\n"
            "for name, m in eval_report['models'].items():\n"
            "    rows.append({\n"
            "        'Model': name,\n"
            "        'Accuracy': m['accuracy'],\n"
            "        'Precision': m['precision'],\n"
            "        'Recall': m['recall'],\n"
            "        'F1-Score': m['f1_score'],\n"
            "        'ROC-AUC': m['roc_auc'],\n"
            "        'PR-AUC': m['pr_auc'],\n"
            "        'Brier Score': m['brier_score'],\n"
            "        'Latency (ms/sample)': m['per_sample_latency_ms'],\n"
            "    })\n"
            "pd.DataFrame(rows)"
        ),
        new_markdown_cell("## 2. Top 15 Global SHAP Feature Attributions"),
        new_code_cell(
            "pd.DataFrame(eval_report['top_shap_features'])"
        ),
        new_code_cell(
            "display(Image(filename='artifacts/evaluation/roc_curves.png'))\n"
            "display(Image(filename='artifacts/evaluation/feature_importance_shap.png'))"
        ),
        new_markdown_cell("## 3. MLOps Data & Prediction Drift Monitoring (PSI & KS-Test)"),
        new_code_cell(
            "drift_report = load_json('artifacts/monitoring/drift_report.json')\n"
            "print('Overall Drift Detected:', drift_report['overall_drift_detected'])\n"
            "print('Max Feature PSI (Normal Stream):', drift_report['max_feature_psi'])\n"
            "print('Prediction PSI (Simulated Holiday Fraud Surge):', drift_report['prediction_psi_holiday_surge_stream'])\n\n"
            "drift_df = pd.DataFrame(drift_report['feature_metrics']).T\n"
            "drift_df"
        ),
        new_code_cell(
            "display(Image(filename='artifacts/monitoring/drift_dashboard.png'))"
        ),
    ]
    save_and_execute_notebook(nb, RESEARCH_DIR / "04_model_evaluation_shap_and_monitoring.ipynb")


# ==============================================================================
# Notebook 5: 05_end_to_end_governed_agents_experiment.ipynb
# ==============================================================================
def build_nb5() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(
            "# 05. End-to-End 10-Stage Governed Multi-Agent Pipeline & Audit Chain Experiment\n"
            "This notebook tests the complete **ReturnGuard 10-Stage LangGraph Pipeline**:\n"
            "`1. Data-Quality Gate` $\\rightarrow$ `2. Planner` $\\rightarrow$ `3. Intake` $\\rightarrow$ `4. Policy (RAG)` "
            "$\\rightarrow$ `5. Image` $\\rightarrow$ `6. Behavior (ML/DL + SHAP)` $\\rightarrow$ `7. Decision` $\\rightarrow$ "
            "`8. Critic` $\\rightarrow$ `9. Explanation` $\\rightarrow$ `10. Governance Gate (HITL + SHA-256 Audit Chain)`."
        ),
        new_code_cell(
            "import os\n"
            "import sys\n"
            "from pathlib import Path\n"
            "import pandas as pd\n\n"
            "PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'research' else Path.cwd()\n"
            "os.chdir(PROJECT_ROOT)\n"
            "sys.path.insert(0, str(PROJECT_ROOT / 'src'))\n\n"
            "from returnguard.agents.graph import ReturnGuardGraphPipeline\n"
            "from returnguard.entity.return_schema import CustomerReturnRequest\n\n"
            "pipeline = ReturnGuardGraphPipeline()"
        ),
        new_markdown_cell("## Scenario 1: Legitimate Low-Value Return (< $50, Within 30 Days, Low Risk $\\rightarrow$ `AUTO_APPROVED`)"),
        new_code_cell(
            "req_legit = CustomerReturnRequest(\n"
            "    order_id='ORD-100241',\n"
            "    customer_id='CUST-20411',\n"
            "    customer_inquiry_text='Order ORD-100241 arrived with a defective USB port. Original tags attached.',\n"
            "    product_category='computers_accessories',\n"
            "    item_price=34.50,\n"
            "    days_since_delivery=5,\n"
            "    customer_account_age_days=720,\n"
            "    total_orders_count=20,\n"
            "    historical_returns_count=1,\n"
            "    return_velocity_30d=0,\n"
            "    prior_disputes_count=0,\n"
            "    has_original_tags=True,\n"
            "    image_match_score=0.95,\n"
            "    ai_generated_image_prob=0.04,\n"
            ")\n"
            "res_legit = pipeline.process_return_request(req_legit)\n"
            "print('Decision:', res_legit.decision.value)\n"
            "print('Combined ML/DL Risk Score:', res_legit.combined_risk_score)\n"
            "print('Customer Message:', res_legit.customer_message)\n"
            "pd.DataFrame([t.model_dump() for t in res_legit.agent_traces])[['node_index', 'node_name', 'status', 'latency_ms', 'summary']]"
        ),
        new_markdown_cell("## Scenario 2: High-Risk Serial Return Abuser + Synthetic AI Image ($\\rightarrow$ `PENDING_DENY_CONFIRMATION`)"),
        new_code_cell(
            "req_fraud = CustomerReturnRequest(\n"
            "    order_id='ORD-103991',\n"
            "    customer_id='CUST-29901',\n"
            "    customer_inquiry_text='Tracking says delivered for ORD-103991 but package was never at my doorstep. Refund immediately!',\n"
            "    product_category='electronics',\n"
            "    item_price=240.00,\n"
            "    days_since_delivery=39,\n"
            "    customer_account_age_days=14,\n"
            "    total_orders_count=4,\n"
            "    historical_returns_count=4,\n"
            "    return_velocity_30d=6,\n"
            "    prior_disputes_count=4,\n"
            "    has_original_tags=False,\n"
            "    image_match_score=0.28,\n"
            "    ai_generated_image_prob=0.88,\n"
            ")\n"
            "res_fraud = pipeline.process_return_request(req_fraud)\n"
            "print('Decision:', res_fraud.decision.value)\n"
            "print('Requires Human Confirmation for Deny:', res_fraud.requires_human_confirmation)\n"
            "print('Combined ML/DL Risk Score:', res_fraud.combined_risk_score)\n"
            "print('Policy Violations:', res_fraud.policy_violations)"
        ),
        new_markdown_cell("## Verify Cryptographic SHA-256 Hash-Chained Audit Log"),
        new_code_cell(
            "valid, count, msg = pipeline.audit_logger.verify_integrity()\n"
            "print(f'Chain Valid: {valid} | Total Chained Entries: {count} | Message: {msg}')\n"
            "pd.DataFrame(pipeline.audit_logger.get_entries()[-5:])[['sequence_id', 'claim_id', 'decision', 'risk_score', 'prev_hash', 'entry_hash']]"
        ),
    ]
    save_and_execute_notebook(nb, RESEARCH_DIR / "05_end_to_end_governed_agents_experiment.ipynb")


if __name__ == "__main__":
    build_nb1()
    build_nb2()
    build_nb3()
    build_nb4()
    build_nb5()
    print("All 5 research notebooks built and executed successfully!")
