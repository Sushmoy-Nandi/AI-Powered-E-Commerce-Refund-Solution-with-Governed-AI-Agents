# ReturnGuard: AI-Powered E-Commerce Refund Solution with Governed AI Agents

[![Live Demo](https://img.shields.io/badge/demo-Streamlit_Live-2563eb)](https://ai-powered-e-commerce-refund-solution-with-governed-ai-agents.streamlit.app/)
[![Kaggle Notebook](https://img.shields.io/badge/training-Kaggle_T4_GPU-20beff)](https://www.kaggle.com/code/sushmoynandi/returnguard-olist-gpu-training)
[![Models Release](https://img.shields.io/badge/models-GitHub_Release_v1.0-18181b)](https://github.com/Sushmoy-Nandi/AI-Powered-E-Commerce-Refund-Solution-with-Governed-AI-Agents/releases/tag/v1.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-059669)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-52525b)](LICENSE)

**Author:** Sushmoy Nandi (`CS-2203070`) · Department of Computer Science and Engineering (CSE), National Institute of Textile Engineering and Research (NITER)

ReturnGuard is an end-to-end **governed multi-agent e-commerce return and refund adjudication platform** built on a modular ML/DL MLOps lifecycle. Try the trained models live in the **[ReturnGuard Streamlit Console](https://ai-powered-e-commerce-refund-solution-with-governed-ai-agents.streamlit.app/)** or inspect the full 95,823-order **Kaggle GPU (T4 x2)** training run in the **[public Kaggle notebook](https://www.kaggle.com/code/sushmoynandi/returnguard-olist-gpu-training)**. It pairs classical tabular classifiers (**Logistic Regression**, **Random Forest**, **XGBoost**) and a **PyTorch deep residual tabular network (`ReturnRiskNet`)** with deterministic **Open Policy Agent (OPA)** guardrails, policy **Vector RAG**, local **SHAP** explanations, **PSI / KS-Test** drift monitoring, and a **SHA-256 hash-chained append-only audit ledger**.

---

## System Architecture

The system implements a 10-stage LangGraph multi-agent pipeline backed by fail-closed governance and local-first observability:

1. **Data-Quality Gate** — Validates schema completeness, positive claim amounts, delivery windows, and vision score bounds.
2. **Planner** — Constructs the deterministic verification DAG for the incoming claim.
3. **Intake Agent** — Parses free-text refund statements via the Bifrost LLM Gateway (`Groq` -> `OpenAI` -> deterministic local fallback).
4. **Policy (RAG) Agent** — Queries the policy vector store ([return_policy_manual.md](configs/policies/return_policy_manual.md)) via the ContextForge MCP Gateway to cite governing clauses (`POL-101` through `POL-501`).
5. **Image Verification Agent** — Evaluates CLIP product alignment and synthetic/AI-generated image anomaly probability.
6. **Behavior Risk Agent** — Scores return abuse/fraud risk with an ensemble of the trained ML classifier and PyTorch `ReturnRiskNet`, predicts the 3-class customer segment (`Legitimate Return`, `Policy Abuser`, `Fraudulent Return`), and computes local SHAP log-odds attributions.
7. **Decision Aggregator** — Evaluates deterministic OPA rules ([return_governance.rego](configs/opa/return_governance.rego)): auto-approval is permitted **only** when within policy, `risk_score < 0.25`, and `item_price < $50.00`.
8. **Critic Agent** — Audits the candidate disposition against policy invariants to prevent hallucinated approvals.
9. **Explanation Agent** — Generates grounded customer notifications and supervisor review briefs.
10. **Governance Gate (HITL Checkpoint)** — Requires human confirmation for denials or high-value/high-risk escalations and appends every decision to the SHA-256 hash-chained audit ledger.

---

## Holdout Test Results (`n = 14,374` Real Kaggle Olist Orders)

All four binary risk classifiers were trained on **Kaggle GPU (T4 x2)** across **95,823 real delivered Olist Brazilian E-Commerce orders** (`67,076` train / `14,373` validation / `14,374` holdout test, `96` transformed features spanning all 71 English product categories) combined with non-linear behavioral return-abuse profiles. Full metrics are saved in [evaluation_report.json](artifacts/evaluation/evaluation_report.json) and reproduced in [kaggle_gpu_full_olist_training.ipynb](research/kaggle_gpu_full_olist_training.ipynb) and [research/](research/).

| Model Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score | Latency (ms/sample) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier (GPU)** | **`0.9343`** | **`0.8900`** | `0.8942` | **`0.8921`** | `0.9733` | `0.9537` | **`0.0497`** | `0.0048 ms` |
| **PyTorch `ReturnRiskNet` (GPU)** | `0.9260` | `0.8382` | **`0.9373`** | `0.8850` | **`0.9739`** | **`0.9549`** | `0.0553` | `0.0078 ms` |
| **Random Forest (300 trees)** | `0.9297` | `0.8518` | `0.9304` | `0.8894` | `0.9723` | `0.9508` | `0.0536` | `0.0193 ms` |
| **Logistic Regression** | `0.9278` | `0.8447` | `0.9341` | `0.8871` | `0.9736` | `0.9547` | `0.0546` | **`0.0003 ms`** |

![ROC and Precision-Recall Curves](artifacts/evaluation/roc_curves.png)
![SHAP Feature Importance](artifacts/evaluation/feature_importance_shap.png)
![PyTorch ReturnRiskNet Training Curves](artifacts/evaluation/dl_training_curves.png)
![MLOps PSI Drift Dashboard](artifacts/monitoring/drift_dashboard.png)

---

## Trained Models & GitHub Release Deployment

To keep the Git repository lightweight, trained model binaries (`*.pkl`, `*.pt`) are hosted on **[GitHub Release `v1.0`](https://github.com/Sushmoy-Nandi/AI-Powered-E-Commerce-Refund-Solution-with-Governed-AI-Agents/releases/tag/v1.0)**:

- `preprocessor.pkl` — Fitted `ColumnTransformer` & category price statistics
- `best_model.pkl` — Selected primary binary risk classifier
- `xgboost.pkl` — XGBoost classifier (used for SHAP TreeExplainer)
- `random_forest.pkl` — Random Forest benchmark classifier
- `logistic_regression.pkl` — Logistic Regression benchmark classifier
- `dl_return_risk_net.pt` — PyTorch `ReturnRiskNet` state dictionary
- `multiclass_behavior_model.pkl` — 3-class customer behavior classifier & label encoder

At inference time, [model_registry.py](src/returnguard/utils/model_registry.py) resolves each artifact automatically:
1. Checks local `artifacts/models/` and `artifacts/transformation/`.
2. If absent (e.g., on **Streamlit Community Cloud** or a fresh Docker container), safely downloads the verified asset over HTTPS (enforcing HTTPS across every redirect hop with atomic `.part` -> rename caching) from `RETURNGUARD_RELEASE_BASE_URL` or the default `v1.0` GitHub Release URL.

---

## Streamlit Console & Cloud Deployment

The live interactive 6-tab console is hosted at **[ai-powered-e-commerce-refund-solution-with-governed-ai-agents.streamlit.app](https://ai-powered-e-commerce-refund-solution-with-governed-ai-agents.streamlit.app/)** ([app/streamlit_app.py](app/streamlit_app.py)) and includes Light & Dark UI themes, **100 zero-leakage unseen real Kaggle Olist holdout test orders** ([sample_holdout_orders.csv](data/metadata/sample_holdout_orders.csv)) with both single-order lookup and 1-click batch evaluation + CSV audit export, live 10-stage LangGraph traces (powered by Groq Llama 3.3 70B with automatic local fallback), a **Live Prompt-Injection & Red-Team Security Lab** (verifying 100% guardrail adherence against jailbreaks, CEO spoofing, and `$50`/risk override attacks), SHAP feature attributions, a supervisor HITL review queue, holdout model benchmarks (`n = 14,374`), PSI drift telemetry, and cryptographic SHA-256 ledger verification.

### Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
2. Select repository `Sushmoy-Nandi/AI-Powered-E-Commerce-Refund-Solution-with-Governed-AI-Agents`, branch `main`, and main file path:
   ```text
   app/streamlit_app.py
   ```
3. *(Optional)* In **Advanced settings -> Secrets**, override release URLs or add LLM API keys if desired (none are required—models auto-download from GitHub Release `v1.0` and the Bifrost gateway includes a zero-cost local fallback):
   ```toml
   RETURNGUARD_RELEASE_BASE_URL = "https://github.com/Sushmoy-Nandi/AI-Powered-E-Commerce-Refund-Solution-with-Governed-AI-Agents/releases/download/v1.0"
   ```

### Run Locally or via Docker

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -r requirements.txt
pip install -e . --no-deps

# Option A: Launch Streamlit Console directly (auto-downloads v1.0 models if not trained locally)
streamlit run app/streamlit_app.py

# Option B: Re-run the full end-to-end ML/DL training, evaluation, and drift pipeline
python -m returnguard.pipeline.training_pipeline

# Option C: Launch FastAPI Backend (REST + WebSocket /ws/returns + Prometheus /metrics)
uvicorn returnguard.api.main:app --reload --port 8000

# Option D: Run automated test suite
pytest -v

# Option E: Build and run containerized Streamlit Console
docker build -t returnguard-console .
docker run -p 8501:8501 returnguard-console
```

---

## Project Layout

```text
AI-Powered-E-Commerce-Refund-Solution-with-Governed-AI-Agents/
├── .devcontainer/                  # Codespaces & Streamlit devcontainer setup
├── .streamlit/                     # Streamlit theme & browser configuration
├── app/
│   └── streamlit_app.py            # 5-tab interactive Risk & Governance Console (Light/Dark UI)
├── artifacts/
│   ├── evaluation/                 # Holdout metrics JSON & ROC/PR, CM, SHAP, DL curves
│   ├── monitoring/                 # PSI & KS-Test drift report and dashboard plot
│   ├── validation/                 # Data-Quality Gate validation report
│   ├── models/                     # Trained checkpoints (GitHub Release v1.0) & DL history
│   └── transformation/             # Preprocessor bundle (GitHub Release v1.0) & feature schema
├── configs/
│   ├── config.yaml                 # Master ML/DL pipeline & governance parameters
│   ├── opa/return_governance.rego  # Open Policy Agent (OPA) Rego rules
│   ├── policies/                   # Official Return Policy manual for Vector RAG
│   ├── prometheus/                 # Prometheus scrape configuration
│   └── grafana/                    # Grafana observability dashboard JSON
├── data/                           # Olist + Return Abuse CSVs (gitignored, reproducible via scripts)
├── frontend/                       # Next.js 16 App Router + Auth.js Keycloak OIDC PKCE frontend
├── research/                       # 5 executed end-to-end Jupyter experiment notebooks (01-05)
├── scripts/                        # Kaggle Olist downloader & notebook execution scripts
├── src/returnguard/
│   ├── agents/                     # 10-stage LangGraph state & orchestrator
│   ├── api/                        # FastAPI backend, OIDC JWT verifier & SQLAlchemy 2.0 DB
│   ├── components/                 # 6 ML/DL stages (Ingestion -> Validation -> Transform -> Train -> Eval -> Monitor)
│   ├── config/                     # Typed ConfigurationManager
│   ├── entity/                     # Dataclasses & Pydantic v2 schemas
│   ├── governance/                 # OPA engine, ContextForge MCP gateway, Bifrost LLM, RAG, Vision forensics
│   ├── observability/              # Prometheus registry & Langfuse v3 trace logger
│   ├── pipeline/                   # Training, Prediction, and Monitoring pipelines
│   ├── storage/                    # MinIO, MailHog, and HashiCorp Vault integrations
│   ├── utils/                      # SHA-256 hash-chained audit logger & GitHub Release model registry
│   └── worker/                     # Redis arq worker queue & LangGraph Postgres checkpointer
├── tests/                          # End-to-end pytest suite
├── Dockerfile                      # CPU container image (auto-downloads v1.0 release models)
├── docker-compose.yml              # Full 7-layer local services stack
├── dvc.yaml                        # Reproducible MLOps pipeline DAG
├── pyproject.toml
└── requirements.txt
```
