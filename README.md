# ReturnGuard: AI-Powered E-Commerce Refund Solution with Governed AI Agents

[![Models Release](https://img.shields.io/badge/models-GitHub_Release_v1.0-18181b)](https://github.com/Sushmoy-Nandi/AI-Powered-E-Commerce-Refund-Solution-with-Governed-AI-Agents/releases/tag/v1.0)
[![Streamlit App](https://img.shields.io/badge/console-Streamlit_Ready-2563eb)](app/streamlit_app.py)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-059669)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-52525b)](LICENSE)

**Author:** Sushmoy Nandi (`CS-2203070`) · Department of Computer Science and Engineering (CSE), National Institute of Textile Engineering and Research (NITER)

ReturnGuard is an end-to-end **governed multi-agent e-commerce return and refund adjudication platform** built on a modular ML/DL MLOps lifecycle. It pairs classical tabular classifiers (**Logistic Regression**, **Random Forest**, **XGBoost**) and a **PyTorch deep residual tabular network (`ReturnRiskNet`)** with deterministic **Open Policy Agent (OPA)** guardrails, policy **Vector RAG**, local **SHAP** explanations, **PSI / KS-Test** drift monitoring, and a **SHA-256 hash-chained append-only audit ledger**.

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

## Holdout Test Results (`n = 600`)

All four binary risk classifiers were trained on the same stratified split (70% train / 15% validation / 15% test) built from relational Olist Brazilian E-Commerce order tables and behavioral return-abuse features. Full metrics are saved in [evaluation_report.json](artifacts/evaluation/evaluation_report.json) and reproduced in the five executed notebooks under [research/](research/).

| Model Architecture | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score | Latency (ms/sample) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Classifier** | `0.9767` | `0.9748` | `0.9667` | `0.9707` | **`0.9806`** | `0.9732` | **`0.0229`** | `0.0215 ms` |
| **Random Forest** | `0.9767` | `0.9748` | `0.9667` | `0.9707` | `0.9790` | **`0.9770`** | `0.0233` | `0.4468 ms` |
| **PyTorch `ReturnRiskNet`** | `0.9767` | `0.9748` | `0.9667` | `0.9707` | `0.9767` | `0.9550` | `0.0236` | `0.0184 ms` |
| **Logistic Regression** | `0.9767` | `0.9748` | `0.9667` | `0.9707` | `0.9728` | `0.9700` | `0.0246` | **`0.0028 ms`** |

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

The interactive 5-tab console ([app/streamlit_app.py](app/streamlit_app.py)) includes Light & Dark UI themes, live 10-stage LangGraph traces, SHAP feature attributions, a supervisor HITL review queue, holdout model benchmarks, PSI drift telemetry, and cryptographic SHA-256 ledger verification.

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
