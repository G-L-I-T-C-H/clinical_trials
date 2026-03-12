# 🧬 AI-Driven Clinical Trial Optimization System

> **Multimodal AI system** that predicts clinical trial success probability by integrating
> eligibility text, drug molecular structures, patient demographics, and medical imaging.

---

## 🏗️ System Architecture

```
                    ┌─────────────────────────────────────────────────────┐
                    │            MULTIMODAL INPUT LAYER                   │
                    │                                                     │
                    │  Trial Text   Drug SMILES   Patient Data   Imaging  │
                    │      │             │              │            │     │
                    └──────┼─────────────┼──────────────┼────────────┼────┘
                           │             │              │            │
                    ┌──────▼──────┐  ┌───▼────┐  ┌─────▼─────┐  ┌──▼────┐
                    │   BioGPT   │  │ RDKit  │  │  VAE (MH) │  │ MONAI │
                    │  Encoder   │  │  MFP   │  │  Imputer  │  │  Enc  │
                    └──────┬──────┘  └───┬────┘  └─────┬─────┘  └──┬────┘
                           │             │              │            │
                    ┌──────▼─────────────▼──────────────▼────────────▼────┐
                    │              Bayesian Graph Neural Network           │
                    │   (Patient–Drug–Trial relational graph, GAT layers)  │
                    └─────────────────────┬───────────────────────────────┘
                                          │
                    ┌─────────────────────▼───────────────────────────────┐
                    │           NFM-MTL Prediction Head                   │
                    │                                                     │
                    │  NFM Bi-Interaction → Shared MLP → Task Heads       │
                    │                            ↕                        │
                    │                  Gradient Reversal (GRL)            │
                    │                  Demographic Classifier             │
                    └────────┬────────────────────────────────────────────┘
                             │
              ┌──────────────▼──────────────────────────────┐
              │           PREDICTIONS (4 tasks)             │
              │                                             │
              │  ✅ Success Probability                     │
              │  ⚠️  Safety Risk                            │
              │  💊 Efficacy Risk                           │
              │  🚪 Dropout Probability                     │
              │                                             │
              │  + Uncertainty (MC Dropout)                 │
              │  + Fairness (ΔAUC metric)                   │
              └─────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
clinical_trial_ai/
│
├── config/
│   └── config.yaml              ← All hyperparameters
│
├── data/
│   └── synthetic_dataset.py     ← Synthetic data generator
│
├── preprocessing/
│   ├── preprocessor.py          ← Text/Mol/Patient/Imaging transforms
│   └── dataset.py               ← PyTorch Dataset + DataLoader factory
│
├── models/
│   ├── vae.py                   ← Variational Autoencoder (missing data)
│   ├── bayesian_gnn.py          ← Bayesian Graph Neural Network
│   ├── nfm_mtl.py               ← NFM-MTL + LoRA + GRL
│   └── full_model.py            ← Integrated end-to-end system
│
├── training/
│   ├── train_pipeline.py        ← 3-stage training (pretrain→train→LoRA)
│   └── evaluation.py            ← AUC, F1, ΔAUC fairness metrics
│
├── backend/
│   └── api.py                   ← FastAPI REST API
│
├── frontend/
│   └── streamlit_app.py         ← Streamlit dashboard
│
├── utils/
│   └── helpers.py               ← Config, logging, checkpointing
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🚀 Quick Start (Local)

### 1. Clone & install

```bash
git clone <repo-url>
cd clinical_trial_ai

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate synthetic data & train

```bash
# From project root
python -m data.synthetic_dataset          # generates data/raw/synthetic_trials.csv
python -m training.train_pipeline         # runs 3-stage training, saves checkpoints/
```

### 3. Start the API

```bash
uvicorn backend.api:app --host 0.0.0.0 --port 8000 --reload
# → http://localhost:8000/docs  (Swagger UI)
```

### 4. Launch the dashboard

```bash
streamlit run frontend/streamlit_app.py
# → http://localhost:8501
```

---

## 🐳 Docker Deployment

```bash
# Build and start all services
docker-compose up --build

# API:      http://localhost:8000
# Swagger:  http://localhost:8000/docs
# Frontend: http://localhost:8501
```

**GPU support**: requires `nvidia-docker` runtime. Remove `runtime: nvidia` from
`docker-compose.yml` for CPU-only deployment.

---

## 🔌 API Reference

### `POST /predict`

```json
// Request
{
  "trial_text": "Inclusion: adults 18-75 with NSCLC stage IIIB/IV, ECOG ≤ 2 ...",
  "smiles": "CC(=O)Oc1ccccc1C(=O)O",
  "n_mc_samples": 20,
  "patient_data": {
    "age": 62,
    "weight_kg": 75,
    "height_cm": 172,
    "systolic_bp": 135,
    "diastolic_bp": 85,
    "haemoglobin": 12.5,
    "creatinine": 95,
    "ecog_score": 1,
    "has_diabetes": false,
    "has_hypertension": true,
    "has_cardiac": false,
    "prior_therapies": 2,
    "demographic_group": 0
  }
}

// Response
{
  "trial_id": "A3F2C1",
  "success_probability": 0.6831,
  "uncertainty_score": 0.0412,
  "tasks": {
    "success":       {"probability": 0.6831, "uncertainty": 0.041, "risk_level": "medium"},
    "safety_risk":   {"probability": 0.2134, "uncertainty": 0.029, "risk_level": "low"},
    "efficacy_risk": {"probability": 0.3012, "uncertainty": 0.038, "risk_level": "low"},
    "dropout":       {"probability": 0.1892, "uncertainty": 0.022, "risk_level": "low"}
  },
  "fairness_flag": false,
  "processing_time_ms": 142.5,
  "model_version": "1.0.0"
}
```

---

## 🧪 Real Datasets

| Dataset     | Access                                                    | Usage                        |
|-------------|-----------------------------------------------------------|------------------------------|
| TrialBench  | https://trialbench.github.io                             | Clinical trial outcomes      |
| SCT         | https://clinicaltrials.gov/api/query                     | Trial eligibility text       |
| MIMIC-IV    | https://physionet.org/content/mimiciv/                   | Patient EHR data             |

Replace `data/synthetic_dataset.py` loading with real dataset parsers once access is obtained.

---

## 📊 Training Pipeline

| Stage | Description                             | Key Loss            |
|-------|-----------------------------------------|---------------------|
| 1     | Contrastive pre-training (InfoNCE)      | InfoNCE (text↔mol)  |
| 2     | Full model training                     | BCE + VAE ELBO + GRL|
| 3     | LoRA fine-tuning                        | Task-specific BCE   |

**Fairness target**: ΔAUC < 0.05 between demographic groups.

---

## ⚙️ Configuration

All hyperparameters live in `config/config.yaml`. Key parameters:

```yaml
data:
  missing_rate: 0.15          # 15% patient feature missingness

model:
  biogpt_model: "microsoft/biogpt"
  lora_rank: 8
  adv_lambda: 0.1             # gradient reversal strength

training:
  epochs: 50
  batch_size: 32
  early_stopping_patience: 10
```
