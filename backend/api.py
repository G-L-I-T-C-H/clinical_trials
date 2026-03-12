"""
backend/api.py  (fixed)
────────────────────────
FastAPI REST backend — fixed for:
  1. Silent startup failures now show full traceback
  2. Inline preprocessing so text_pp / mol_pp are never None
  3. model.eval() called before every inference pass
"""

from __future__ import annotations

import os
import sys
import time
import logging
import traceback
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.full_model import ClinicalTrialSystem
from utils.helpers     import load_config, get_device, load_checkpoint, get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI-Driven Clinical Trial Optimization API",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Global state
# ─────────────────────────────────────────────────────────────────────────────

class AppState:
    model:      Optional[ClinicalTrialSystem] = None
    device:     Optional[torch.device]        = None
    cfg:        Optional[Dict]                = None
    tokenizer:  Optional[Any]                 = None
    max_length: int                           = 512
    mol_n_bits: int                           = 2048
    loaded_at:  Optional[float]               = None

state = AppState()


@app.on_event("startup")
def startup_event() -> None:
    cfg_path  = os.environ.get("CONFIG_PATH",     "config/config.yaml")
    ckpt_path = os.environ.get("CHECKPOINT_PATH", "checkpoints/best_model.pt")

    try:
        state.cfg        = load_config(cfg_path)
        state.device     = get_device(state.cfg["training"]["device"])
        state.max_length = state.cfg["model"]["text_max_length"]
        state.mol_n_bits = state.cfg["model"]["mol_fp_bits"]
        model_name       = state.cfg["model"]["biogpt_model"]

        state.model = ClinicalTrialSystem(state.cfg).to(state.device)

        if Path(ckpt_path).exists():
            load_checkpoint(state.model, ckpt_path, device=state.device)
            logger.info(f"Loaded checkpoint: {ckpt_path}")
        else:
            logger.warning(f"No checkpoint at {ckpt_path} — using random weights.")

        state.model.eval()

        try:
            from transformers import AutoTokenizer
            state.tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.info(f"Tokenizer loaded: {model_name}")
        except Exception as tok_err:
            logger.error(f"Tokenizer load failed: {tok_err}")
            state.tokenizer = None

        state.loaded_at = time.time()
        logger.info("API startup complete.")

    except Exception:
        logger.error("STARTUP FAILED:\n" + traceback.format_exc())


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing helpers
# ─────────────────────────────────────────────────────────────────────────────

def encode_text(texts: List[str]) -> Dict[str, torch.Tensor]:
    if state.tokenizer is not None:
        enc = state.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=state.max_length,
            return_tensors="pt",
        )
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
    B, L = len(texts), state.max_length
    return {
        "input_ids":      torch.zeros(B, L, dtype=torch.long),
        "attention_mask": torch.ones(B,  L, dtype=torch.long),
    }


def encode_smiles(smiles_list: List[str]) -> torch.Tensor:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.DataStructs import ConvertToNumpyArray
        fps = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            arr = np.zeros(state.mol_n_bits, dtype=np.float32)
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, state.mol_n_bits)
                ConvertToNumpyArray(fp, arr)
            fps.append(arr)
        return torch.tensor(np.stack(fps), dtype=torch.float32)
    except Exception:
        return torch.zeros(len(smiles_list), state.mol_n_bits, dtype=torch.float32)


def patient_to_tensor(pd: "PatientData") -> torch.Tensor:
    labs = (pd.additional_labs or [])[:20]
    labs += [0.0] * (20 - len(labs))
    feats = [
        pd.age, pd.weight_kg, pd.height_cm,
        pd.systolic_bp, pd.diastolic_bp,
        pd.haemoglobin, pd.creatinine,
        float(pd.ecog_score),
        float(pd.has_diabetes),
        float(pd.has_hypertension),
        float(pd.has_cardiac),
        float(pd.prior_therapies),
    ] + labs
    return torch.tensor([feats], dtype=torch.float32)


def risk_level(prob: float) -> str:
    if prob < 0.33:  return "low"
    if prob < 0.66:  return "medium"
    return "high"


def _require_model() -> None:
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")


# ─────────────────────────────────────────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────────────────────────────────────────

TASK_NAMES = ["success", "safety_risk", "efficacy_risk", "dropout"]


class PatientData(BaseModel):
    age:               float = Field(50.0, ge=0, le=120)
    weight_kg:         float = Field(70.0)
    height_cm:         float = Field(170.0)
    systolic_bp:       float = Field(120.0)
    diastolic_bp:      float = Field(80.0)
    haemoglobin:       float = Field(13.0)
    creatinine:        float = Field(90.0)
    ecog_score:        int   = Field(0, ge=0, le=4)
    has_diabetes:      bool  = False
    has_hypertension:  bool  = False
    has_cardiac:       bool  = False
    prior_therapies:   int   = Field(0, ge=0)
    demographic_group: int   = Field(0)
    additional_labs:   Optional[List[float]] = None


class PredictionRequest(BaseModel):
    trial_text:   str         = Field(...)
    smiles:       str         = Field(...)
    patient_data: PatientData
    n_mc_samples: int         = Field(20, ge=1, le=100)


class TaskPrediction(BaseModel):
    probability: float
    uncertainty: float
    risk_level:  str


class PredictionResponse(BaseModel):
    trial_id:             str
    success_probability:  float
    uncertainty_score:    float
    tasks:                Dict[str, TaskPrediction]
    fairness_flag:        bool
    processing_time_ms:   float
    model_version:        str = "1.0.0"


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status":           "ok" if state.model is not None else "model_not_loaded",
        "tokenizer_loaded": state.tokenizer is not None,
        "device":           str(state.device),
        "loaded_at":        state.loaded_at,
    }


@app.get("/model/info")
def model_info() -> Dict[str, Any]:
    _require_model()
    return {
        "version":  "1.0.0",
        "n_params": sum(p.numel() for p in state.model.parameters()),
        "tasks":    TASK_NAMES,
        "device":   str(state.device),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest) -> PredictionResponse:
    _require_model()
    t0 = time.time()

    try:
        device = state.device

        text_enc       = encode_text([req.trial_text])
        mol_fp         = encode_smiles([req.smiles])
        patient_tensor = patient_to_tensor(req.patient_data)
        missing_mask   = torch.zeros_like(patient_tensor, dtype=torch.bool)
        image_feats    = torch.zeros(1, 64, dtype=torch.float32)

        batch = {
            "input_ids":      text_enc["input_ids"],
            "attention_mask": text_enc["attention_mask"],
            "mol_fp":         mol_fp,
            "patient_feats":  patient_tensor,
            "missing_mask":   missing_mask,
            "image_feats":    image_feats,
        }

        state.model.eval()
        mc_out = state.model.predict_with_uncertainty(
            batch, n_samples=req.n_mc_samples, device=device
        )

        means = mc_out["mean"][0].cpu().tolist()
        stds  = mc_out["std"][0].cpu().tolist()
        unc   = float(mc_out["uncertainty"][0].cpu())

        tasks_out: Dict[str, TaskPrediction] = {}
        for i, name in enumerate(TASK_NAMES):
            p = float(means[i])
            tasks_out[name] = TaskPrediction(
                probability = round(p, 4),
                uncertainty = round(float(stds[i]), 4),
                risk_level  = risk_level(p),
            )

        return PredictionResponse(
            trial_id            = str(uuid.uuid4())[:8].upper(),
            success_probability = round(float(means[0]), 4),
            uncertainty_score   = round(unc, 4),
            tasks               = tasks_out,
            fairness_flag       = (req.patient_data.demographic_group != 0 and unc > 0.15),
            processing_time_ms  = round((time.time() - t0) * 1000, 2),
        )

    except Exception:
        err = traceback.format_exc()
        logger.error(f"Prediction failed:\n{err}")
        raise HTTPException(status_code=500, detail=err)


@app.post("/predict/batch", response_model=List[PredictionResponse])
def predict_batch(requests: List[PredictionRequest]) -> List[PredictionResponse]:
    return [predict(r) for r in requests]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api:app", host="0.0.0.0", port=8000, reload=True)