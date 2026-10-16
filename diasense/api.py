"""FastAPI service: real model predictions, SHAP explanations, what-if analysis and metrics."""
from __future__ import annotations

import json
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import __version__
from . import config as C
from .inference import get_service

DISCLAIMER = ("Educational estimate from a model trained on a public Kaggle dataset. "
              "Not a medical diagnosis; consult a qualified clinician.")

app = FastAPI(title="DiaSense API", version=__version__,
              description="Two-stage explainable diabetes risk estimation (educational use only).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    age: float = Field(..., ge=C.RANGES["age"][0], le=C.RANGES["age"][1], description="Years")
    gender: Literal["Female", "Male", "Other"]
    bmi: float = Field(..., ge=C.RANGES["bmi"][0], le=C.RANGES["bmi"][1], description="kg/m^2")
    hypertension: Literal[0, 1]
    heart_disease: Literal[0, 1]
    smoking_history: Literal["never", "No Info", "current", "former", "ever", "not current"]
    HbA1c_level: Optional[float] = Field(None, ge=C.RANGES["HbA1c_level"][0], le=C.RANGES["HbA1c_level"][1])
    blood_glucose_level: Optional[float] = Field(None, ge=C.RANGES["blood_glucose_level"][0],
                                                 le=C.RANGES["blood_glucose_level"][1])

    @model_validator(mode="after")
    def labs_together(self):
        if (self.HbA1c_level is None) != (self.blood_glucose_level is None):
            raise ValueError("Provide both HbA1c_level and blood_glucose_level for Stage 2, or neither.")
        return self

    @property
    def has_labs(self) -> bool:
        return self.HbA1c_level is not None


class PredictRequest(BaseModel):
    stage: Literal[1, 2]
    inputs: Inputs
    explain: bool = True


class WhatIfRequest(BaseModel):
    stage: Literal[1, 2]
    inputs: Inputs
    changes: dict = Field(..., description="Subset of input fields with new values")


class SweepRequest(BaseModel):
    stage: Literal[1, 2]
    inputs: Inputs
    feature: Literal["age", "bmi", "HbA1c_level", "blood_glucose_level"]
    points: int = Field(25, ge=3, le=60)


def _record(inputs: Inputs, stage: int) -> dict:
    if stage == 2 and not inputs.has_labs:
        raise HTTPException(422, "Stage 2 requires HbA1c_level and blood_glucose_level.")
    return {k: v for k, v in inputs.model_dump().items() if k in C.STAGE_FEATURES[stage]}


def _service():
    try:
        return get_service()
    except FileNotFoundError as e:
        raise HTTPException(503, f"Model artifacts unavailable: {e}") from e


def _predict(stage: int, inputs: Inputs, explain: bool) -> dict:
    svc = _service()
    rec = _record(inputs, stage)
    out = svc.predict(stage, rec)
    if explain:
        out["explanation"] = svc.explain(stage, rec)
    return out


@app.get("/api/health")
def health():
    try:
        svc = get_service()
        return {"status": "ok", "version": __version__, "models_loaded": True,
                "models": {s: v["model"] for s, v in svc.meta["stages"].items()}}
    except FileNotFoundError as e:
        return JSONResponse({"status": "degraded", "models_loaded": False, "detail": str(e)}, status_code=503)


@app.get("/api/metadata")
def metadata():
    svc = _service()
    return {"version": __version__, "disclaimer": DISCLAIMER, "stage_features": C.STAGE_FEATURES,
            "ranges": C.RANGES, "genders": C.GENDERS, "smoking": C.SMOKING,
            "deployment": svc.meta}


@app.get("/api/metrics")
def model_metrics():
    path = C.REPORTS / "metrics.json"
    if not path.exists():
        raise HTTPException(503, "metrics.json missing - run scripts/train.py")
    return json.loads(path.read_text())


@app.post("/api/predict")
def predict(req: PredictRequest):
    return {**_predict(req.stage, req.inputs, req.explain), "disclaimer": DISCLAIMER}


@app.post("/api/assess")
def assess(inputs: Inputs, explain: bool = True):
    """Stage 1 always; Stage 2 refinement when lab values are supplied."""
    out = {"stage1": _predict(1, inputs, explain), "stage2": None, "disclaimer": DISCLAIMER}
    if inputs.has_labs:
        out["stage2"] = _predict(2, inputs, explain)
        out["change"] = out["stage2"]["probability"] - out["stage1"]["probability"]
    return out


@app.post("/api/what-if")
def what_if(req: WhatIfRequest):
    allowed = set(C.STAGE_FEATURES[req.stage])
    bad = set(req.changes) - allowed
    if bad:
        raise HTTPException(422, f"Cannot change {sorted(bad)} for stage {req.stage}; allowed: {sorted(allowed)}")
    try:
        merged = Inputs(**{**req.inputs.model_dump(), **req.changes})
    except ValueError as e:
        raise HTTPException(422, f"Invalid changes: {e}") from e
    rec, new = _record(req.inputs, req.stage), _record(merged, req.stage)
    svc = _service()
    res = svc.what_if(req.stage, rec, {k: new[k] for k in req.changes})
    res["original_explanation"] = svc.explain(req.stage, rec)
    res["new_explanation"] = svc.explain(req.stage, new)
    return {**res, "disclaimer": DISCLAIMER}


@app.post("/api/sweep")
def sweep(req: SweepRequest):
    if req.feature not in C.STAGE_FEATURES[req.stage]:
        raise HTTPException(422, f"{req.feature} is not a Stage {req.stage} input.")
    lo, hi = C.RANGES[req.feature]
    values = np.linspace(max(lo, 1.0) if req.feature == "age" else lo, hi, req.points).round(2).tolist()
    return _service().sweep(req.stage, _record(req.inputs, req.stage), req.feature, values)


if C.FIGURES.exists():
    app.mount("/figures", StaticFiles(directory=C.FIGURES), name="figures")
app.mount("/static", StaticFiles(directory=C.WEB), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(C.WEB / "index.html")
