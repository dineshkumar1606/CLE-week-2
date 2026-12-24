from contextlib import asynccontextmanager
import io
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
state = {}
@asynccontextmanager
async def lifespan(app: FastAPI):
    state["artifact"] = joblib.load("segmentation_artifact.joblib")
    yield
    state.clear()
app = FastAPI(title="Customer Segmentation Microservice", lifespan=lifespan)
class CustomerRFM(BaseModel):
    recency_days: float = Field(ge=0, examples=[12])
    frequency: int = Field(ge=1, examples=[15])
    monetary_value: float = Field(gt=0, examples=[2400.50])
class PCACoordinates(BaseModel):
    x: float
    y: float
class SegmentResponse(BaseModel):
    cluster_id: int
    persona: str
    confidence_distance: float
    is_outlier: bool
    pca_coordinates: PCACoordinates
    recommended_action: str
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "artifact" in state}
@app.get("/segments/profiles")
def get_segment_profiles():
    artifact = state.get("artifact")
    if not artifact:
        raise HTTPException(status_code=503, detail="Model artifact not loaded")
    return {
        "outlier_threshold": artifact["outlier_threshold"],
        "profiles": list(artifact["profiles"].values()),
    }
@app.post("/segment/predict",response_model=SegmentResponse)
def predict_segment(payload: CustomerRFM):
    artifact = state.get("artifact")
    if not artifact:
        raise HTTPException(status_code=503, detail="Model artifact not loaded")
    input_df = pd.DataFrame([payload.model_dump()])[artifact["features"]]
    X_scaled = artifact["preprocessor"].transform(input_df)
    cluster_id = int(artifact["kmeans"].predict(X_scaled)[0])
    centroid = artifact["kmeans"].cluster_centers_[cluster_id]
    distance = float(np.linalg.norm(X_scaled[0] - centroid))
    pca_coords = artifact["pca"].transform(X_scaled)[0]
    profile = artifact["profiles"][cluster_id]
    return SegmentResponse(
        cluster_id=cluster_id,
        persona=profile["persona"],
        confidence_distance=round(distance, 3),
        is_outlier=distance > artifact["outlier_threshold"],
        pca_coordinates=PCACoordinates(
            x=round(float(pca_coords[0]), 3),
            y=round(float(pca_coords[1]), 3),
        ),
        recommended_action=profile["recommended_action"],
    )
@app.post("/segment/batch")
async def batch_segment(file: UploadFile):
    artifact = state.get("artifact")
    if not artifact:
        raise HTTPException(status_code=503, detail="Model artifact not loaded")
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported")
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")
    required = artifact["features"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required columns: {missing}",
        )
    X_scaled = artifact["preprocessor"].transform(df[required])
    cluster_ids = artifact["kmeans"].predict(X_scaled)
    centroids = artifact["kmeans"].cluster_centers_[cluster_ids]
    distances = np.linalg.norm(X_scaled - centroids, axis=1)
    profiles = artifact["profiles"]
    df["cluster_id"] = cluster_ids
    df["persona"] = [profiles[int(cid)]["persona"] for cid in cluster_ids]
    df["confidence_distance"] = np.round(distances, 3)
    df["is_outlier"] = distances > artifact["outlier_threshold"]
    df["recommended_action"] = [profiles[int(cid)]["recommended_action"] for cid in cluster_ids]
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=segmented_customers.csv"},
    )