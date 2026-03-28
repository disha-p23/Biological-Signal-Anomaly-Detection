#!/usr/bin/env python
# coding: utf-8

# In[8]:



# In[1]:


from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
import onnxruntime as ort
import numpy as np
from scipy.signal import find_peaks
import uvicorn
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json

app = FastAPI(title="Real-Time ECG Anomaly API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1️⃣ Load the ONNX Model
# onnxruntime is much lighter and faster than loading full PyTorch
ort_session = ort.InferenceSession("beat_autoencoder.onnx")

# Define our ideal Threshold (from your ROC Curve results)
THRESHOLD = 0.024054 
HALF_WINDOW = 100
FS = 360  # MIT-BIH sampling rate (update based on your real hardware)

# 2️⃣ Define the API Input Format
# The frontend will send JSON containing a list of numbers (the ECG signal chunk)
class ECGChunk(BaseModel):
    client_id: str
    signal: list[float]

# 3️⃣ A dictionary to maintain state for different clients
# In reality, you'd use Redis or a DB, but memory is fine for a demo.
client_states = {}

def process_ecg_chunk(client_id: str, new_signal: list[float]):
    """Background task to process streaming ECG data and find anomalies."""
    if client_id not in client_states:
        # Initialize buffer and refractory state for a new client
        client_states[client_id] = {
            "buffer": np.array([]),
            "processed_peaks": set(),
            "last_peak_time": 0,
            "global_offset": 0,
            "events": []
        }
        
    state = client_states[client_id]
    
    # Send raw signal directly to dashboard
    state["events"].append({"type": "signal", "data": new_signal})
    
    state["buffer"] = np.concatenate((state["buffer"], new_signal))
    
    # Keep buffer size manageable (e.g., max 3 seconds = 1080 samples)
    MAX_BUFFER = 1080
    if len(state["buffer"]) > MAX_BUFFER:
        shift = len(state["buffer"]) - MAX_BUFFER
        state["buffer"] = state["buffer"][-MAX_BUFFER:]
        state["global_offset"] += shift
        # Shift known peaks left so we don't re-process them
        state["processed_peaks"] = {p - shift for p in state["processed_peaks"] if p - shift >= 0}
        state["last_peak_time"] -= shift

    # Peak detection
    peaks, _ = find_peaks(state["buffer"], distance=150, prominence=0.5)
    refractory_samples = int(FS * 0.200) # 200ms refractory period (prevent double-detection)
    
    anomalies_found = []

    for peak in peaks:
        if peak in state["processed_peaks"]:
            continue
            
        # Enforce Refractory Period
        if peak - state["last_peak_time"] < refractory_samples:
            state["processed_peaks"].add(peak)
            continue
            
        # Do we have enough data to extract the full beat?
        if peak - HALF_WINDOW >= 0 and peak + HALF_WINDOW < len(state["buffer"]):
            beat = state["buffer"][peak - HALF_WINDOW : peak + HALF_WINDOW]
            beat_norm = (beat - np.mean(beat)) / (np.std(beat) + 1e-8)
            
            # Prepare input for ONNX: Shape (1, 1, 200), type float32
            ort_inputs = {ort_session.get_inputs()[0].name: np.array([[[*beat_norm]]], dtype=np.float32)}
            
            # Run Inference! (Much faster than PyTorch mode)
            ort_outs = ort_session.run(None, ort_inputs)
            rebuilt = ort_outs[0]
            
            # Calculate MSE
            mse = np.mean((ort_inputs[ort_session.get_inputs()[0].name] - rebuilt)**2)
            
            state["last_peak_time"] = peak
            state["processed_peaks"].add(peak)

            if mse > THRESHOLD:
                global_peak_index = state["global_offset"] + peak
                anomalies_found.append({"peak_index": int(global_peak_index), "mse": float(mse)})
                print(f"🚨 [Client: {client_id}] ANOMALY DETECTED | MSE: {mse:.4f}")
                state["events"].append({"type": "prediction", "is_anomaly": True, "mse": float(mse)})
            else:
                print(f"✅ [Client: {client_id}] Normal Beat      | MSE: {mse:.4f}")
                state["events"].append({"type": "prediction", "is_anomaly": False, "mse": float(mse)})

@app.post("/stream-ecg")
async def stream_ecg(chunk: ECGChunk, background_tasks: BackgroundTasks):
    """
    Endpoint for IoT devices or web apps to stream chunks of ECG over HTTP.
    We process the signal in the background so the HTTP response is instant.
    """
    background_tasks.add_task(process_ecg_chunk, chunk.client_id, chunk.signal)
    return {"status": "received", "chunk_size": len(chunk.signal)}

@app.get("/stream-events/{client_id}")
async def stream_events(client_id: str):
    """
    Server-Sent Events endpoint to stream real-time results back to the frontend.
    """
    async def event_generator():
        while True:
            if client_id in client_states and client_states[client_id]["events"]:
                event = client_states[client_id]["events"].pop(0)
                yield f"data: {json.dumps(event)}\n\n"
            else:
                await asyncio.sleep(0.05)
    
    return StreamingResponse(event_generator(), media_type="text/event-stream")

# To run: uvicorn FastAPIserver1:app --reload


# In[ ]:




