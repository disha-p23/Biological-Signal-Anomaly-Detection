import wfdb
import requests
import time

# Load the raw ECG record (Patient 119 has an irregular heartbeat)
print("Loading patient data...")
rec = wfdb.rdrecord('119', pn_dir="mitdb")
signal = rec.p_signal[:, 0].tolist()

API_URL = "http://127.0.0.1:8000/stream-ecg"
chunk_size = 90  # Simulating 90 samples per packet (0.25 seconds)

print("📡 Starting real-time stream to the Cloud AI...")

# Stream data to the API chunk by chunk
for i in range(0, 15000, chunk_size):
    chunk = signal[i : i + chunk_size]
    
    try:
        response = requests.post(API_URL, json={
            "client_id": "patient_119",
            "signal": chunk
        })
        time.sleep(0.25) # Simulate hardware delay
        
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to the server. Is Uvicorn running?")
        break

print("🛑 Streaming Complete.")
