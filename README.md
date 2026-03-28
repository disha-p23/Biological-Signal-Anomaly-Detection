# Real-Time Heartbeat Anomaly Detection 🫀



https://github.com/user-attachments/assets/eecb6fe8-c8e3-4bec-9f77-a7c2884d9025



This project is a real-time system designed to simulate streaming ECG (Electrocardiogram) sensor data, process it through a deep learning Autoencoder model, and visually flag heartbeat anomalies as they happen.

##  Features
* **Patient Simulator (`simulate_sensor.py`):** Acts as a real-time data stream, generating heartbeat signals as if from a live patient.
* **FastAPI Backend (`FastAPIserver1.py`):** Receives the stream and runs predictions instantly.
* **Autoencoder Anomaly Detection:** Uses PyTorch (`ecg_autoencoder.pth`) and ONNX (`beat_autoencoder.onnx`) models trained to recognize normal heartbeats and flag abnormal shapes.
* **Live Dashboard (`dashboard`):** A web interface to watch the live ECG graph and see anomalies highlighted in real-time.
* **Jupyter Notebooks:** Includes experimental training notebooks for data analysis (`LiveAnomaly1.0.ipynb`, `LiveStreaming1.1.ipynb`) and model conversion (`TorchToONNX1.2.ipynb`).

---

##  How to run the complete project from scratch:

You will need 3 separate terminals (Anaconda Prompts) running at the same time:

### --- TERMINAL 1: Start the Backend Server ---
1. Open Anaconda Prompt
2. `conda activate ecg_env`
3. `cd Downloads\Proj-1`
4. `uvicorn FastAPIserver1:app --reload`

### --- TERMINAL 2: Start the Dashboard Website ---
1. Open a new Anaconda Prompt
2. `cd Downloads\Proj-1\dashboard`
3. `python -m http.server 8080`
4. Open your web browser and go to http://localhost:8080

### --- TERMINAL 3: Start the Patient Data Simulator ---
1. Open a new Anaconda Prompt
2. `conda activate ecg_env`
3. `cd Downloads\Proj-1`
4. `python simulate_sensor.py`

*(Once the 3rd terminal reads "Starting real-time stream...", check your browser to watch the live anomalies being drawn!)*

---


