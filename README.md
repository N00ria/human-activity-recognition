# iPhone Based Human Activity Recognition with IMU Sensors

A machine learning system that classifies human activities in real time 
using IMU sensor data collected from an iPhone.

## Overview
This project uses gyroscope and accelerometer data from a smartphone 
to classify human activities using a trained PyTorch model. The system 
recognizes Walking, Sitting, Running and Stair Climbing with 94% 
classification accuracy.

## Tech Stack
Python, PyTorch, FastAPI, pandas, NumPy, iPhone Sensor Logger

## Results
Achieved 94% classification accuracy across all activity classes on test data.

## Project Structure
- Data/ — Collected IMU data as CSV files
- Test/ — Test data
- imu_dataset.py — Dataset processing and loading
- imu_server.py — FastAPI server for streaming data
- run_model.py — Run model on test data
- run_model_on_stream.py — Run model on live streamed data
- train_model.py — Train the ML model
- imu_model.pt — Saved trained model

## Setup Instructions

1. Clone the repository
git clone <repo-url>

2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

3. Install dependencies
pip install fastapi uvicorn numpy pandas torch

## Data Collection
Use the Sensor Logger mobile app to collect IMU data. Place the phone 
in your right pant pocket upright and facing outward with both 
gyroscope and accelerometer readings on. Record data for Walking, 
Sitting, Running and Stairs. Export CSV files and place them into 
the Data/ folder with appropriate labels.

## Training the Model
python train_model.py

## Running the Model Offline
python run_model.py

## Running the Model in Real Time
python imu_server.py

Get your IP address:
ipconfig getifaddr en0

On your phone set the push URL to:
http://YOUR_IP:8000/data

Then start streaming from the Sensor Logger app.
