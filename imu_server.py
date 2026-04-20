import torch
import numpy as np
import torch.nn as nn
from fastapi import FastAPI, Request
import uvicorn
from collections import deque

WINDOW_SIZE = 200  #time steps needed for a prediction

class IMUModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        #CNN model for classifying IMU data
        self.net = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=5),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        return self.net(x)

app = FastAPI()

#load saved model
checkpoint = torch.load("imu_model.pt", map_location="cpu")

#get label mappings
label_map = checkpoint["label_map"]
reverse_map = {v: k for k, v in label_map.items()}

#rebuild model/load trained weights
model = IMUModel(len(label_map))
model.load_state_dict(checkpoint["model_state"])
model.eval()  #set model to eval mode

#rolling buffer to keep most recent samples
stream_buffer = deque(maxlen=WINDOW_SIZE)

@app.post("/data")
async def receive_imu(request: Request):
    #JSON data from phone
    payload = await request.json()

    #unwrap payload
    data = payload
    if isinstance(payload, dict):
        for key in ["data", "sensorData", "sensors", "payload"]:
            if key in payload:
                data = payload[key]
                break
    if not isinstance(data, list):
        return {"status": "bad format"}

    accel = []
    gyro = []

    #separate accel and gyro readings
    for item in data:
        if not isinstance(item, dict):
            continue

        name = item.get("name", "").lower()
        values = item.get("values")

        if not values:
            continue

        if "accel" in name:
            accel.append(values)

        elif "gyro" in name:
            gyro.append(values)

    #use readings we have
    n = min(len(accel), len(gyro))

    new_samples = []
    for i in range(n):
        a = accel[i]
        g = gyro[i]

        #combine accel/gyro into one 6 part sample
        new_samples.append([
            a["z"], a["y"], a["x"],
            g["z"], g["y"], g["x"]
        ])

    #add new samples into buffer
    stream_buffer.extend(new_samples)

    #wait until enough data is collected
    if len(stream_buffer) < WINDOW_SIZE:
        return {
            "status": "buffering",
            "buffer_size": len(stream_buffer),
            "needed": WINDOW_SIZE
        }

    window = np.array(list(stream_buffer))
    mean = window.mean(axis=0)
    std = window.std(axis=0) + 1e-6

    #normalize current window before prediction
    window = (window - mean) / std

    #turn window into tensor and add batch dim
    window = torch.tensor(window).unsqueeze(0).float()

    #run model
    with torch.no_grad():
        pred = model(window)
        cls = pred.argmax(dim=1).item()

    #convert predicted to label name
    label = reverse_map[cls]

    print("Prediction:", label)

    return {
        "status": "ok",
        "prediction": label,
        "buffer_size": len(stream_buffer)
    }

if __name__ == "__main__":
    #start server
    uvicorn.run(app, host="0.0.0.0", port=8000)