import torch
import numpy as np
import torch.nn as nn
from fastapi import FastAPI, Request
import uvicorn
from collections import deque

WINDOW_SIZE = 200

class IMUModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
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
        x = x.permute(0, 2, 1)  # (B, T, 6) -> (B, 6, T)
        return self.net(x)

app = FastAPI()

checkpoint = torch.load("imu_model.pt", map_location="cpu")

label_map = checkpoint["label_map"]
reverse_map = {v: k for k, v in label_map.items()}

model = IMUModel(len(label_map))
model.load_state_dict(checkpoint["model_state"])
model.eval()

stream_buffer = deque(maxlen=WINDOW_SIZE)

@app.post("/data")
async def receive_imu(request: Request):
    payload = await request.json()

    # unwrap payload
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

    n = min(len(accel), len(gyro))

    new_samples = []
    for i in range(n):
        a = accel[i]
        g = gyro[i]

        new_samples.append([
            a["x"], a["y"], a["z"],
            g["x"], g["y"], g["z"]
        ])

    stream_buffer.extend(new_samples)

    if len(stream_buffer) < WINDOW_SIZE:
        return {
            "status": "buffering",
            "buffer_size": len(stream_buffer),
            "needed": WINDOW_SIZE
        }

    window = np.array(list(stream_buffer))  # (T, 6)
    mean = window.mean(axis=0)
    std = window.std(axis=0) + 1e-6

    window = (window - mean) / std

    window = torch.tensor(window).unsqueeze(0).float()  # (1, 600, 6)

    with torch.no_grad():
        pred = model(window)
        cls = pred.argmax(dim=1).item()

    label = reverse_map[cls]

    print("Prediction:", label)

    return {
        "status": "ok",
        "prediction": label,
        "buffer_size": len(stream_buffer)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)