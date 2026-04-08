import os
import torch
import numpy as np
import pandas as pd
import torch.nn as nn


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
        x = x.permute(0, 2, 1)
        return self.net(x)


def load_test_windows(sample_dir, window_size=200, step=50):

    accel_file = os.path.join(sample_dir, "Accelerometer.csv")
    gyro_file  = os.path.join(sample_dir, "Gyroscope.csv")

    accel = pd.read_csv(accel_file)[['z','y','x']]
    gyro  = pd.read_csv(gyro_file)[['z','y','x']]

    data = np.hstack([
        accel.values,
        gyro.values
    ])

    windows = []

    for i in range(0, len(data) - window_size, step):
        windows.append(data[i:i+window_size])

    windows = torch.tensor(np.array(windows)).float()

    return windows


def main():

    checkpoint = torch.load("imu_model.pt")

    label_map = checkpoint["label_map"]
    reverse_map = {v:k for k,v in label_map.items()}

    model = IMUModel(len(label_map))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    test_dir = "Test/test2"

    windows = load_test_windows(test_dir)

    print("Number of windows:", windows.shape[0])

    
    with torch.no_grad():
        preds = model(windows)
        predicted_classes = preds.argmax(dim=1)

    print("Per-window predictions:")
    for i, c in enumerate(predicted_classes):
        print(f"Window {i+1}: {reverse_map[c.item()]}")

    counts = torch.bincount(predicted_classes)
    overall_pred = torch.argmax(counts).item()
    print("\nOverall prediction:", reverse_map[overall_pred])


if __name__ == "__main__":
    main()