import torch
import numpy as np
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


def main():
    checkpoint = torch.load("imu_model.pt")

    label_map = checkpoint["label_map"]
    reverse_map = {v: k for k, v in label_map.items()}

    model = IMUModel(len(label_map))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    stream_data = []

    print("Streaming...\n")

    while True:
        new_data = np.random.randn(6) * 6
        #read new data here
        stream_data.append(new_data)
        if len(stream_data) >= 50:
            window = np.array(stream_data[-50:])
            window = torch.tensor(window).unsqueeze(0).float()

            with torch.no_grad():
                pred = model(window)
                cls = pred.argmax(dim=1).item()

            print("Prediction:", reverse_map[cls])
    
if __name__ == "__main__":
    main()