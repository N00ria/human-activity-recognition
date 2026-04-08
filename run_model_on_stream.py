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


class IMUStreamProcessor:
    def __init__(self, model, reverse_map, window_size=200, step=50):
        self.model = model
        self.reverse_map = reverse_map
        self.window_size = window_size
        self.step = step

        self.buffer = []
        self.counter = 0

    def add_sample(self, sample):
        self.buffer.append(sample)
        self.counter += 1

        if len(self.buffer) >= self.window_size and self.counter % self.step == 0:
            window = np.array(self.buffer[-self.window_size:])
            window = torch.tensor(window).unsqueeze(0).float()

            with torch.no_grad():
                pred = self.model(window)
                cls = pred.argmax(dim=1).item()

            print(f"Prediction: {self.reverse_map[cls]}")


def main():
    label_map = {"walking": 0, "running": 1, "idle": 2}
    reverse_map = {v: k for k, v in label_map.items()}

    model = IMUModel(len(label_map))
    model.eval()

    stream_data = np.random.randn(1000, 6)

    processor = IMUStreamProcessor(model, reverse_map)

    print("Streaming...\n")

    for sample in stream_data:
        processor.add_sample(sample)


if __name__ == "__main__":
    main()