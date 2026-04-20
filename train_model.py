import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from imu_dataset import IMUDataset


class IMUModel(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        #CNN model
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
        #reshape input
        x = x.permute(0, 2, 1)

        return self.net(x)


def main():

    root_dir = "Data"

    #load dataset from folder
    dataset = IMUDataset(root_dir)

    print("Total samples:", len(dataset))
    print("Labels:", dataset.label_map)

    total_size = len(dataset)

    #split into train, val, and test
    train_size = int(0.7 * total_size)
    val_size   = int(0.15 * total_size)
    test_size  = total_size - train_size - val_size

    train_set, val_set, test_set = random_split(
        dataset,
        [train_size, val_size, test_size]
    )

    #create dataloaders for batching
    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_set, batch_size=32)
    test_loader  = DataLoader(test_set, batch_size=32)


    num_classes = len(dataset.label_map)

    #build model
    model = IMUModel(num_classes)

    #loss function for classification
    loss_fn = nn.CrossEntropyLoss()

    #optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


    epochs = 3


    for epoch in range(epochs):

        model.train()

        train_loss = 0

        #training loop
        for X, y in train_loader:

            pred = model(X)

            loss = loss_fn(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()


        model.eval()

        val_loss = 0

        #validation loop
        with torch.no_grad():

            for X, y in val_loader:

                pred = model(X)

                loss = loss_fn(pred, y)

                val_loss += loss.item()


        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")
        print()


    model.eval()

    correct = 0
    total = 0

    #test model on unseen data
    with torch.no_grad():

        for X, y in test_loader:

            pred = model(X)

            predicted = pred.argmax(dim=1)

            correct += (predicted == y).sum().item()

            total += y.size(0)


    print("Test Accuracy:", correct / total)


    #save trained model and label map
    torch.save({
        "model_state": model.state_dict(),
        "label_map": dataset.label_map
    }, "imu_model.pt")

    print("saved")


if __name__ == "__main__":
    #run training script
    main()