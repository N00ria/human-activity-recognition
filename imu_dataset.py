import os #work with folders and filepaths
import numpy as np #work with arrays and stacking data
import pandas as pd #ead csv files
import torch #pytoch sensors
from torch.utils.data import Dataset

class IMUDataset(Dataset):
    def __init__(self, root_dir, window_size=200, step=50):
        self.samples = [] #all windows
        self.labels = [] #alll lablel for each windwo

        self.window_size = window_size
        self.step = step

        #get all class folders
        classes = sorted(
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        )
        self.label_map = {c:i for i,c in enumerate(classes)}  #map each class to num

        #loop through classes
        for label in classes:

            class_dir = os.path.join(root_dir, label)

            #loop through samples
            for sample in os.listdir(class_dir):

                sample_dir = os.path.join(class_dir, sample)

                if not os.path.isdir(sample_dir):
                    continue

                accel_file = os.path.join(sample_dir, "Accelerometer.csv")
                gyro_file  = os.path.join(sample_dir, "Gyroscope.csv")

                #read accel and gyro data
                accel = pd.read_csv(accel_file)
                gyro  = pd.read_csv(gyro_file)

                accel = accel[['z','y','x']]
                gyro  = gyro[['z','y','x']]

                #combine both sensors
                data = np.hstack([
                    accel.values,
                    gyro.values
                ])

                #create sliding windows from the full sequence
                for i in range(0, len(data)-window_size, step):

                    window = data[i:i+window_size]

                    self.samples.append(window)
                    self.labels.append(self.label_map[label])

        #convert lists into tensors for training
        self.samples = torch.tensor(np.array(self.samples)).float()
        self.labels  = torch.tensor(self.labels).long()


    def __len__(self):
        #get total num of windows
        return len(self.samples)

    def __getitem__(self, idx):
        x = self.samples[idx]

        #normalize each window so vals are on same scale
        mean = x.mean(dim=0)
        std = x.std(dim=0) + 1e-6
        x = (x - mean) / std

        return x, self.labels[idx]
