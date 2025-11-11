import os
import torch
import random
import numpy as np
from PIL import Image
from collections import OrderedDict
from easydict import EasyDict
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from reader.reader import Get_Decode
from reader.affine_augmentation import MyRandomHorizontal, MyRotateTransform

class Trainset(Dataset):
    def __init__(self, dataset):
        # Read source data
        self.data = EasyDict() 
        self.data.line = []
        self.root = dataset.image_path
        self.decode = Get_Decode(dataset.name)
        
        if isinstance(dataset.label_path, list):
            for i in dataset.label_path:
                with open(i) as f: 
                    line = f.readlines()
                if dataset.header: 
                    line.pop(0)
                self.data.line.extend(line)
        else:
            with open(dataset.label_path) as f: 
                self.data.line = f.readlines()
            if dataset.header: 
                self.data.line.pop(0)

        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(224),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    def __len__(self):
        return len(self.data.line)
    
    def __getitem__(self, idx): 
        # Read source information
        line = self.data.line[idx]
        line = line.strip().split(" ")
        anno = self.decode(line)
        # image and label
        image = Image.open(os.path.join(self.root, anno.face)).convert('RGB')
        gaze = np.array(anno.gaze2d.split(",")).astype("float")
        gaze = torch.from_numpy(gaze).type(torch.FloatTensor)
        head = np.array(anno.head2d.split(",")).astype("float")
        head = torch.from_numpy(head).type(torch.FloatTensor)
        # data transform
        image = self.transforms(image)
        # data and label
        data = EasyDict()
        data.face = anno.face
        data.image = image
        label = EasyDict()
        label.gaze = gaze
        label.head = head
        return data, label


def testloader(source, batch_size, num_workers=0, device=None):
    dataset = Trainset(source)
    print(f"-- [Read Data]: Source: {source.label_path}")
    print(f"-- [Read Data]: Total num: {len(dataset)}")
    if device is not None:
        load = DataLoader(dataset, batch_size=batch_size*len(device), shuffle=False, num_workers=num_workers, drop_last=False)
    else:
        load = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
    return load
