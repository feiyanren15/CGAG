import os
import cv2
import torch
import random
import numpy as np
from PIL import Image
from easydict import EasyDict
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from reader.reader import Get_Decode


class Trainset(Dataset):
    def __init__(self, dataset, is_train=True):
        # train or test
        self.train = is_train
        # Read source data
        self.data = EasyDict() 
        self.data.line = []
        self.root = dataset.image_path
        self.decode = Get_Decode(dataset.name)
        self.name = dataset.name

        # folder to list
        if dataset.isFolder:
            list_dir = os.listdir(dataset.label_path)
            list_dir.sort()
            root = dataset.label_path
            dataset.label_path = []
            for i in list_dir:
                dataset.label_path.append(os.path.join(root, i))
            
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
        # Read souce information
        line = self.data.line[idx]
        line = line.strip().split(" ")
        anno = self.decode(line)

        # image and label
        # image = Image.open(os.path.join(self.root, anno.face)).convert('RGB')
        image = cv2.imread(os.path.join(self.root, anno.face))
        gaze = np.array(anno.gaze2d.split(",")).astype("float")
        gaze = torch.from_numpy(gaze).type(torch.FloatTensor)
        if self.name == 'gaze360':
            head = None
        else:
            head = np.array(anno.head2d.split(",")).astype("float")
            head = torch.from_numpy(head).type(torch.FloatTensor)
        
        image = image[:, :, ::-1]
        image = Image.fromarray(image)
        image = self.transforms(image)
        
        # data and label
        data = EasyDict()
        data.face = anno.face
        data.image = image
        label = EasyDict()
        label.gaze = gaze
        if head is not None:
            label.head = head
        return data, label

def trainloader_ab(source, batch_size, is_train=True, shuffle=False, num_workers=0, device=None, drop_last=True):
    dataset = Trainset(source, is_train)
    print(f"-- [Read Data]: Source: {source.label_path}")
    print(f"-- [Read Data]: Total num: {len(dataset)}")
    if device is not None:
        load = DataLoader(dataset, batch_size=batch_size*len(device), shuffle=shuffle, num_workers=num_workers, drop_last=drop_last)
    else:
        load = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=drop_last)
    return load


class Trainset_zzz(Dataset):
    def __init__(self, dataset):
        # Read source data
        self.data = EasyDict() 
        self.data.line = []
        self.root = dataset.image_path
        self.decode = Get_Decode(dataset.name)
        self.name = dataset.name
        if dataset.isFolder:
            list_dir = os.listdir(dataset.label_path)
            list_dir.sort()
            root = dataset.label_path
            dataset.label_path = []
            for i in list_dir:
                dataset.label_path.append(os.path.join(root, i))
            
        if isinstance(dataset.label_path, list):
            for i in dataset.label_path:
                with open(i) as f: 
                    line = f.readlines()
                if dataset.header: 
                    line.pop(0)
                else:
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
        # Read souce information
        line = self.data.line[idx]
        line = line.strip().split(" ")
        anno = self.decode(line)

        # image and label
        image = cv2.imread(os.path.join(self.root, anno.face))
        gaze = np.array(anno.gaze2d.split(",")).astype("float")
        gaze = torch.from_numpy(gaze).type(torch.FloatTensor)

        image = image[:, :, ::-1]
        image = Image.fromarray(image)
        image = self.transforms(image)
        
        # data and label
        data = EasyDict()
        data.face = anno.face
        data.image = image
        label = EasyDict()
        label.gaze = gaze

        return data, label

def trainloader_ab_zzz(source, batch_size, shuffle=True, num_workers=0, device=None, drop_last=True):
    dataset = Trainset_zzz(source)
    print(f"-- [Read Data]: Dataset: {source.label_path}")
    print(f"-- [Read Data]: Total num: {len(dataset)}")
    if device is not None:
        load = DataLoader(dataset, batch_size=batch_size*len(device), shuffle=shuffle, num_workers=num_workers, drop_last=drop_last)
    else:
        load = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=drop_last)
    return load