import os
import cv2 
import torch
import random
import numpy as np
from PIL import Image
from easydict import EasyDict as edict
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from reader.affine_augmentation import MyRandomHorizontal, MyRotateTransform

def Decode_MPII(line):
    anno = edict()
    anno.name = line[0].split('/')[0]
    anno.face = line[0]
    anno.gaze2d = line[1]
    anno.head2d = line[2]
    return anno

def Decode_Diap(line):
    anno = edict()
    anno.face, anno.lefteye, anno.righteye = line[0], line[1], line[2]
    anno.name = line[3]
    anno.gaze3d, anno.head3d = line[4], line[5]
    anno.gaze2d, anno.head2d = line[6], line[7]
    return anno

def Decode_Gaze360(line):
    anno = edict()
    # anno.face, anno.lefteye, anno.righteye = line[0], line[1], line[2]
    anno.face = line[0]
    anno.gaze2d = line[1]
    anno.gaze3d = line[2]
    anno.head2d = line[3]
    anno.head3d = line[4]
    anno.name = line[5]
    return anno

def Decode_ETH(line):
    anno = edict()
    anno.face = line[0]
    anno.gaze2d = line[1]
    anno.head2d = line[2]
    anno.name = line[3]
    return anno

def Decode_RTGene(line):
    anno = edict()
    anno.face = line[0]
    anno.gaze2d = line[6]
    anno.head2d = line[7]
    anno.name = line[0]
    return anno

def Decode_HKFace(line):
    anno = edict()
    anno.face = line[0]
    anno.name = line[0]
    anno.gaze2d = line[1]
    anno.head2d = line[2]
    return anno

def Decode_Dict():
    mapping = edict()
    mapping.mpiigaze = Decode_MPII
    mapping.eyediap = Decode_Diap
    mapping.gaze360 = Decode_Gaze360
    mapping.ethtrain = Decode_ETH
    mapping.rtgene = Decode_RTGene
    mapping.hkface = Decode_HKFace
    return mapping

def long_substr(str1, str2):
    substr = ''
    for i in range(len(str1)):
        for j in range(len(str1)-i+1):
            if j > len(substr) and (str1[i:i+j] in str2):
                substr = str1[i:i+j]
    return len(substr)

def Get_Decode(name):
    mapping = Decode_Dict()
    keys = list(mapping.keys())
    name = name.lower()
    score = [long_substr(name, i) for i in keys]
    key  = keys[score.index(max(score))]
    return mapping[key]
    

class trainloader(Dataset): 
  def __init__(self, dataset, train=True):

    # Read source data
    self.data = edict() 
    self.data.line = []
    self.data.root = dataset.image
    self.data.decode = Get_Decode(dataset.name)
    # Data Augmentation 
    self.MyRot = MyRotateTransform(np.pi / 6)
    self.MyHor = MyRandomHorizontal(p=0.5)
    # train or test
    self.train = train

    if isinstance(dataset.label, list):
      for i in dataset.label:
        with open(i) as f: 
           line = f.readlines()
        if dataset.header: 
           line.pop(0)
        self.data.line.extend(line)

    else:

      with open(dataset.label) as f: 
        self.data.line = f.readlines()

      if dataset.header: 
        self.data.line.pop(0)

    self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(224),
            # transforms.RandomCrop(224),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    self.transforms_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(224),
            # transforms.CenterCrop(224),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])



  def __len__(self):
    return len(self.data.line)


  def __getitem__(self, idx):
    # Read souce information
    line = self.data.line[idx]
    line = line.strip().split(" ")
    anno = self.data.decode(line)

    img = Image.open(os.path.join(self.data.root, anno.face))
    # img = cv2.imread(os.path.join(self.data.root, anno.face))
    gaze = np.array(anno.gaze2d.split(",")).astype("float")
    gaze = torch.from_numpy(gaze).type(torch.FloatTensor)
    head = np.array(anno.head2d.split(",")).astype("float")
    head = torch.from_numpy(head).type(torch.FloatTensor)

    if self.train:
        # img, gaze, _ = self.MyRot(img, gaze)
        # img, gaze = self.MyHor(img, gaze)
        img = self.transforms(img)
        
    else:
        img = self.transforms_test(img)

    data = edict()
    data.face = img
    data.name = anno.name
    label = edict()
    label.gaze = gaze
    label.head = head

    return data, label

def loader(source, batch_size, train=True, shuffle=True, num_workers=0):
    dataset = trainloader(source, train)
    print(f"-- [Read Data]: Source: {source.label}")
    print(f"-- [Read Data]: Total num: {len(dataset)}")
    load = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return load

if __name__ == '__main__':
    source = edict()
    source.image = '../../dataset/'
    source.label = '../../dataset/xgaze_224/Label/train.label'
    dataset = loader(source, batch_size=2)
    data, label = dataset.__getitem__(0)
    print(data, label)
    import pdb
    pdb.set_trace()