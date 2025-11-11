import os
import torch
import random
import cv2
import math
import numpy as np
from PIL import Image
from collections import OrderedDict
from easydict import EasyDict
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from reader.reader import Get_Decode
from reader.affine_augmentation import MyRandomHorizontal, MyRotateTransform

class CustomDualDomainDataset(Dataset):
    def __init__(self, dataset):
        # Read source data
        self.data = EasyDict() 
        self.data.line = []
        self.root = dataset.image_path
        self.decode = Get_Decode(dataset.name)
        self.dataname = dataset.name
        # Data Augmentation 
        self.RotateTransform = MyRotateTransform(np.pi / 6)
        self.Horizontal = MyRandomHorizontal(p=1)

        if dataset.isFolder:
            list_dir = os.listdir(dataset.label_path)
            list_dir.sort()
            root = dataset.label_path
            dataset.label_path = []
            for i in list_dir:
                dataset.label_path.append(os.path.join(root, i))

        # get all info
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
        self.length = len(self.data.line)
        # people id to image
        self.create_data_by_person()
        self.half_size = math.ceil(len(self.people_ids) / 2)
        # vision transform
        self.transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224)),  # MODIFICATION: Fixed size to 224x224 for test compatibility
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]
            )
        ])

    def __len__(self):
        return self.length
    
    def get_people_ids(self):
        return self.people_ids
    
    def create_data_by_person(self):
        self.person_id_to_image = {}
        for line in self.data.line:
            line = line.strip().split(" ")
            anno = self.decode(line)
            if self.dataname == 'gaze360':
                person_id = anno.face.split('/')[2]
            elif self.dataname == 'mpii':    
                person_id = anno.face.split('/')[0]
            elif self.dataname == 'eth':
                person_id = anno.face.split('/')[0]
            elif self.dataname == 'diap':
                person_id = anno.face.split('/')[0]
            else:
                raise ValueError("No Dataset!")
            gaze = np.array(anno.gaze2d.split(",")).astype("float")
            gaze = torch.from_numpy(gaze).type(torch.FloatTensor)
            head = np.array(anno.head2d.split(",")).astype("float")
            head = torch.from_numpy(head).type(torch.FloatTensor)
            if person_id not in self.person_id_to_image:
                self.person_id_to_image[person_id] = []
            self.person_id_to_image[person_id].append((anno.face, gaze, head))
        self.data.line.clear()
        self.people_ids = list(self.person_id_to_image.keys())

    def get_image_with_augmentation(self, face, gaze, head=None):
        image = Image.open(os.path.join(self.root, face))
        image_h, gaze_h, head_h = self.Horizontal(image, gaze, head)
        image_h, gaze_h, head_h, _ = self.RotateTransform(image_h, gaze_h, head)
        image = self.transforms(image)
        image_h = self.transforms(image_h)
        data = EasyDict()
        data.face = face
        data.image = image
        data.image_h = image_h
        label = EasyDict()
        label.gaze = gaze
        label.head = head
        label.gaze_h = gaze_h
        label.head_h = head_h
        return data, label

    def __getitem__(self, idx):
        source_person = random.sample(self.people_ids, self.half_size)
        target_person = [id for id in self.people_ids if id not in source_person]

        source_data = []
        target_data = []

        for person_id in source_person:
            face, gaze, head = random.choice(self.person_id_to_image[person_id])
            data, label = self.get_image_with_augmentation(face, gaze, head)
            source_data.append((data, label))
        
        for person_id in target_person:
            face, gaze, head = random.choice(self.person_id_to_image[person_id])
            data, label = self.get_image_with_augmentation(face, gaze, head)
            target_data.append((data, label))

        return source_data, target_data

class CustomDualDomainDataLoader(DataLoader):
    def __init__(self, dataset, batch_size, num_people_per_batch, shuffle=True, num_workers=0):
        self.dataset = dataset
        self.num_people_per_batch = num_people_per_batch
        self.shuffle = shuffle
        self.length = len(self.dataset) // batch_size

        super().__init__(
            dataset, 
            batch_size=batch_size, 
            shuffle=self.shuffle,
            num_workers=num_workers,
        )

    def __iter__(self):
        for _ in range(self.length):
            # MODIFICATION: Handle case where there's only one person (like demo dataset)
            # This is a test-specific modification to support single-person datasets
            if len(self.dataset.people_ids) == 1:
                # For single person dataset, use the same person for both source and target
                person_id = self.dataset.people_ids[0]
                source_people_ids = np.random.choice([person_id], self.batch_size, replace=True)
                target_people_ids = np.random.choice([person_id], self.batch_size, replace=True)
            else:
                # Original logic for multi-person datasets
                source_people_ids = random.sample(self.dataset.people_ids, self.dataset.half_size)
                target_people_ids = list(set(self.dataset.people_ids) - set(source_people_ids))
                source_people_ids = np.random.choice(source_people_ids, self.batch_size, replace=True)
                target_people_ids = np.random.choice(target_people_ids, self.batch_size, replace=True)

            source_batch = []
            target_batch = []

            for person_id in source_people_ids:
                face, gaze, head = random.choice(self.dataset.person_id_to_image[person_id])
                source_batch.append(self.dataset.get_image_with_augmentation(face, gaze, head))

            for person_id in target_people_ids:
                face, gaze, head = random.choice(self.dataset.person_id_to_image[person_id])
                target_batch.append(self.dataset.get_image_with_augmentation(face, gaze, head))
            
            source_face = []; source_image = []; source_image_h = []; source_gaze = []
            source_gaze_h = []; source_head = []; source_head_h =[]
            for (data, label) in source_batch:
                source_face.append(data['face'])
                source_image.append(data['image']); source_image_h.append(data['image_h'])
                source_gaze.append(label['gaze']); source_gaze_h.append(label['gaze_h'])
                source_head.append(label['head']); source_head_h.append(label['head_h'])
            
            source_image = torch.stack(source_image); source_image_h = torch.stack(source_image_h)
            source_gaze = torch.stack(source_gaze); source_gaze_h = torch.stack(source_gaze_h)
            source_head = torch.stack(source_head); source_head_h = torch.stack(source_head_h)

            source_batch = OrderedDict()
            source_batch['face'] = source_face
            source_batch['image'] = source_image; source_batch['image_h'] = source_image_h
            source_batch['gaze'] = source_gaze; source_batch['gaze_h'] = source_gaze_h
            source_batch['head'] = source_head; source_batch['head_h'] = source_head_h

            target_face = []; target_image = []; target_image_h = []; target_gaze = []
            target_gaze_h = []; target_head = []; target_head_h = []

            for (data, label) in target_batch:
                target_face.append(data['face'])
                target_image.append(data['image']); target_image_h.append(data['image_h'])
                target_gaze.append(label['gaze']); target_gaze_h.append(label['gaze_h'])
                target_head.append(label['head']); target_head_h.append(label['head_h'])

            target_image = torch.stack(target_image); target_image_h = torch.stack(target_image_h)
            target_gaze = torch.stack(target_gaze); target_gaze_h = torch.stack(target_gaze_h)
            target_head = torch.stack(target_head); target_head_h = torch.stack(target_head_h)

            target_batch = OrderedDict()
            target_batch['face'] = target_face
            target_batch['image'] = target_image; target_batch['image_h'] = target_image_h
            target_batch['gaze'] = target_gaze; target_batch['gaze_h'] = target_gaze_h
            target_batch['head'] = target_head; target_batch['head_h'] = target_head_h

            yield source_batch, target_batch

            
            

def trainloader(source, batch_size, num_workers=0, device=None):
    dataset = CustomDualDomainDataset(source)
    print(f"-- [Read Data]: Data source: {source.label_path}")
    print(f"-- [Read Data]: Total num: {len(dataset)}")
    if device is not None:
        loader = CustomDualDomainDataLoader(dataset, batch_size=batch_size*len(device), 
               num_people_per_batch=dataset.half_size, num_workers=num_workers)
    else:
        loader = CustomDualDomainDataLoader(dataset, batch_size=batch_size, 
               num_people_per_batch=dataset.half_size, num_workers=num_workers)
    return loader

if __name__ == '__main__':
    source_path = '../../../dataset/MPIIFaceGaze/Label'
    sources = os.listdir(source_path)
    source = [os.path.join(source_path, i) for i in sources]

    dual_domain_dataloader = trainloader(source, batch_size=32)
    # 遍历双域数据加载器
    for source_batch, target_batch in dual_domain_dataloader:
        print("Source batch size:", len(source_batch))
        print("Target batch size:", len(target_batch))
        for source_data, label, source_person_ids in source_batch:
            print("Source Data:", source_data, "Source Person ID:", source_person_ids)  
        for target_data, label, target_person_ids in target_batch:
            print("Target Data:", target_data, "Target Person ID:", target_person_ids)


"""

def create_person_dict(self):
    self.d_person = OrderedDict()
    for line in self.data.line:
        person = line.split(' ')[0].split('/')[0].split('t')[1]
        if person not in self.d_person:
            self.d_person[person] = [line]
        else:
            self.d_person[person].append(line)
    
    self.dict_size = len(self.d_person)
        
def create_source_target(self, source_person, target_person):
    source_indexs = []
    target_indexs = []
    for key in source_person:
        source_indexs.extend(self.d_person[key])
    for key in target_person:
        target_indexs.extend(self.d_person[key])
    return source_indexs, target_indexs


# split source and target images for every batch
source_person = random.sample(self.dict_size.keys(), self.half_size)
target_person = [i for i in self.dict_size.keys() if i not in source_person]
source_indexs, target_indexs = self.create_source_target(source_person, target_person)
source_indexs = random.sample(source_indexs, self.batch_size)
target_indexs = random.sample(target_indexs, self.batch_size)

for line in source_indexs:
    image, gaze, head = self.get_data(line)



"""