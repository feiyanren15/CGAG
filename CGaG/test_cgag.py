import os
import sys
import time
import yaml
import torch
import random
import argparse
import numpy as np
from torchvision import transforms
from itertools import cycle
sys.path.append(os.pardir)
sys.path.append(os.getcwd())
from utils.ctools import DictDumps
from easydict import EasyDict
from torch.utils.tensorboard import SummaryWriter
from reader.reader_test import testloader
from torchvision.utils import make_grid
from model.trainer import CGaG
from utils.gtools import gazeto3d, angular

def send_data_dict_to_gpu(data, device):
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            data[k] = v.to(device[0], non_blocking=True)
    return data

def main(train, test):
    # config
    load = test.load
    params = train.params
    print(f"Device:{params.device}")
    # Trainer
    print("===> Trainer building <===")
    trainer = CGaG(params)
    # model path and log path
    modelpath = os.path.join(train.save.metapath, train.save.folder, f"checkpoint/")
    logpath = os.path.join(train.save.metapath, train.save.folder, f"{test.savename}")
    if not os.path.exists(logpath):
        os.makedirs(logpath)

    # Dataset
    print("===> DataLoader building <===")
    if test.data.isFolder:
        label_list = os.listdir(test.data.label_path)
        label_list.sort()
        test.data.label_path = [os.path.join(test.data.label_path, label) for label in label_list]

    loader_t = testloader(test.data, batch_size=128, num_workers=4, device=params.device)

    begin = load.begin_step; end = load.end_step; step = load.steps

    # Testing
    print("===> Testing <===")
    
    for saveiter in range(begin, end+step, step):

        print(f"Test {saveiter}")
        # ===> load weight <===
        
        statedict = torch.load(os.path.join(modelpath, f"ckpt_{saveiter}_{train.save.model_name}.pth"))
        trainer.load_state_dict(statedict, strict=True)
        trainer.eval()

        accs = 0
        count = 0

        logname = f"{saveiter}.log"

        outfile = open(os.path.join(logpath, logname), 'w')
        outfile.write("name results gts\n")

        with torch.no_grad():

            for _, (data_t, label_t) in enumerate(loader_t):

                # Acquire data
                data_t = send_data_dict_to_gpu(data_t, params.device)
                label_t = send_data_dict_to_gpu(label_t, params.device)
                names = data_t['face']
                gazes = trainer.test(data_t=data_t)  
                
                for k, gaze in enumerate(gazes):

                    gaze = gaze.cpu().detach().numpy()
                    gt = label_t['gaze'].cpu().numpy()[k]

                    count += 1                
                    accs += angular(gazeto3d(gaze), gazeto3d(gt))

                    name = [names[k]]
                    gaze = [str(u) for u in gaze] 
                    gt = [str(u) for u in gt]
                    log = name + [",".join(gaze)] + [",".join(gt)]
                    outfile.write(" ".join(log) + "\n") 

            loger = f"[{saveiter}] Total Num: {count}, avg: {accs/count}"
            outfile.write(loger)
            print(loger)
        outfile.close()    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Pytorch Basic Model Training')
    parser.add_argument('-s', '--config', type=str, help='Path to the config file.')
    args = parser.parse_args()
    config = EasyDict(yaml.load(open(args.config), Loader=yaml.FullLoader))

    print("=======================>(Begin) Config of training<======================")
    print(DictDumps(config))
    print("=======================>(End) Config of training<======================")

    main(config.train, config.test)

