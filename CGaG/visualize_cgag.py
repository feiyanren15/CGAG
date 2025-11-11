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
from utils.ctools import GetLR
from utils.ctools import TimeCounter
from utils.ctools import DictDumps
from easydict import EasyDict
from PIL import Image
from torch.utils.tensorboard import SummaryWriter
from reader.reader_cross import trainloader
from torchvision.utils import make_grid
from utils.vis_img import crop_image
from model.trainer import CGaG
from torchvision.transforms import ToPILImage


def send_data_dict_to_gpu(data, device):
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            data[k] = v.to(device[0], non_blocking=True)
    return data

def tensor2image(tensor):
    # array = tensor.cpu().detach().numpy()
    # array = np.transpose(array, (1, 2, 0))
    # array = (array * 255).astype(np.uint8)
    # image = Image.fromarray(array)
    image = ToPILImage()(tensor)
    return image

def vis_image(train, test):
    # select random some samples to visualization
    load = test.load
    params = train.params
    begin = load.begin_step; end = load.end_step; step = load.steps
    trainer = CGaG(params)
    modelpath = os.path.join(train.save.metapath, train.save.folder, f"checkpoint/")
    loader_s = trainloader(test.data_s, batch_size=30, num_workers=2, device=params.device)
    loader_t = trainloader(test.data_t, batch_size=30, num_workers=2, device=params.device)
    t_iter = iter(loader_t)
    save_path = os.path.join(train.save.metapath, train.save.folder, f"{test.visname}")
    for saveiter in range(begin, end+step, step):
        print(f"Visualize {saveiter}") 
        trainer.train()
        print(os.path.join(modelpath, f"ckpt_{saveiter}_{train.save.model_name}.pth"))
        statedict = torch.load(os.path.join(modelpath, f"ckpt_{saveiter}_{train.save.model_name}.pth"))
        trainer.load_state_dict(statedict, strict=False)
        cnt = 0
        for idx, (data_s, label_s) in enumerate(loader_s):
            # Acquire data
            try:
                data_t, label_t = next(t_iter)
            except:
                t_iter = iter(loader_t)
            
            data_s = send_data_dict_to_gpu(data_s, params.device)
            data_t = send_data_dict_to_gpu(data_t, params.device)

            output = trainer.visual_backRec(data_s, data_t)
            invTrans = transforms.Normalize(mean = [-1.0, -1.0, -1.0], std = [2.0, 2.0, 2.0])
            s = make_grid(invTrans(data_s['image']))
            t = make_grid(invTrans(data_t['image']))
            s2t = make_grid(invTrans(output['s2t']))
            t2s = make_grid(invTrans(output["t2s"]))
            s2t_ = make_grid(invTrans(output["s2t_"]))
            t2s_ = make_grid(invTrans(output["t2s_"]))

            s = tensor2image(s)
            t = tensor2image(t)
            s2t = tensor2image(s2t)
            t2s = tensor2image(t2s)
            s2t_ = tensor2image(s2t_)
            t2s_ = tensor2image(t2s_)

            l_image = [s, s2t, s2t_, t, t2s, t2s_]
            # import pdb
            # pdb.set_trace()
            all_image = []
            for img in l_image:
                all_image.append(crop_image(img))
            for i in range(len(all_image[0])):
                s = all_image[0][i]
                s2t = all_image[1][i]
                s2t_ = all_image[2][i]
                t = all_image[3][i]
                t2s = all_image[4][i]
                t2s_ = all_image[5][i]
                im_con = np.concatenate((s, t, s2t, s2t_, t2s, t2s_), axis=1)
                im_save = Image.fromarray(np.uint8(im_con))
                if not os.path.exists(os.path.join(save_path, str(saveiter))):
                    os.makedirs(os.path.join(save_path, str(saveiter)))
                im_save.save(os.path.join(save_path, str(saveiter), f'{str(saveiter)}_{str(cnt)}.png'))
                cnt += 1

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Pytorch Basic Model Training')
    parser.add_argument('-s', '--config', type=str,
                        help='Path to the config file.')
    args = parser.parse_args()
    config = EasyDict(yaml.load(open(args.config), Loader=yaml.FullLoader))

    print("=======================>(Begin) Config of training<======================")
    print(DictDumps(config))
    print("=======================>(End) Config of training<======================")

    vis_image(config.train, config.test)
