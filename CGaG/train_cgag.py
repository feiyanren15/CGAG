import os
import sys
import time
import yaml
import torch
import random
import argparse
import numpy as np
from torchvision import transforms
sys.path.append(os.pardir)
sys.path.append(os.getcwd())
from utils.ctools import GetLR
from utils.ctools import TimeCounter
from utils.ctools import DictDumps
from easydict import EasyDict
from torch.utils.tensorboard import SummaryWriter
from collections import OrderedDict
from reader.reader_cross import trainloader
from reader.reader_ab import trainloader_ab
from torchvision.utils import make_grid
from model.trainer import CGaG


def setup_seed(seed=1224):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def send_data_dict_to_gpu(dataset, device):
    data = OrderedDict()
    label = OrderedDict()
    for k, v in dataset.items():
        if isinstance(v, torch.Tensor):
            if k == 'image' or k == 'image_h':
                data[k] = v.to(device[0], non_blocking=True)
            else:
                label[k] = v.to(device[0], non_blocking=True)
        else:
            data[k] = v
    dataset.clear()
    return data, label

def main(config):
    # random seed
    setup_seed()
    # config
    params = config.params
    save = config.save
    print(f"Device:{params.device}")
    # tensorboard
    writer = None
    if config.use_tensorboard:
        writer = SummaryWriter(log_dir=config.tensorboard_path)
    # Trainer
    print("===> Trainer building <===")
    trainer = CGaG(params)
    trainer.train() 
    
    # pretrain weight
    if config.pretrain.enable:
        trainer.load_state_dict(torch.load(config.pretrain.path), strict=True)

    # Dataset
    print("===> DataLoader building <===")
    dual_domain_dataloader = trainloader(config.data, batch_size=params.batch_size, num_workers=4, device=params.device)

    if config.ab:
        print("===> DataLoader for ab building <===")
        ab_s_loader = trainloader_ab(config.ab_s, batch_size=params.batch_size, num_workers=2, device=params.device)
        ab_t_loader = trainloader_ab(config.ab_t, batch_size=params.batch_size, num_workers=2, device=params.device)

    total = len(dual_domain_dataloader) * params.epoch
    length = len(dual_domain_dataloader)
    
    savepath = os.path.join(save.metapath, save.folder, f"checkpoint")
    os.makedirs(savepath, exist_ok=True)

    # time count
    timer = TimeCounter(total)

    # Training
    print("===> Training <===")
    for epoch in range(1, params.epoch + 1):

        for idx, (source_batch, target_batch) in enumerate(dual_domain_dataloader):
            data_s, label_s = send_data_dict_to_gpu(source_batch, params.device)
            data_t, label_t = send_data_dict_to_gpu(target_batch, params.device)

            loss_dict, output = trainer.gen_backRec_update(data_s, data_t, label_s, label_t, params)
            loss_dict_2 = trainer.dis_update(data_s, data_t, params)

            if writer is not None:
                add_scalar_loss(writer, loss_dict, idx)
                add_scalar_loss(writer, loss_dict_2, idx)

            rest = timer.step()/3600
            if idx % 25 == 0:
                train_log = f"[{epoch}/{params.epoch}]: " + f"[{idx}/{length}] " +\
                            loss_log(loss_dict) +\
                            loss_log(loss_dict_2) +\
                            f"generator_lr:{GetLR(trainer.gen_opt)} " +\
                            f"discriminator_lr:{GetLR(trainer.dis_opt)} " +\
                            f"rest time:{rest:.2f}h"
                print(time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time())), train_log)

            if idx % 50 == 0 and writer is not None:
                add_image(writer, output, data_s, data_t, epoch, idx/50)

            if epoch % save.step == 0:
                torch.save(trainer.state_dict(), os.path.join(savepath, f"ckpt_{epoch}_{save.model_name}.pth"))
    if config.ab:
        for i, (s, t) in enumerate(zip(ab_s_loader, ab_t_loader)):
            ab_s, _ = s
            ab_t, _ = t
            vis_ab_output = trainer.visual_backRec(ab_s, ab_t)
            ab_vis(vis_ab_output, ab_s, ab_t, 0, i)       
        
def send_data_dict_to_gpu_ab(data, device):
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            data[k] = v.to(device[0], non_blocking=True)
    return data

def loss_log(loss_dict):
    s = ''
    for key, value in loss_dict.items():
        s += f'{key}: {value:.6f} '
    return s

def add_scalar_loss(writer, loss_dict, cnt):
    for key, value in loss_dict.items():
        loss_dict[key] = value.detach()
        writer.add_scalar(f"train/{key}", loss_dict[key], cnt)

def add_image(writer, output, data_s, data_t, epoch, cnt):
    invTrans = transforms.Normalize(mean = [-1.0, -1.0, -1.0], std = [2.0, 2.0, 2.0])
    writer.add_image(f"{epoch}_{cnt}_s", make_grid(invTrans(data_s['image'])), cnt)
    writer.add_image(f"{epoch}_{cnt}_t", make_grid(invTrans(data_t['image'])), cnt)
    writer.add_image(f"{epoch}_{cnt}_s2t", make_grid(invTrans(output["s2t"])), cnt)
    writer.add_image(f"{epoch}_{cnt}_t2s", make_grid(invTrans(output["t2s"])), cnt)
    writer.add_image(f"{epoch}_{cnt}_s2t_", make_grid(invTrans(output["s2t_"])), cnt)
    writer.add_image(f"{epoch}_{cnt}_t2s_", make_grid(invTrans(output["t2s_"])), cnt)
    writer.add_image(f"{epoch}_{cnt}_s_", make_grid(invTrans(output["s_"])), cnt)
    writer.add_image(f"{epoch}_{cnt}_t_", make_grid(invTrans(output["t_"])), cnt)


def ab_vis(output, data_s, data_t, epoch, idx):
    save_root = './ab_vis'
    save_path = os.path.join(save_root, str(epoch)+str(idx))
    os.makedirs(save_path, exist_ok=True)
    invTrans = transforms.Normalize(mean = [-1.0, -1.0, -1.0], std = [2.0, 2.0, 2.0])
    s = make_grid(invTrans(data_s['image'])).cpu()
    t = make_grid(invTrans(data_t['image'])).cpu()
    s2t = make_grid(invTrans(output["s2t"])).cpu()
    t2s = make_grid(invTrans(output["t2s"])).cpu()
    s2t_ = make_grid(invTrans(output["s2t_"])).cpu()
    t2s_ = make_grid(invTrans(output["t2s_"])).cpu()
    s_ = make_grid(invTrans(output["s_"])).cpu()
    t_ = make_grid(invTrans(output["t_"])).cpu()

    to_pil = transforms.ToPILImage()
    s = to_pil(s)
    t = to_pil(t)
    s2t = to_pil(s2t)
    t2s = to_pil(t2s)
    s2t_ = to_pil(s2t_)
    t2s_ = to_pil(t2s_)

    image_set = [s, s2t, s2t_, t, t2s, t2s_]
    
    from utils.vis_img import stitched_image_2
    stitched_image_2(image_set, save_path=save_path)



if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Pytorch Basic Model Training')
    parser.add_argument('-s', '--config', type=str,
                        help='Path to the config file.')
    args = parser.parse_args()
    config = EasyDict(yaml.load(open(args.config), Loader=yaml.FullLoader))

    print("=======================>(Begin) Config of training<======================")
    print(DictDumps(config))
    print("=======================>(End) Config of training<======================")

    main(config.train)

