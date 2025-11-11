import torch
import random
import numpy as np
import os, yaml
import argparse
from PIL import Image
from easydict import EasyDict
from torchvision import transforms
from torchvision.utils import make_grid
from model.trainer import CGaG
from reader.reader_ab import trainloader_ab, trainloader_ab_zzz
# from utils.ctools import send_data_dict_to_gpu_ab

def send_data_dict_to_gpu_ab(data, device):
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            data[k] = v.to(device[0], non_blocking=True)
    return data

def setup_seed(seed=1224):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def exchange_vis_two(output, idx):
    save_root = './exchange_gaze_vis/eth2eth'
    save_path = os.path.join(save_root, str(idx))
    os.makedirs(save_path, exist_ok=True)

    invTrans = transforms.Normalize(mean = [-1.0, -1.0, -1.0], std = [2.0, 2.0, 2.0])
    s = make_grid(invTrans(output['s'])).cpu()
    t = make_grid(invTrans(output['t'])).cpu()
    s2t = make_grid(invTrans(output['s2t'])).cpu()
    t2s = make_grid(invTrans(output['t2s'])).cpu()
    s2t_ = make_grid(invTrans(output['s2t_'])).cpu()
    t2s_ = make_grid(invTrans(output['t2s_'])).cpu()
    s_ = make_grid(invTrans(output['s_'])).cpu()
    t_ = make_grid(invTrans(output['t_'])).cpu()

    to_pil = transforms.ToPILImage()

    s = to_pil(s)
    t = to_pil(t)
    s2t = to_pil(s2t)
    t2s = to_pil(t2s)
    s2t_ = to_pil(s2t_)
    t2s_ = to_pil(t2s_)
    s_ = to_pil(s_)
    t_ = to_pil(t_)

    s.save(os.path.join(save_path, 's.png'))
    t.save(os.path.join(save_path, 't.png'))
    s2t.save(os.path.join(save_path, 's2t.png'))
    t2s.save(os.path.join(save_path, 't2s.png'))
    s2t_.save(os.path.join(save_path, 's2t_.png'))
    t2s_.save(os.path.join(save_path, 't2s_.png'))
    # s_.save(os.path.join(save_path, 's_.png'))
    # t_.save(os.path.join(save_path, 't_.png'))

def mix_vis_domain(mix_img, data_s, data_t, idx, alhpa, second):
    save_root = './mix_domain'
    save_path = os.path.join(save_root, str(idx), second, str(idx)+'_'+str(alhpa))
    os.makedirs(save_path, exist_ok=True)
    invTrans = transforms.Normalize(mean = [-1.0, -1.0, -1.0], std = [2.0, 2.0, 2.0])
    s = make_grid(invTrans(data_s['image'])).cpu()
    t = make_grid(invTrans(data_t['image'])).cpu()
    mix_img = make_grid(invTrans(mix_img)).cpu()

    to_pil = transforms.ToPILImage()
    s = to_pil(s)
    t = to_pil(t)
    mix_img = to_pil(mix_img)

    s.save(os.path.join(save_path, 's.png'))
    t.save(os.path.join(save_path, 't.png'))
    mix_img.save(os.path.join(save_path, 'mix_img.png'))

def mix_vis_three(mix_img, data_s, data_t, data_t_ano, idx, alhpa, second):
    save_root = './mix'
    save_path = os.path.join(save_root, str(idx), second, str(idx)+'_'+str(alhpa))
    os.makedirs(save_path, exist_ok=True)
    invTrans = transforms.Normalize(mean = [-1.0, -1.0, -1.0], std = [2.0, 2.0, 2.0])
    s = make_grid(invTrans(data_s['image'])).cpu()
    t = make_grid(invTrans(data_t['image'])).cpu()
    t_ano = make_grid(invTrans(data_t_ano['image'])).cpu()
    mix_img = make_grid(invTrans(mix_img)).cpu()

    to_pil = transforms.ToPILImage()
    s = to_pil(s)
    t = to_pil(t)
    t_ano = to_pil(t_ano)
    mix_img = to_pil(mix_img)

    s.save(os.path.join(save_path, 's.png'))
    t.save(os.path.join(save_path, 't.png'))
    t_ano.save(os.path.join(save_path, 't_ano.png'))
    mix_img.save(os.path.join(save_path, 'mix_img.png'))

def mix_vis_two(mix_img, data_s, data_t, idx, alhpa, second):
    save_root = './eth_gaze_and_domain'
    save_path = os.path.join(save_root, str(idx), second, str(alhpa))
    os.makedirs(save_path, exist_ok=True)
    invTrans = transforms.Normalize(mean = [-1.0, -1.0, -1.0], std = [2.0, 2.0, 2.0])
    s = make_grid(invTrans(data_s['image'])).cpu()
    t = make_grid(invTrans(data_t['image'])).cpu()
    mix_img = make_grid(invTrans(mix_img)).cpu()

    to_pil = transforms.ToPILImage()
    s = to_pil(s)
    t = to_pil(t)
    mix_img = to_pil(mix_img)

    s.save(os.path.join(save_path, 's.png'))
    t.save(os.path.join(save_path, 't.png'))
    mix_img.save(os.path.join(save_path, 'mix_img.png'))

def two_main(args, config):
    setup_seed()

    ablation = config.ab
    print(f"Device:{args.device}")

    # Trainer
    print("===> Trainer building <===")
    trainer = CGaG(args)
    trainer.train()

    state_dict = torch.load('./checkpoint/eth2eth_v1/checkpoint/ckpt_20_eth2eth.pth', map_location='cpu')
    trainer.load_state_dict(state_dict, strict=True)

    print("===> DataLoader for ab building <===")
    ab_s_loader = trainloader_ab(ablation.ab_s, batch_size=args.batch_size, num_workers=4, device=args.device, shuffle=True)
    ab_t_loader = trainloader_ab(ablation.ab_t, batch_size=args.batch_size, num_workers=4, device=args.device, shuffle=True)

    for idx, (s, t) in enumerate(zip(ab_s_loader, ab_t_loader)):
        s_img, _ = s
        t_img, _ = t

        s_img = send_data_dict_to_gpu_ab(s_img, args.device)
        t_img = send_data_dict_to_gpu_ab(t_img, args.device)


        S_list_gaze, T_list_gaze = trainer.mix_vis_two_gaze(s_img, t_img)
        S_list_domain, T_list_domain = trainer.mix_vis_two_domain(s_img, t_img)

        print('mixing!')

        len_S = len(S_list_gaze)
        # 0, 0.2, 0.4, 0.6, 0.8, 1.0
        alpha_l = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        for i in range(len_S):
            mix_s_gaze = S_list_gaze[i]
            mix_t_gaze = T_list_gaze[i]
            mix_s_domain = S_list_domain[i]
            mix_t_domain = T_list_domain[i]
            
            mix_vis_two(mix_s_gaze, s_img, t_img, idx, str(alpha_l[i]), 's_gaze')
            mix_vis_two(mix_t_gaze, s_img, t_img, idx, str(alpha_l[i]), 't_gaze')
            mix_vis_two(mix_s_domain, s_img, t_img, idx, str(alpha_l[i]), 's_domain')
            mix_vis_two(mix_t_domain, s_img, t_img, idx, str(alpha_l[i]), 't_domain')

        if idx == 9:
            return
         
def exchange_vis(args, config):
    setup_seed()

    # save = config.save
    ablation = config.ab
    print(f"Device:{args.device}")

    # Trainer
    print("===> Trainer building <===")
    trainer = CGaG(args)
    trainer.train()

    # state_dict = torch.load('./checkpoint/mpii2mpii_ab_all/checkpoint/ckpt_50_mpii2mpii.pth', map_location='cpu')
    state_dict = torch.load('./checkpoint/eth2eth_v1/checkpoint/ckpt_20_eth2eth.pth', map_location='cpu')
    trainer.load_state_dict(state_dict, strict=True)

    print("===> DataLoader for ab building <===")
    ab_s_loader = trainloader_ab_zzz(ablation.ab_s, batch_size=args.batch_size, num_workers=4, device=args.device, shuffle=False)
    ab_t_loader = trainloader_ab_zzz(ablation.ab_t, batch_size=args.batch_size, num_workers=4, device=args.device, shuffle=False)


    for idx, (s, t) in enumerate(zip(ab_s_loader, ab_t_loader)):
        s_img, _ = s
        t_img, _ = t
        s_img = send_data_dict_to_gpu_ab(s_img, args.device)
        t_img = send_data_dict_to_gpu_ab(t_img, args.device)

        output = trainer.exchange_vis(s_img, t_img)
        print('Exchange!')
        exchange_vis_two(output, idx)

        if idx == 9:
            return

def three_main(args, config):
    setup_seed()

    # save = config.save
    ablation = config.ab
    print(f"Device:{args.device}")

    # Trainer
    print("===> Trainer building <===")
    trainer = CGaG(args)
    trainer.train()

    # state_dict = torch.load('./checkpoint/mpii2mpii_ab_all/checkpoint/ckpt_50_mpii2mpii.pth', map_location='cpu')
    state_dict = torch.load('./checkpoint/mpii2mpii_ab_all/checkpoint/ckpt_50_mpii2mpii.pth', map_location='cpu')
    trainer.load_state_dict(state_dict, strict=True)

    print("===> DataLoader for ab building <===")
    ab_s_loader = trainloader_ab(ablation.ab_s, batch_size=args.batch_size, num_workers=4, device=args.device, shuffle=True)
    ab_t_loader = trainloader_ab(ablation.ab_t, batch_size=args.batch_size, num_workers=4, device=args.device, shuffle=True)
    ab_t_loader_ano = trainloader_ab(ablation.ab_t_ano, batch_size=args.batch_size, num_workers=4, device=args.device, shuffle=True)

    for idx, (s, t, t_ano) in enumerate(zip(ab_s_loader, ab_t_loader, ab_t_loader_ano)):
        s_img, _ = s
        t_img, _ = t
        t_img_ano, _ = t_ano
        s_img = send_data_dict_to_gpu_ab(s_img, args.device)
        t_img = send_data_dict_to_gpu_ab(t_img, args.device)
        t_img_ano = send_data_dict_to_gpu_ab(t_img_ano, args.device)

        S_list = trainer.mix_vis_update(s_img, t_img, t_img_ano)
        # S_list = trainer.mix_domain_feature(s_img, t_img, t_img_ano)
        len_S = len(S_list)
        # 0, 0.2, 0.4, 0.6, 0.8, 1.0
        alpha_l = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        for i in range(len_S):
            mix_s = S_list[i]
            print('mixing!')
            mix_vis_three(mix_s, s_img, t_img, t_img_ano, idx, str(alpha_l[i])+'_s', 's')
            # mix_vis_domain(mix_s, s_img, t_img, idx, str(alpha_l[i])+'_s', 's')

        if idx == 20:
            return

def argparser():
    parser = argparse.ArgumentParser(description='Pytorch Basic Model Training')
    parser.add_argument('-s', '--config', type=str, help='Path to the config file.')
    parser.add_argument('--ab', action='store_true', help='Device ids used for training.')
    parser.add_argument('--lr', type=float, default=0.0008, help='Learning rate for training.')
    parser.add_argument('--device', nargs='+', type=int, default=[0, 1], help='Device ids used for training.')
    parser.add_argument('--batch_size', default=32, type=int, help='Batch size for training.')
    parser.add_argument('--epoch', default=60, type=int, help='Epochs for training.')
    parser.add_argument('--latent_dim', default=256, type=int, help='Embedding dimension of latent feature.')
    parser.add_argument('--temper', default=0.07, type=float, help='Temperature of contrastive learning.')
    parser.add_argument('--pool_size', default=1280, type=int, help='Size of the image pool(GAN), 0 means do not use image pool.')
    parser.add_argument('--gan_mode', default='lsgan', type=str, help='GAN loss mode.')
    parser.add_argument('-c_all', '--coeff_contrast_all', default=0.2, type=float, help='Coefficient of contrast(overall) loss.')
    parser.add_argument('-c_app', '--coeff_contrast_app', default=0.1, type=float, help='Coefficient of contrast(app) loss.')
    parser.add_argument('-emb_con', '--coeff_embedding_consistency', default=0.1, type=float, help='Coefficient of embedding_consistency loss.')
    parser.add_argument('-orth', '--coeff_orth', default=1, type=float, help='Coefficient of orth loss.')
    parser.add_argument('-gaze', '--coeff_gaze', default=5, type=float, help='Coefficient of gaze loss.')
    parser.add_argument('-rec', '--coeff_rec', default=10, type=float, help='Coefficient of reconstruction loss.')
    parser.add_argument('-per', '--coeff_per', default=1, type=float, help='Coefficient of perceptual loss.')
    parser.add_argument('-codebook', '--coeff_codebook', default=20, type=float, help='Coefficient of codebook loss.')
    parser.add_argument('-gen', '--coeff_generate', default=0.1, type=float, help='Coefficient of generate loss.')
    parser.add_argument('-dis', '--coeff_discriminate', default=0.1, type=float, help='Coefficient of discriminate loss.')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = argparser()
    config = EasyDict(yaml.load(open(args.config), Loader=yaml.FullLoader))
    # two_main(args, config)
    three_main(args, config)