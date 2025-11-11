import torch, os
import itertools
import torch.optim as optim
import torch.nn as nn
import lpips
from utils.image_pool import ImagePool

from model.loss_gh import DiffLoss, ContrastiveLearningLoss, ContrastiveLearning_of_App
from model.networks_gh import generate_encoder_8map8Layer468_layers, define_D,GANLoss, \
    generate_encoder_8map8Layer468_layers_for_gaze, Decoder_7L1456AddCat2Up124_for_gaze

class CGaG(nn.Module):
    def __init__(self, config):
        super(CGaG, self).__init__()
        lr = config.lr
        # net
        self.encoder_gaze = generate_encoder_8map8Layer468_layers_for_gaze(config.latent_dim)
        self.MLP_gaze = nn.Sequential(nn.Linear(config.latent_dim, config.latent_dim*2),
                                        nn.Linear(config.latent_dim*2, 2))

        self.encoder_app = generate_encoder_8map8Layer468_layers(config.latent_dim)
        self.decoder = Decoder_7L1456AddCat2Up124_for_gaze(config.latent_dim*2, num_filters=32)
        self.CL_net = ContrastiveLearningLoss(config.latent_dim, config.device)
        self.CL_app_net = ContrastiveLearning_of_App(config.latent_dim, config.device)
        
        self.netD = define_D(input_nc=3, ndf=64, netD='basic', cycle=3)
        
        # loss
        self.rec_loss = nn.L1Loss()
        self.l2_loss = nn.MSELoss()
        self.gaze_loss = nn.L1Loss()
        self.diff_loss = DiffLoss()
        self.criterionGAN = GANLoss(gan_mode=config.gan_mode)
        self.per_loss = lpips.LPIPS(net='vgg')

        # opt
        self.gen_opt = optim.Adam([
            {'params': self.encoder_gaze.parameters(), 'lr': lr*0.25},
            {'params': self.MLP_gaze.parameters(), 'lr': lr*0.25},
            {'params': self.encoder_app.parameters(), 'lr': lr*0.25},
            {'params': self.decoder.parameters(), 'lr': lr*0.25},
            {'params': self.CL_net.parameters(), 'lr': lr*0.25},
            {'params': self.CL_app_net.parameters(), 'lr': lr*0.25}
        ])
        self.dis_opt = optim.Adam(self.netD.parameters(), lr=lr, betas=(0.5, 0.999))

        self.fine_tune_opt = optim.Adam([
            {'params': self.encoder_gaze.parameters(), 'lr': lr},
            {'params': self.MLP_gaze.parameters(), 'lr': lr}
        ])

        # GAN image pool
        self.fake_A_pool = ImagePool(1280)  # create image buffer to store previously generated images

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.set_gpus(config.device)
    
    
    def gen_backRec_update(self, data_s, data_t, label_s, label_t, config):
        self.set_requires_grad(self.netD, False)
        self.gen_opt.zero_grad()
        
        SS0 = data_s['image']
        TT0 = data_t['image']
        SS0_h = data_s['image_h']
        TT0_h = data_t['image_h']

        # 1. extract SS0, TT0 feature
        SS0_A_map = self.encoder_gaze(SS0)
        SS0_A = self.avgpool(SS0_A_map)
        SS0_D_map = self.encoder_app(SS0)
        SS0_D = self.avgpool(SS0_D_map)

        TT0_A_map = self.encoder_gaze(TT0)
        TT0_A = self.avgpool(TT0_A_map)
        TT0_D_map = self.encoder_app(TT0)
        TT0_D = self.avgpool(TT0_D_map)

        SS0_h_A_map = self.encoder_gaze(SS0_h)
        SS0_h_A = self.avgpool(SS0_h_A_map)
        SS0_h_D_map = self.encoder_app(SS0_h)
        SS0_h_D = self.avgpool(SS0_h_D_map)

        TT0_h_A_map = self.encoder_gaze(TT0_h)
        TT0_h_A = self.avgpool(TT0_h_A_map)
        TT0_h_D_map = self.encoder_app(TT0_h)
        TT0_h_D = self.avgpool(TT0_h_D_map)
        
        # 2. cross generate TS1, ST1 
        TS1 = self.decoder(TT0_A_map, SS0_D_map)
        ST1 = self.decoder(SS0_A_map, TT0_D_map)

        # 3. extract TS1, ST1 feature
        TS1_A_map = self.encoder_gaze(TS1)
        TS1_A = self.avgpool(TS1_A_map)
        TS1_D_map = self.encoder_app(TS1)
        TS1_D = self.avgpool(TS1_D_map)

        ST1_A_map = self.encoder_gaze(ST1)
        ST1_A = self.avgpool(ST1_A_map)
        ST1_D_map = self.encoder_app(ST1)
        ST1_D = self.avgpool(ST1_D_map)

        # 4. cross generate SS2, TS2, ST2, TT2 
        SS2 = self.decoder(ST1_A_map, TS1_D_map)
        TS2 = self.decoder(TS1_A_map, TS1_D_map)
        ST2 = self.decoder(ST1_A_map, ST1_D_map)  
        TT2 = self.decoder(TS1_A_map, ST1_D_map)

        # 5. extract SS2, TS2, ST2, TT2 feature
        SS2_A_map = self.encoder_gaze(SS2)
        SS2_A = self.avgpool(SS2_A_map)
        SS2_D_map = self.encoder_app(SS2)
        SS2_D = self.avgpool(SS2_D_map)

        TS2_A_map = self.encoder_gaze(TS2)
        TS2_A = self.avgpool(TS2_A_map)
        TS2_D_map = self.encoder_app(TS2)
        TS2_D = self.avgpool(TS2_D_map)

        ST2_A_map = self.encoder_gaze(ST2)
        ST2_A = self.avgpool(ST2_A_map)
        ST2_D_map = self.encoder_app(ST2)
        ST2_D = self.avgpool(ST2_D_map)

        TT2_A_map = self.encoder_gaze(TT2)
        TT2_A = self.avgpool(TT2_A_map)
        TT2_D_map = self.encoder_app(TT2)
        TT2_D = self.avgpool(TT2_D_map)
        # reconstruction loss
        rec_loss = (self.rec_loss(SS2, SS0) + self.rec_loss(TT2, TT0)) / 2
        # perceptual loss
        per_loss = torch.mean(self.per_loss(SS0, SS2) + self.per_loss(TT0, TT2))

        # embeding consistency loss
        ec_loss = (
            self.l2_loss(TS1_D_map, SS0_D_map) + self.l2_loss(ST1_D_map, TT0_D_map) + \
            self.l2_loss(ST1_A_map, SS0_A_map) + self.l2_loss(TS1_A_map, TT0_A_map) 
        ) / 4
                            
        # orthogonal constraint on gh and domain
        orth_loss = (
            self.diff_loss(SS0_A, SS0_D, config) + self.diff_loss(TT0_A, TT0_D, config) + \
            self.diff_loss(ST1_A, TS1_D, config) + self.diff_loss(TS1_A, ST1_D, config) 
        ) / 4
        
        # Contrastive Learning for Appearance
        app_loss = self.CL_app_net(SS0_D, SS0_h_D, TT0_D, TT0_h_D)
        
        # Contrastive Learning for Overall
        cl_loss = self.CL_net(SS0_A, SS0_D, TT0_A, TT0_D,
            SS2_A, SS2_D, TS1_A, TS1_D, ST1_A, ST1_D, TT2_A, TT2_D,
                    TS2_A, TS2_D, ST2_A, ST2_D)

        # MLP_gaze
        SS0_A_feature = torch.flatten(SS0_A, 1)
        output_x = self.MLP_gaze(SS0_A_feature)

        SS0_h_A_feature = torch.flatten(SS0_h_A, 1)
        output_x_h = self.MLP_gaze(SS0_h_A_feature)

        TT0_A_featrue = torch.flatten(TT0_A, 1)
        output_t = self.MLP_gaze(TT0_A_featrue)

        TT0_h_A_feature = torch.flatten(TT0_h_A, 1)
        output_t_h = self.MLP_gaze(TT0_h_A_feature)

        # gaze loss
        gaze_loss = (
            self.gaze_loss(output_x, label_s['gaze']) + \
            self.gaze_loss(output_x_h, label_s['gaze_h']) +\
            self.gaze_loss(output_t, label_t['gaze']) +\
            self.gaze_loss(output_t_h, label_t['gaze_h']) 
        ) / 4

        # GAN Loss
        loss_G = (
            self.criterionGAN(self.netD(TS1), True) + \
            self.criterionGAN(self.netD(ST1), True)
            ) / 2

        self.loss_gen_total = rec_loss * config.coeff_rec + \
                              ec_loss * config.coeff_embedding_consistency + \
                              gaze_loss * config.coeff_gaze + \
                              cl_loss * config.coeff_contrast_all + \
                              app_loss * config.coeff_contrast_app + \
                              orth_loss * config.coeff_orth + \
                              loss_G * config.coeff_generate +\
                              per_loss * config.coeff_per
                            
        
        self.loss_gen_total.backward()
        self.gen_opt.step()
        
        self.fake_S = TS1.detach()
        self.fake_T = ST1.detach()
        
        loss_dict = {
            'rec_loss': rec_loss,
            'ec_loss': ec_loss,
            'gaze_loss': gaze_loss,
            'cl_app': app_loss,
            'cl_overall': cl_loss,
            'orth_loss': orth_loss,
            'G_loss': loss_G,
            'per_loss': per_loss,
        }
        output = {
            's2t': TS1,
            't2s': ST1,
            's_': SS2,
            't2s_': ST2,
            's2t_': TS2,
            't_': TT2,
        }
        # [TS1, ST1, SS2, ST2, TS2, TT2], [output_x, output_fx]
        return loss_dict, output
    
    def dis_update(self, data_s, data_t, config):
        self.set_requires_grad(self.netD, True)
        self.dis_opt.zero_grad()

        SS0 = data_s['image']
        TT0 = data_t['image']

        fake_S = self.fake_A_pool.query(self.fake_S)
        fake_T = self.fake_A_pool.query(self.fake_T)

        self.loss_dis = (self.backward_D_basic(self.netD, SS0, fake_S) + \
                        self.backward_D_basic(self.netD, TT0, fake_T)) / 2
        
        loss = self.loss_dis * config.coeff_discriminate
        loss.backward()
        self.dis_opt.step()
        return {
            'D_loss': self.loss_dis
        }

    def fine_tune(self, data_s, label_s):
        SS0 = data_s['image']
        SS0_h = data_s['image_h']

        SS0_A_map = self.encoder_gaze(SS0)
        SS0_A = self.avgpool(SS0_A_map)

        SS0_h_A_map = self.encoder_gaze(SS0_h)
        SS0_h_A = self.avgpool(SS0_h_A_map)

        SS0_A_feature = torch.flatten(SS0_A, 1)
        output_x = self.MLP_gaze(SS0_A_feature)

        SS0_h_A_feature = torch.flatten(SS0_h_A, 1)
        output_x_h = self.MLP_gaze(SS0_h_A_feature)

        l_gaze_1 = self.gaze_loss(output_x, label_s['gaze'])
        l_gaze_2 = self.gaze_loss(output_x_h, label_s['gaze_h'])

        # l_gaze = torch.mean(l_gaze_1 + l_gaze_2)
        l_gaze = (l_gaze_1 + l_gaze_2) / 2

        loss = l_gaze

        loss_tot = {}
        loss_tot['l_gaze'] = l_gaze

        self.fine_tune_opt.zero_grad()
        loss.backward()
        self.fine_tune_opt.step()

        return loss_tot
        

    def test(self, data_t):
        TT0 = data_t['image']
        TT0_A_map = self.encoder_gaze(TT0)
        TT0_A = self.avgpool(TT0_A_map)
        TT0_A_feature = torch.flatten(TT0_A, 1)
        gaze_t = self.MLP_gaze(TT0_A_feature)
        return gaze_t

    def mix_vis(self, data_s, data_t, alpha_l = [0, 0.2, 0.4, 0.6, 0.8, 1]):
        # 0. original image SS0, TT0
        SS0 = data_s['image']
        TT0 = data_t['image']
        
        # 1. extract SS0, TT0 feature
        SS0_A_map = self.encoder_gaze(SS0)
        SS0_A = self.avgpool(SS0_A_map)
        SS0_D_map = self.encoder_app(SS0)
        SS0_D = self.avgpool(SS0_D_map)

        TT0_A_map = self.encoder_gaze(TT0)
        TT0_A = self.avgpool(TT0_A_map)
        TT0_D_map = self.encoder_app(TT0)
        TT0_D = self.avgpool(TT0_D_map)
        
        # 2. cross generate TS1, ST1 
        TS1 = self.decoder(TT0_A_map, SS0_D_map)
        ST1 = self.decoder(SS0_A_map, TT0_D_map)

        # 3. extract SS1, TS1, ST1, TT1 feature
        TS1_A_map = self.encoder_gaze(TS1)
        TS1_A = self.avgpool(TS1_A_map)
        TS1_D_map = self.encoder_app(TS1)
        TS1_D = self.avgpool(TS1_D_map)

        ST1_A_map= self.encoder_gaze(ST1)
        ST1_A = self.avgpool(ST1_A_map)
        ST1_D_map = self.encoder_app(ST1)
        ST1_D = self.avgpool(ST1_D_map)

        # 4. cross generate SS2, TT2 
        S_list = []
        T_list = []
        for alpha in alpha_l:
            # SS2 = self.decoder(ST1_A_map, TS1_D_map)
            mix_gaze_fea_t = alpha * TS1_A_map + (1 - alpha) * ST1_A_map
            TS2 = self.decoder(mix_gaze_fea_t, TS1_D_map)
            mix_gaze_fea_s = alpha * ST1_A_map + (1 - alpha) * TS1_A_map
            ST2 = self.decoder(mix_gaze_fea_s, ST1_D_map)
            S_list.append(TS2)
            T_list.append(ST2)
            # TT2 = self.decoder(TS1_A_map, ST1_D_map)

        return S_list, T_list

    def visual_backRec(self, data_s, data_t):
        # 0. original image SS0, TT0
        SS0 = data_s['image']
        TT0 = data_t['image']
        
        # 1. extract SS0, TT0 feature
        SS0_A_map = self.encoder_gaze(SS0)
        SS0_A = self.avgpool(SS0_A_map)
        SS0_D_map = self.encoder_app(SS0)
        SS0_D = self.avgpool(SS0_D_map)

        TT0_A_map = self.encoder_gaze(TT0)
        TT0_A = self.avgpool(TT0_A_map)
        TT0_D_map = self.encoder_app(TT0)
        TT0_D = self.avgpool(TT0_D_map)
        
        # 2. cross generate TS1, ST1 
        TS1 = self.decoder(TT0_A_map, SS0_D_map)
        ST1 = self.decoder(SS0_A_map, TT0_D_map)

        # 3. extract SS1, TS1, ST1, TT1 feature
        TS1_A_map = self.encoder_gaze(TS1)
        TS1_A = self.avgpool(TS1_A_map)
        TS1_D_map = self.encoder_app(TS1)
        TS1_D = self.avgpool(TS1_D_map)

        ST1_A_map = self.encoder_gaze(ST1)
        ST1_A = self.avgpool(ST1_A_map)
        ST1_D_map = self.encoder_app(ST1)
        ST1_D = self.avgpool(ST1_D_map)

        # 4. cross generate SS2, TT2 
        SS2 = self.decoder(ST1_A_map, TS1_D_map)
        TS2 = self.decoder(TS1_A_map, TS1_D_map)
        ST2 = self.decoder(ST1_A_map, ST1_D_map)  
        TT2 = self.decoder(TS1_A_map, ST1_D_map)
        
        output = {
            's2t': TS1,
            't2s': ST1,
            's_': SS2,
            't2s_': ST2,
            's2t_': TS2,
            't_': TT2,
        }
        return output

    def save_model(self, save_path):
        save_state_dict = {
            'encoder_gaze': self.encoder_gaze.state_dict(),
            'encoder_app': self.encoder_app.state_dict(),
            'decoder': self.decoder.state_dict(),
            'regressor': self.MLP_gaze.state_dict()
        }
        torch.save(save_state_dict, save_path)

    def load_model(self, param_path):
        if not os.path.exists(param_path):
            raise ValueError('Wrong ckpt path')
        state_dict = torch.load(param_path, map_location='cpu')
        self.encoder_gaze.load_state_dict(state_dict['encoder_gaze'])
        self.encoder_app.load_state_dict(state_dict['encoder_app'])
        self.decoder.load_state_dict(state_dict['decoder'])
        self.MLP_gaze.load_state_dict(state_dict['regressor'])

    def exchange_vis(self, data_s, data_t):
        # 0. original image SS0, TT0
        SS0 = data_s['image']
        TT0 = data_t['image']
        
        # 1. extract SS0, TT0 feature
        SS0_A_map = self.encoder_gaze(SS0)
        SS0_D_map = self.encoder_app(SS0)

        TT0_A_map = self.encoder_gaze(TT0)
        TT0_D_map = self.encoder_app(TT0)
        
        # 2. cross generate TS1, ST1 
        TS1 = self.decoder(TT0_A_map, SS0_D_map)
        ST1 = self.decoder(SS0_A_map, TT0_D_map)

        # 3. extract SS1, TS1, ST1, TT1 feature
        TS1_A_map = self.encoder_gaze(TS1)
        TS1_D_map = self.encoder_app(TS1)

        ST1_A_map = self.encoder_gaze(ST1)
        ST1_D_map = self.encoder_app(ST1)

        # 4. cross generate SS2, TT2 
        SS2 = self.decoder(ST1_A_map, TS1_D_map)
        TS2 = self.decoder(TS1_A_map, TS1_D_map)
        ST2 = self.decoder(ST1_A_map, ST1_D_map)  
        TT2 = self.decoder(TS1_A_map, ST1_D_map)
        
        output = {
            's': SS0,
            't': TT0,
            's2t': TS1,
            't2s': ST1,
            's_': SS2,
            't2s_': ST2,
            's2t_': TS2,
            't_': TT2,
        }
        return output

    # updated
    def mix_vis_update(self, data_s, data_t, data_t_ano, alpha_l = [0, 0.2, 0.4, 0.6, 0.8, 1]):
        # 0. original image SS0, TT0
        SS0 = data_s['image']
        TT0 = data_t['image']
        TT0_ano = data_t_ano['image']
        
        # 1. extract SS0, TT0 feature
        SS0_A_map = self.encoder_gaze(SS0)
        # SS0_A = self.avgpool(SS0_A_map)
        SS0_D_map = self.encoder_app(SS0)
        # SS0_D = self.avgpool(SS0_D_map)

        TT0_A_map = self.encoder_gaze(TT0)
        # TT0_A = self.avgpool(TT0_A_map)
        TT0_D_map = self.encoder_app(TT0)
        # TT0_D = self.avgpool(TT0_D_map)

        TT0_A_map_ano = self.encoder_gaze(TT0_ano)
        # TT0_A = self.avgpool(TT0_A_map)
        TT0_D_map_ano = self.encoder_app(TT0_ano)
        # TT0_D = self.avgpool(TT0_D_map)
        
        # 2. cross generate TS1, ST1 
        TS1 = self.decoder(TT0_A_map, SS0_D_map)
        ST1 = self.decoder(SS0_A_map, TT0_D_map)

        TS1_ano = self.decoder(TT0_A_map_ano, SS0_D_map)
        ST1_ano = self.decoder(SS0_A_map, TT0_D_map_ano)

        # 3. extract SS1, TS1, ST1, TT1 feature
        TS1_A_map = self.encoder_gaze(TS1)
        # TS1_A = self.avgpool(TS1_A_map)
        TS1_D_map = self.encoder_app(TS1)
        # TS1_D = self.avgpool(TS1_D_map)

        ST1_A_map = self.encoder_gaze(ST1)
        # ST1_A = self.avgpool(ST1_A_map)
        ST1_D_map = self.encoder_app(ST1)
        # ST1_D = self.avgpool(ST1_D_map)

        TS1_A_map_ano = self.encoder_gaze(TS1_ano)
        # TS1_A = self.avgpool(TS1_A_map)
        TS1_D_map_ano = self.encoder_app(TS1_ano)
        # TS1_D = self.avgpool(TS1_D_map)

        ST1_A_map_ano = self.encoder_gaze(ST1_ano)
        # ST1_A = self.avgpool(ST1_A_map)
        ST1_D_map_ano = self.encoder_app(ST1_ano)
        # ST1_D = self.avgpool(ST1_D_map)

        # 4. cross generate SS2, TT2 
        S_list = []
        # S_list.append(SS0)
        # S_list.append(TT0)

        for alpha in alpha_l:
            # SS2 = self.decoder(ST1_A_map, TS1_D_map)
            mix_gaze_fea_t = (1 - alpha) * TS1_A_map +  alpha * TS1_A_map_ano
            TS2 = self.decoder(mix_gaze_fea_t, TS1_D_map)

            S_list.append(TS2)

            # TT2 = self.decoder(TS1_A_map, ST1_D_map)
        # S_list.append(TT0_ano)

        return S_list

    def mix_vis_two_domain(self, data_s, data_t, alpha_l = [0, 0.2, 0.4, 0.6, 0.8, 1]):
        # 0. original image SS0, TT0
        SS0 = data_s['image']
        TT0 = data_t['image']
        
        # 1. extract SS0, TT0 feature
        SS0_A_map = self.encoder_gaze(SS0)
        SS0_D_map = self.encoder_app(SS0)

        TT0_A_map = self.encoder_gaze(TT0)
        TT0_D_map = self.encoder_app(TT0)

        # 2. cross generate TS1, ST1 
        TS1 = self.decoder(TT0_A_map, SS0_D_map)
        ST1 = self.decoder(SS0_A_map, TT0_D_map)

        # 3. extract SS1, TS1, ST1, TT1 feature
        TS1_A_map = self.encoder_gaze(TS1)
        TS1_D_map = self.encoder_app(TS1)

        ST1_A_map = self.encoder_gaze(ST1)
        ST1_D_map = self.encoder_app(ST1)

        # 4. cross generate SS2, TT2 
        S_list = []
        T_list = []

        for alpha in alpha_l:
            mix_domin_fea_s = (1 - alpha) * TS1_D_map + alpha * ST1_D_map
            TS2 = self.decoder(TS1_A_map, mix_domin_fea_s)
            
            mix_domain_fea_t = (1 - alpha) * TS1_D_map + alpha * ST1_D_map
            ST2 = self.decoder(ST1_A_map, mix_domain_fea_t)
            S_list.append(TS2)
            T_list.append(ST2)

        return S_list, T_list

    def mix_vis_two_gaze(self, data_s, data_t, alpha_l = [0, 0.2, 0.4, 0.6, 0.8, 1]):
        # 0. original image SS0, TT0
        SS0 = data_s['image']
        TT0 = data_t['image']
        
        # 1. extract SS0, TT0 feature
        SS0_A_map = self.encoder_gaze(SS0)
        SS0_D_map = self.encoder_app(SS0)

        TT0_A_map = self.encoder_gaze(TT0)
        TT0_D_map = self.encoder_app(TT0)

        # 2. cross generate TS1, ST1 
        TS1 = self.decoder(TT0_A_map, SS0_D_map)
        ST1 = self.decoder(SS0_A_map, TT0_D_map)

        # 3. extract SS1, TS1, ST1, TT1 feature
        TS1_A_map = self.encoder_gaze(TS1)
        TS1_D_map = self.encoder_app(TS1)

        ST1_A_map = self.encoder_gaze(ST1)
        ST1_D_map = self.encoder_app(ST1)

        # 4. cross generate SS2, TT2 
        S_list = []
        T_list = []
        for alpha in alpha_l:
            # SS2 = self.decoder(ST1_A_map, TS1_D_map)
            mix_gaze_fea_t = alpha * TS1_A_map +  (1 - alpha) * ST1_A_map
            TS2 = self.decoder(mix_gaze_fea_t, TS1_D_map)

            mix_gaze_fea_s = alpha * TS1_A_map + (1 - alpha) * ST1_A_map
            ST2 = self.decoder(mix_gaze_fea_s, ST1_D_map)

            S_list.append(TS2)
            T_list.append(ST2)

        return S_list, T_list


    def backward_D_basic(self, netD, real, fake):
        """Calculate GAN loss for the discriminator

        Parameters:
            netD (network)      -- the discriminator D
            real (tensor array) -- real images
            fake (tensor array) -- images generated by a generator

        Return the discriminator loss.
        We also call loss_D.backward() to calculate the gradients.
        """
        # Real
        pred_real = netD(real)
        loss_D_real = self.criterionGAN(pred_real, True)
        # Fake
        pred_fake = netD(fake.detach())
        loss_D_fake = self.criterionGAN(pred_fake, False)
        # Combined loss and calculate gradients
        loss_D = (loss_D_real + loss_D_fake) * 0.5
        return loss_D

    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=Fasle for all the networks to avoid unnecessary computations
        Parameters:
            nets (network list)   -- a list of networks
            requires_grad (bool)  -- whether the networks require gradients or not
        """
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad
    
    def set_gpus(self, gpu_ids = [0]):
        assert(torch.cuda.is_available())
        self.to(gpu_ids[0])
        
        self.encoder_gaze = nn.DataParallel(self.encoder_gaze, gpu_ids)
        self.MLP_gaze = nn.DataParallel(self.MLP_gaze, gpu_ids)
        self.encoder_app = nn.DataParallel(self.encoder_app, gpu_ids)
        self.decoder = nn.DataParallel(self.decoder, gpu_ids)

        self.CL_app_net = nn.DataParallel(self.CL_app_net, gpu_ids[0:1])
        self.CL_net = nn.DataParallel(self.CL_net, gpu_ids[0:1])
        self.netD = nn.DataParallel(self.netD, gpu_ids)

        self.per_loss = nn.DataParallel(self.per_loss, gpu_ids)