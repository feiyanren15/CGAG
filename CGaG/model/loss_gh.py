import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import OrderedDict
from loss.infoNCE import InfoNCE


class ContrastiveLearningLoss(nn.Module):

    def __init__(self, feature_size, gpus):
        super(ContrastiveLearningLoss, self).__init__()
        self.gpus = gpus
        self.criterion = torch.nn.CrossEntropyLoss()
        # softmax temperature (default: 0.07)
        self.temperature = 0.07
        self.fc = nn.Sequential(nn.Linear(feature_size*2, 256), 
                                nn.ReLU(), nn.Linear(256, 128))

    def forward(self, SS0_A, SS0_D, TT0_A, TT0_D,
            SS1_A, SS1_D, TS1_A, TS1_D, ST1_A, ST1_D, TT1_A, TT1_D,
                    TS2_A, TS2_D, ST2_A, ST2_D):
    # def forward(self, SS0_A, SS0_H, SS0_D, TT0_A, TT0_H, TT0_D,
    #         SS1_A, SS1_H, SS1_D, TS1_A,  TS1_H, TS1_D, ST1_A, ST1_H, ST1_D, TT1_A, TT1_H, TT1_D,
    #                 TS2_A, TS2_H, TS2_D, ST2_A, ST2_H, ST2_D):
        self.batch_size = SS0_A.size(0)

        SS0_A = SS0_A.view(self.batch_size, -1)
        SS0_D = SS0_D.view(self.batch_size, -1)
        TT0_A = TT0_A.view(self.batch_size, -1)
        TT0_D = TT0_D.view(self.batch_size, -1)
        
        SS1_A = SS1_A.view(self.batch_size, -1)
        SS1_D = SS1_D.view(self.batch_size, -1)
        TS1_A = TS1_A.view(self.batch_size, -1)
        TS1_D = TS1_D.view(self.batch_size, -1)
        ST1_A = ST1_A.view(self.batch_size, -1)
        ST1_D = ST1_D.view(self.batch_size, -1)
        TT1_A = TT1_A.view(self.batch_size, -1)
        TT1_D = TT1_D.view(self.batch_size, -1)

        TS2_A = TS2_A.view(self.batch_size, -1)
        TS2_D = TS2_D.view(self.batch_size, -1)
        ST2_A = ST2_A.view(self.batch_size, -1)
        ST2_D = ST2_D.view(self.batch_size, -1)
        
        SS0 = torch.cat([SS0_A, SS0_D], 1)
        TT0 = torch.cat([TT0_A, TT0_D], 1)

        SS1 = torch.cat([SS1_A, SS1_D], 1)
        TS1 = torch.cat([TS1_A, TS1_D], 1)
        ST1 = torch.cat([ST1_A, ST1_D], 1)
        TT1 = torch.cat([TT1_A, TT1_D], 1)

        TS2 = torch.cat([TS2_A, TS2_D], 1)
        ST2 = torch.cat([ST2_A, ST2_D], 1)
        
        features = self.fc(torch.cat([SS0, TT0,
                                SS1, TS1, ST1, TT1,
                                    TS2, ST2], 0))

        SS0_feature = features[:self.batch_size]
        TT0_feature = features[self.batch_size:self.batch_size*2]

        SS1_feature = features[self.batch_size*2:self.batch_size*3]
        TS1_feature = features[self.batch_size*3:self.batch_size*4]
        ST1_feature = features[self.batch_size*4:self.batch_size*5]
        TT1_feature = features[self.batch_size*5:self.batch_size*6]

        TS2_feature = features[self.batch_size*6:self.batch_size*7]
        ST2_feature = features[self.batch_size*7:self.batch_size*8]

        logits, labels = self.info_nce_loss(torch.cat([SS0_feature, TT0_feature, TS1_feature, ST1_feature,
                                                    SS1_feature, TT1_feature, TS2_feature, ST2_feature], 0), 2)
        loss = self.criterion(logits, labels)
        return loss
    
    def info_nce_loss(self, features, n_views):
        half_size = len(features) // n_views
        labels = torch.cat([torch.arange(half_size) for i in range(n_views)], dim=0)
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        labels = labels.to(self.gpus[0])

        features = F.normalize(features, dim=1)

        similarity_matrix = torch.matmul(features, features.T)
        # assert similarity_matrix.shape == (
        #     self.args.n_views * self.args.batch_size, self.args.n_views * self.args.batch_size)
        # assert similarity_matrix.shape == labels.shape

        # discard the main diagonal from both: labels and similarities matrix
        mask = torch.eye(labels.shape[0], dtype=torch.bool).to(self.gpus[0])
        labels = labels[~mask].view(labels.shape[0], -1)
        similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
        # assert similarity_matrix.shape == labels.shape

        # select and combine multiple positives
        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

        # select only the negatives the negatives
        negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

        logits = torch.cat([positives, negatives], dim=1)

        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(self.gpus[0])

        logits = logits / self.temperature
        return logits, labels

# Contrastive Learning for Appearance
# class ContrastiveLearning_of_App(nn.Module):
#     def __init__(self, feature_size, device):
#         super(ContrastiveLearning_of_App, self).__init__()
#         self.criterion = torch.nn.CrossEntropyLoss()
#         self.gpus = device
#         # softmax temperature (default: 0.07)
#         self.temperature = 0.07
#         self.fc = nn.Sequential(nn.Linear(feature_size, 256), 
#                                 nn.ReLU(), nn.Linear(256, 128))

#     def forward(self, app_s, app_s_h, app_t, app_t_h):
#         self.batch_size = app_s.size(0)
#         app_s = app_s.view(self.batch_size, -1)
#         app_s_h = app_s_h.view(self.batch_size, -1)
#         app_t = app_t.view(self.batch_size, -1)
#         app_t_h = app_t_h.view(self.batch_size, -1)

#         features = self.fc(torch.cat([app_s, app_s_h, app_t, app_t_h], 0))

#         app_s = features[:self.batch_size]
#         app_s_h = features[self.batch_size:self.batch_size*2]
#         app_t = features[self.batch_size*2:self.batch_size*3]
#         app_t_h = features[self.batch_size*3:self.batch_size*4]

#         logits, labels = self.info_nce_loss(torch.cat([app_s, app_t,
#                                                        app_s_h, app_t_h], 0), 2)
#         loss = self.criterion(logits, labels)
#         return loss

#     def info_nce_loss(self, features, n_views):
#         half_size = len(features) // n_views
#         labels = torch.cat([torch.arange(half_size) for i in range(n_views)], dim=0)
#         labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
#         labels = labels.to(self.gpus[0])

#         features = F.normalize(features, dim=1)

#         similarity_matrix = torch.matmul(features, features.T)
#         # assert similarity_matrix.shape == (
#         #     self.args.n_views * self.args.batch_size, self.args.n_views * self.args.batch_size)
#         # assert similarity_matrix.shape == labels.shape

#         # discard the main diagonal from both: labels and similarities matrix
#         mask = torch.eye(labels.shape[0], dtype=torch.bool).to(self.gpus[0])
#         labels = labels[~mask].view(labels.shape[0], -1)
#         similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
#         # assert similarity_matrix.shape == labels.shape

#         # select and combine multiple positives
#         positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

#         # select only the negatives the negatives
#         negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

#         logits = torch.cat([positives, negatives], dim=1)

#         labels = torch.zeros(logits.shape[0], dtype=torch.long).to(self.gpus[0])

#         logits = logits / self.temperature
#         return logits, labels

class ContrastiveLearning_of_App(nn.Module):
    def __init__(self, feature_size, device):
        super(ContrastiveLearning_of_App, self).__init__()

        self.infonce = InfoNCE(temperature=0.07)

        self.fc = nn.Sequential(nn.Linear(feature_size, 256), 
                                nn.ReLU(), nn.Linear(256, 128))
        

    def forward(self, app_s, app_s_h, app_t, app_t_h):
        self.batch_size = app_s.size(0)
        app_s = app_s.view(self.batch_size, -1)
        app_s_h = app_s_h.view(self.batch_size, -1)
        app_t = app_t.view(self.batch_size, -1)
        app_t_h = app_t_h.view(self.batch_size, -1)

        features = self.fc(torch.cat([app_s, app_s_h, app_t, app_t_h], 0))

        app_s = features[:self.batch_size]
        app_s_h = features[self.batch_size:self.batch_size*2]
        app_t = features[self.batch_size*2:self.batch_size*3]
        app_t_h = features[self.batch_size*3:self.batch_size*4]

        loss = (
            self.infonce(app_s, app_s_h, torch.cat([app_t, app_t_h], 0).detach()) +\
            self.infonce(app_t, app_t_h, torch.cat([app_s, app_s_h], 0).detach())
        ) / 2
        return loss


class DiffLoss(nn.Module):

    def __init__(self):
        super(DiffLoss, self).__init__()
    def forward(self, input1, input2, config):

        batch_size = input1.size(0)
        input1 = input1.view(batch_size, -1)
        input2 = input2.view(batch_size, -1)
        
        input1 -= torch.mean(input1, 0)
        input2 -= torch.mean(input2, 0)

        input1_l2_norm = torch.norm(input1, p=2, dim=1, keepdim=True)
        input1_l2_norm = torch.where(input1_l2_norm>=1e-6, input1_l2_norm, torch.tensor(1e-6).expand_as(input1_l2_norm).to(config.device[0]))
        input1_l2 = input1.div(input1_l2_norm.expand_as(input1))

        input2_l2_norm = torch.norm(input2, p=2, dim=1, keepdim=True)
        input2_l2_norm = torch.where(input2_l2_norm>=1e-6, input2_l2_norm, torch.tensor(1e-6).expand_as(input2_l2_norm).to(config.device[0]))
        input2_l2 = input2.div(input2_l2_norm.expand_as(input2))

        diff_loss = torch.mean((input1_l2.t().mm(input2_l2)).pow(2))

        return diff_loss

class MMD_loss(nn.Module):
    def __init__(self, kernel_mul = 2.0, kernel_num = 5):
        super(MMD_loss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None

    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0])+int(target.size()[0])
        total = torch.cat([source, target], dim=0)

        total0 = total.unsqueeze(0).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2) 
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp) for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def forward(self, source, target):
        batch_size = int(source.size()[0])
        kernels = self.guassian_kernel(source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
        XX = kernels[:batch_size, :batch_size]
        YY = kernels[batch_size:, batch_size:]
        XY = kernels[:batch_size, batch_size:]
        YX = kernels[batch_size:, :batch_size]
        loss = torch.mean(XX + YY - XY -YX)
        return loss

class SIMSE(nn.Module):

    def __init__(self):
        super(SIMSE, self).__init__()

    def forward(self, pred, real):
        diffs = torch.add(real, - pred)
        n = torch.numel(diffs.data)
        simse = torch.sum(diffs).pow(2) / (n ** 2)

        return simse

class HingeLoss(nn.Module):
    def __init__(self, gpus):
        super(HingeLoss, self).__init__()
        self.gpus = gpus

    def compute_cosine(self, x, y):
        # x = self.compute_compact_s(x)
        # y = self.compute_compact_s(y)
        x_norm = torch.sqrt(torch.sum(torch.pow(x, 2), 1)+1e-8)
        x_norm = torch.max(x_norm, 1e-8*torch.ones_like(x_norm))
        y_norm = torch.sqrt(torch.sum(torch.pow(y, 2), 1)+1e-8)
        y_norm = torch.max(y_norm, 1e-8*torch.ones_like(y_norm))
        cosine = torch.sum(x * y, 1) / (x_norm * y_norm)
        return cosine

    def forward(self, ids, feats, margin=0.1):
        B, F = feats.shape

        s = feats.repeat(1, B).view(-1,F) # B**2 X F
        s_ids = ids.view(B, 1).repeat(1, B) # B X B
        
        t = feats.repeat(B, 1) # B**2 X F
        t_ids = ids.view(1, B).repeat(B, 1) # B X B 

        cosine = self.compute_cosine(s, t) # B**2
        equal_mask = torch.eye(B, dtype=torch.bool).to(self.gpus[0]) # B X B
        s_ids = s_ids[~equal_mask].view(B, B-1) # B X (B-1)
        t_ids = t_ids[~equal_mask].view(B, B-1) # B X (B-1)
        cosine = cosine.view(B, B)[~equal_mask].view(B, B-1) # B X (B-1)

        sim_mask = (s_ids == t_ids) # B X (B-1)

        loss = 0
        loss_num = 0
        
        for i in range(B):
            sim_num = sum(sim_mask[i])
            dif_num = B - 1 - sim_num
            if not sim_num or not dif_num:
                continue
            sim_cos = cosine[i, sim_mask[i]].reshape(-1, 1).repeat(1, dif_num)
            dif_cos = cosine[i, ~sim_mask[i]].reshape(-1, 1).repeat(1, sim_num).transpose(0, 1)

            loss_i = torch.max(torch.zeros_like(sim_cos), margin - sim_cos + dif_cos).mean()
            loss += loss_i
            loss_num += 1

        loss = loss / loss_num
        return loss


def MI(outputs_target):
    batch_size = outputs_target.size(0)
    softmax_outs_t = nn.Softmax(dim=1)(outputs_target)
    avg_softmax_outs_t = torch.sum(softmax_outs_t, dim=0) / float(batch_size)
    log_avg_softmax_outs_t = torch.log(avg_softmax_outs_t + 1e-8)
    item1 = -torch.sum(avg_softmax_outs_t * log_avg_softmax_outs_t)
    item2 = -torch.sum(softmax_outs_t * torch.log(softmax_outs_t + 1e-8)) / float(batch_size)
    return item1, item2

def JS_Divergence_With_Temperature(p, q, temp_factor, get_softmax=True):
    KLDivLoss = nn.KLDivLoss(reduction='sum')
    if get_softmax:
        p_softmax_output = F.softmax(p / temp_factor)
        q_softmax_output = F.softmax(q / temp_factor)
    log_mean_softmax_output = ((p_softmax_output + q_softmax_output) / 2).log()
    return (KLDivLoss(log_mean_softmax_output, p_softmax_output) + KLDivLoss(log_mean_softmax_output, q_softmax_output)) / 2

def get_inter_pair_loss(labels_source, labels_target, outputs_source, outputs_target, temp_factor, threshold):
    loss = 0.0
    count = 0
    batch_size = len(labels_source)
    softmax_outs_target = nn.Softmax(dim=1)(outputs_target)
    for i in range(batch_size):
        for j in range(batch_size):
            if softmax_outs_target[j][labels_target[j]] < threshold:  # Threshold selection
                continue
            elif labels_source[i] == labels_target[j]:
                count += 1
                loss += JS_Divergence_With_Temperature(outputs_source[i], outputs_target[j], temp_factor)
    if count == 0:
        return loss
    else:
        return loss / count

def get_intra_pair_loss(labels, outputs, temp_factor):
    loss = 0.0
    count = 0
    batch_size = labels.size(0)
    for i in range(batch_size):
        for j in range(i + 1, batch_size):
            if labels[i] == labels[j]:
                count += 1
                loss += JS_Divergence_With_Temperature(outputs[i], outputs[j], temp_factor)
    if count == 0:
        return loss
    else:
        return loss / count

def get_PDD_loss(outs, labels, temp=1.0, threshold=0.8):
    batch_size = outs.size(0) // 2
    batch_source = outs[: batch_size]
    batch_target = outs[batch_size:]
    labels_s = labels[:batch_size]
    labels_t = labels[batch_size:]
    loss_pdd_s_t = get_inter_pair_loss(labels_s, labels_t, batch_source, batch_target, temp, threshold)
    loss_pdd_s_s = get_intra_pair_loss(labels_s, batch_source, temp)
    return (temp ** 2) * (loss_pdd_s_t + loss_pdd_s_s)


# class AdversarialLoss_PDD(nn.Module):
#     def __init__(self, classifier: nn.Module):
#         super(AdversarialLoss_PDD, self).__init__()
#         self.grl = WarmStartGradientReverseLayer(alpha=1., lo=0., hi=1., max_iters=1000, auto_step=True)
#         self.classifier = classifier

#     def forward(self, f, labels_s):
#         f_grl = self.grl(f)
#         y = self.classifier(f_grl)
#         y_s, y_t = y.chunk(2, dim=0)

#         pseudo_label_t = y_t.argmax(1)
#         labels = torch.cat((labels_s, pseudo_label_t), dim=0)
#         loss_pdd = get_PDD_loss(y, labels, temp=10, threshold=0.8)

#         return loss_pdd

def grl_hook(coeff):
    def fun1(grad):
        return -coeff*grad.clone()
    return fun1

def CDAN(input_list, ad_net, entropy=None, coeff=None, random_layer=None):
    softmax_output = input_list[1].detach()
    feature = input_list[0]

    if random_layer is None:
        op_out = torch.bmm(softmax_output.unsqueeze(2), feature.unsqueeze(1))
        ad_out = ad_net(op_out.view(-1, softmax_output.size(1) * feature.size(1)))
    else:
        random_out = random_layer.forward([feature, softmax_output])
        ad_out = ad_net(random_out.view(-1, random_out.size(1)))       
    batch_size = softmax_output.size(0) // 2
    dc_target = torch.from_numpy(np.array([[1]] * batch_size + [[0]] * batch_size)).float().cuda()
    if entropy is not None:
        entropy.register_hook(grl_hook(coeff))
        entropy = 1.0+torch.exp(-entropy)
        source_mask = torch.ones_like(entropy)
        source_mask[feature.size(0)//2:] = 0
        source_weight = entropy*source_mask
        target_mask = torch.ones_like(entropy)
        target_mask[0:feature.size(0)//2] = 0
        target_weight = entropy*target_mask
        weight = source_weight / torch.sum(source_weight).detach().item() + \
                 target_weight / torch.sum(target_weight).detach().item()
        return torch.sum(weight.view(-1, 1) * nn.BCELoss(reduction='none')(ad_out, dc_target)) / torch.sum(weight).detach().item()
    else:
        return nn.BCELoss()(ad_out, dc_target) 
    




if __name__ == '__main__':
    config = OrderedDict()
    config.device = 'cpu'
    config.temper = 0.07
    config.latent_dim = 128
    ff = torch.randn(1, 128)
    overall_loss = ContrastiveLearningLoss(config.latent_dim, config.device)
    loss = overall_loss(ff, ff, ff, ff, ff, ff, ff, ff,
                        ff, ff, ff, ff, ff, ff, ff, ff)

    # app_loss = ContrastiveLearning_of_App(config)
    # fea = torch.randn(1, 256)
    # loss = app_loss(fea, fea, fea)