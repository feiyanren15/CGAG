import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np


def discriminator_loss(real, fake):
    GANLoss = nn.BCEWithLogitsLoss(reduction='mean')
    real_size = list(real.size())
    fake_size = list(fake.size())
    device = real.get_device()
    real_label = torch.zeros(real_size, dtype=torch.float32).to(device)
    fake_label = torch.ones(fake_size, dtype=torch.float32).to(device)

    discriminator_loss = (GANLoss(fake, fake_label) + GANLoss(real, real_label)) / 2

    return discriminator_loss


def generator_loss(fake):
    GANLoss = nn.BCEWithLogitsLoss(reduction='mean')
    fake_size = list(fake.size())
    device = fake.get_device()
    fake_label = torch.zeros(fake_size, dtype=torch.float32).to(device)
    return GANLoss(fake, fake_label)


def reconstruction_l1_loss(x, x_hat):
    loss_fn = nn.L1Loss()
    return loss_fn(x.detach(), x_hat)

def gaze_l1_loss(y, y_hat):
    loss_fn = nn.L1Loss()
    return loss_fn(y.detach(), y_hat)


def nn_angular_distance(a, b):
    sim = F.cosine_similarity(a, b, eps=1e-6)
    sim = F.hardtanh(sim, -1.0, 1.0)
    return torch.acos(sim) * (180 / np.pi)


def pitchyaw_to_vector(pitchyaws):
    sin = torch.sin(pitchyaws)
    cos = torch.cos(pitchyaws)
    return torch.stack([cos[:, 0] * sin[:, 1], sin[:, 0], cos[:, 0] * cos[:, 1]], 1)


def gaze_angular_loss(y, y_hat):
    y = pitchyaw_to_vector(y)
    y_hat = pitchyaw_to_vector(y_hat)
    loss = nn_angular_distance(y, y_hat)
    return torch.mean(loss)

def embedding_consistency_loss(vec, vec_hat):
    return 1 - torch.mean(F.cosine_similarity(vec, vec_hat, dim=-1))


class GANLoss(nn.Module):
    """Define different GAN objectives.

    The GANLoss class abstracts away the need to create the target label tensor
    that has the same size as the input.
    """

    def __init__(self, gan_mode, target_real_label=1.0, target_fake_label=0.0):
        """ Initialize the GANLoss class.

        Parameters:
            gan_mode (str) - - the type of GAN objective. It currently supports vanilla, lsgan, and wgangp.
            target_real_label (bool) - - label for a real image
            target_fake_label (bool) - - label of a fake image

        Note: Do not use sigmoid as the last layer of Discriminator.
        LSGAN needs no sigmoid. vanilla GANs will handle it with BCEWithLogitsLoss.
        """
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.gan_mode = gan_mode
        if gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        elif gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode in ['wgangp']:
            self.loss = None
        else:
            raise NotImplementedError('gan mode %s not implemented' % gan_mode)

    def get_target_tensor(self, prediction, target_is_real):
        """Create label tensors with the same size as the input.

        Parameters:
            prediction (tensor) - - tpyically the prediction from a discriminator
            target_is_real (bool) - - if the ground truth label is for real images or fake images

        Returns:
            A label tensor filled with ground truth label, and with the size of the input
        """

        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        return target_tensor.expand_as(prediction)

    def __call__(self, prediction, target_is_real):
        """Calculate loss given Discriminator's output and grount truth labels.

        Parameters:
            prediction (tensor) - - tpyically the prediction output from a discriminator
            target_is_real (bool) - - if the ground truth label is for real images or fake images

        Returns:
            the calculated loss.
        """
        if self.gan_mode in ['lsgan', 'vanilla']:
            if isinstance(prediction, list):
                # print('Multi-PatchGAN!')
                loss = 0
                for i in range(len(prediction)):
                    pred = prediction[i]
                    # import pdb
                    # pdb.set_trace()
                    target_tensor = self.get_target_tensor(pred, target_is_real)
                    loss += self.loss(pred, target_tensor)
                loss /= len(prediction)
            else:
                target_tensor = self.get_target_tensor(prediction, target_is_real)
                loss = self.loss(prediction, target_tensor)

        elif self.gan_mode == 'wgangp':
            if target_is_real:
                loss = -prediction.mean()
            else:
                loss = prediction.mean()
        return loss
    
        # if self.gan_mode in ['lsgan', 'vanilla']:
        #     target_tensor = self.get_target_tensor(prediction, target_is_real)
        #     loss = self.loss(prediction, target_tensor)
        # elif self.gan_mode == 'wgangp':
        #     if target_is_real:
        #         loss = -prediction.mean()
        #     else:
        #         loss = prediction.mean()
        # return loss

def info_nce_loss(features, n_views, temperature, device):
    half_size = len(features) // n_views
    labels = torch.cat([torch.arange(half_size) for i in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    labels = labels.to(device)
    
    features = F.normalize(features, dim=1)

    similarity_matrix = torch.matmul(features, features.T)
    # assert similarity_matrix.shape == (
    #     self.args.n_views * self.args.batch_size, self.args.n_views * self.args.batch_size)
    # assert similarity_matrix.shape == labels.shape

    # discard the main diagonal from both: labels and similarities matrix
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
    # assert similarity_matrix.shape == labels.shape

    # select and combine multiple positives
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

    # select only the negatives the negatives
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)

    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

    logits = logits / temperature
    return logits, labels

class DiffLoss(nn.Module):

    def __init__(self):
        super(DiffLoss, self).__init__()

    def forward(self, input1, input2):

        device = input1.device
        batch_size = input1.size(0)
        input1 = input1.view(batch_size, -1)
        input2 = input2.view(batch_size, -1)
        
        input1 -= torch.mean(input1, 0)
        input2 -= torch.mean(input2, 0)

        input1_l2_norm = torch.norm(input1, p=2, dim=1, keepdim=True)
        input1_l2_norm = torch.where(input1_l2_norm>=1e-6, input1_l2_norm, torch.tensor(1e-6).expand_as(input1_l2_norm).to(device))
        input1_l2 = input1.div(input1_l2_norm.expand_as(input1))

        input2_l2_norm = torch.norm(input2, p=2, dim=1, keepdim=True)
        input2_l2_norm = torch.where(input2_l2_norm>=1e-6, input2_l2_norm, torch.tensor(1e-6).expand_as(input2_l2_norm).to(device))
        input2_l2 = input2.div(input2_l2_norm.expand_as(input2))

        diff_loss = torch.mean((input1_l2.t().mm(input2_l2)).pow(2))

        return diff_loss
    
class Contrast_appearance(nn.Module):
    def __init__(self, batch_size, device, latent_dim, temperature=0.07) -> None:
        super(Contrast_appearance, self).__init__()
        self.batch_size = batch_size
        if isinstance(device, list):
            self.device = device[0]
        else:
            self.device = device
        self.criterion = torch.nn.CrossEntropyLoss()
        # softmax temperature (default: 0.07)
        self.temperature = temperature
        # self.fc_non = nn.Sequential(nn.Linear(latent_dim, 256), 
        #                             nn.ReLU(), 
        #                             nn.Linear(256, 128))

    def forward(self, a, b, a_hat, b_hat):
        # features = self.fc_non(torch.cat((a, b, a_hat, b_hat), dim=0))
        # a = features[0: self.batch_size]
        # b = features[self.batch_size: self.batch_size*2]
        # a_hat = features[self.batch_size*2: self.batch_size*3]
        # b_hat = features[self.batch_size*3: self.batch_size*4]
        logits, labels = info_nce_loss(torch.cat([a, b, a_hat, b_hat], dim=0), 2, self.temperature, self.device)
        loss = self.criterion(logits, labels)
        return loss
    
class Contrast_overall(nn.Module):
    def __init__(self, batch_size, device, latent_dim, temperature=0.07) -> None:
        super(Contrast_overall, self).__init__()
        self.batch_size = batch_size
        if isinstance(device, list):
            self.device = device[0]
        else:
            self.device = device
        self.criterion = torch.nn.CrossEntropyLoss()
        # softmax temperature (default: 0.07)
        self.temperature = temperature
        # self.fc_non = nn.Sequential(nn.Linear(latent_dim, 256), 
        #                             nn.ReLU(), 
        #                             nn.Linear(256, 128))

    def forward(self, a, b, c, d, a_hat, b_hat, c_hat, d_hat):
        # features = self.fc_non(torch.cat((a, b, c, d, a_hat, b_hat, c_hat, d_hat), dim=0))
        # a = features[0: self.batch_size]
        # b = features[self.batch_size: self.batch_size*2]
        # c = features[self.batch_size*2: self.batch_size*3]
        # d = features[self.batch_size*3: self.batch_size*4]
        # a_hat = features[self.batch_size*4: self.batch_size*5]
        # b_hat = features[self.batch_size*5: self.batch_size*6]
        # c_hat = features[self.batch_size*6: self.batch_size*7]
        # d_hat = features[self.batch_size*7: self.batch_size*8]
        logits, labels = info_nce_loss(torch.cat([a, b, c, d, 
                                                  a_hat, b_hat, c_hat, d_hat], dim=0), 2, self.temperature, self.device)
        loss = self.criterion(logits, labels)
        return loss


if __name__ == '__main__':
    # temperature = 0.07
    # device = torch.device('cpu')
    # feature = torch.randn(256, 128)
    # print(feature)
    # # logits, labels = info_nce_loss(4, 3, temperature, feature, device)
    # logits, labels = info_nce_loss(feature, 2, 0.07, torch.device('cpu'))
    # print(logits, labels)
    # print(F.cross_entropy(logits, labels))
    fea_a = torch.randn(64, 128, 1, 1)
    fea_b = torch.randn(64, 128, 1, 1)
    diff_loss = DiffLoss()
    loss = diff_loss(fea_a, fea_b)
    print(loss)
