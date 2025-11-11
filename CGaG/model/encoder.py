import torch
import torch.nn as nn

# Full Convolutional Network
class Full_Conv_Encoder(nn.Module):
    def __init__(self, num_additional_ids=128, num_filters=8):
        super(Full_Conv_Encoder, self).__init__()
        conv1 = nn.Conv2d(3, num_filters, 4, 2, 1)
        conv2 = nn.Conv2d(num_filters, num_filters * 2, 4, 2, 1)
        conv3 = nn.Conv2d(num_filters * 2, num_filters * 4, 4, 2, 1)
        conv4 = nn.Conv2d(num_filters * 4, num_filters * 8, 3, 1, 1)
        conv5 = nn.Conv2d(num_filters * 8, num_filters * 8, 4, 2, 1)
        conv6 = nn.Conv2d(num_filters * 8, num_filters * 8, 3, 1, 1)
        conv7 = nn.Conv2d(num_filters * 8, num_filters * 8, 4, 2, 1)
        conv8 = nn.Conv2d(num_filters * 8, num_additional_ids, 3, 1, 1)

        batch_norm = nn.BatchNorm2d(num_filters)
        batch_norm2_0 = nn.BatchNorm2d(num_filters * 2)
        batch_norm4_0 = nn.BatchNorm2d(num_filters * 4)
        batch_norm8_0 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_1 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_2 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_3 = nn.BatchNorm2d(num_filters * 8)

        leaky_relu = nn.LeakyReLU(0.2, True)

        self.model = nn.Sequential(conv1, leaky_relu, conv2, batch_norm2_0, \
                          leaky_relu, conv3, batch_norm4_0, leaky_relu, \
                          conv4, batch_norm8_0, leaky_relu, conv5, 
                          batch_norm8_1, leaky_relu, conv6, batch_norm8_2, 
                          leaky_relu, conv7, batch_norm8_3, leaky_relu, conv8)

        self.pooling = nn.AdaptiveAvgPool2d((1, 1))
    
    def forward(self, x):
        fea_map = self.model(x)
        vec = self.pooling(fea_map)
        fea_vec = torch.flatten(vec, 1)
        return fea_map, fea_vec
    

    

if __name__ == '__main__':
    image = torch.randn(10, 3, 128, 128)
    net = Full_Conv_Encoder(256, 8)
    fea_map, vec = net(image)
    from torchsummary import summary
    summary(net, image, device='cpu')
    print(fea_map.shape)
    print(vec.shape)