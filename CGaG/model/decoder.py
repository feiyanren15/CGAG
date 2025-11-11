import torch
import torch.nn as nn

# Full Convolutional Network
class Full_Conv_Decoder(nn.Module):
    def __init__(self, num_input_channels, num_filters=8):
        super(Full_Conv_Decoder, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear',align_corners=True)

        dconv1 = nn.Conv2d(num_input_channels, num_filters*8, 3, 1, 1)
        # dconv2 = nn.Conv2d(num_filters*8, num_filters*8, 3, 1, 1)
        dconv3 = nn.Conv2d(num_filters*8, num_filters*8, 3, 1, 1)
        dconv4 = nn.Conv2d(num_filters*8 + num_filters*8, num_filters * 8, 3, 1, 1)     
        dconv5 = nn.Conv2d(num_filters*8 + num_filters*8, num_filters * 4, 3, 1, 1)
        dconv6 = nn.Conv2d(num_filters*4 + num_filters*4, num_filters * 2, 3, 1, 1)
        dconv7 = nn.Conv2d(num_filters*2 , num_filters, 3, 1, 1)
        dconv8 = nn.Conv2d(num_filters , 3, 3, 1, 1)

        self.conv1 = nn.Conv2d(num_input_channels // 2, num_input_channels, 1)
        self.conv3 = nn.Conv2d(num_input_channels // 2, num_filters * 8, 1)
        self.conv4 = nn.Conv2d(num_input_channels // 2, num_filters * 8, 1)
        self.conv5 = nn.Conv2d(num_input_channels // 2, num_filters * 8, 1)
        self.conv6 = nn.Conv2d(num_input_channels // 2, num_filters * 4, 1)
        self.conv7 = nn.Conv2d(num_input_channels // 2, num_filters * 2, 1)
        self.conv8 = nn.Conv2d(num_input_channels // 2, num_filters, 1)

        batch_norm = nn.BatchNorm2d(num_filters)
        batch_norm2_0 = nn.BatchNorm2d(num_filters * 2)
        batch_norm2_1 = nn.BatchNorm2d(num_filters * 2)
        batch_norm4_0 = nn.BatchNorm2d(num_filters * 4)
        batch_norm4_1 = nn.BatchNorm2d(num_filters * 4 + num_filters * 4)
        batch_norm8_0 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_1 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_2 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_3 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_4 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_5 = nn.BatchNorm2d(num_filters * 8)
        batch_norm8_6 = nn.BatchNorm2d(num_filters * 8 + num_filters * 8)
        batch_norm8_7 = nn.BatchNorm2d(num_filters * 8 + num_filters * 8)

        leaky_relu = nn.LeakyReLU(0.2)
        relu = nn.ReLU()
        tanh = nn.Tanh()

        self.layer1 = nn.Sequential(relu, dconv1)
        self.layer3 = nn.Sequential(batch_norm8_4, relu, self.up, dconv3)
        self.layer4 = nn.Sequential(batch_norm8_6, relu, dconv4)
        self.layer5 = nn.Sequential(batch_norm8_7, relu, self.up, dconv5)
        self.layer6 = nn.Sequential(batch_norm4_1, relu, self.up, dconv6)
        self.layer7 = nn.Sequential(batch_norm2_1, relu, self.up, dconv7)
        self.layer8 = nn.Sequential(batch_norm, relu, self.up, dconv8, tanh)

    def forward(self, au_map, domain_map):   
        x = self.layer1(torch.cat((au_map, domain_map), 1))
        
        x = self.layer3(x)
        domain_map = self.up(domain_map)

        x = self.layer4(torch.cat((x, self.conv4(domain_map)), 1))

        x = self.layer5(torch.cat((x, self.conv5(domain_map)), 1))
        domain_map = self.up(domain_map)

        x = self.layer6(torch.cat((x, self.conv6(domain_map)), 1))
        domain_map = self.up(domain_map)

        x = self.layer7(x)
        domain_map = self.up(domain_map)

        x = self.layer8(x)
        return x
    

if __name__ == '__main__':
    fea_map = torch.randn(10, 256, 7, 7)
    net = Full_Conv_Decoder(512)
    x = net(fea_map, fea_map)
    print(x.shape)

