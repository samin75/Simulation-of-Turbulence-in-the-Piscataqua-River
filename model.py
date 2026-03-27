import torch
import torch.nn as nn
import torch.nn.init as init

class ConvNet(nn.Module):
    def __init__(self, num_channels=1):  # default to 3 for (u,v,w), use 2 for (u,v)
        super(ConvNet, self).__init__()

        self.layer1 = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(5, 5, 5), stride=(3, 3, 3), padding=(2, 2, 2), bias=False),
            nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Conv3d(8, 16, kernel_size=(5, 5, 5), stride=(3, 3, 3), padding=(2, 2, 2), bias=False),
            nn.ReLU()
        )
        self.layer3 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=(5, 5, 5), stride=(3, 3, 3), padding=(2, 2, 2), bias=False),
            nn.ReLU()
        )
        self.layer4 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=(5, 5, 5), stride=(3, 3, 3), padding=(2, 2, 2), bias=False),
            nn.ReLU()
        )

        self.layer5 = nn.Sequential(
            nn.ConvTranspose3d(64, 32, kernel_size=(5, 5, 5), stride=(3, 3, 3), padding=(1, 2, 2), bias=False),
            nn.ReLU()
        )
        self.layer6 = nn.Sequential(
            nn.ConvTranspose3d(32, 16, kernel_size=(5, 5, 5), stride=(3, 3, 3), padding=(2, 1, 1), bias=False),
            nn.ReLU()
        )
        self.layer7 = nn.Sequential(
            nn.ConvTranspose3d(16, 8, kernel_size=(5, 5, 5), stride=(3, 3, 3), padding=(3, 2, 2), bias=False),
            nn.ReLU()
        )

        # Final output layer: num_channels = 3 for u,v,w; or 2 for u,v
        self.output = nn.Sequential(
            nn.ConvTranspose3d(8, num_channels, kernel_size=(5, 5, 4), stride=(3, 3, 3), padding=(4, 2, 4))
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.output(x)
        return x

