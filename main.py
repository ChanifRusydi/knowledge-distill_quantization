import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optimizer
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from kd import student_train_kd

class TeacherNet(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super(TeacherNet,self).__init__(*args, **kwargs)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        