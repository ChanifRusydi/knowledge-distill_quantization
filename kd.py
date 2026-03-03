import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optimizer

def student_train_kd(teacher,
    student,
    train_loader,
    device,
    epochs = 5,
    T = 0.4,
    alpha = 0.7
):
    teacher.eval()
    student.train()
    
    optimizers = optimizer.Adam(student.parameters(), lr=0.001)
    for epoch in range(epochs):
        running_loss = 0.0
        for img, label in train_loader:
            img,label = img.to(device), label.to(device)