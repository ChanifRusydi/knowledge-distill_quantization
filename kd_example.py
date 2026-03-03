# kd.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

def train_student_with_kd(teacher, student, train_loader, device, epochs=5, T=4.0, alpha=0.7):
    """
    Trains a student model using Knowledge Distillation from a teacher model.
    T: Temperature for softening probabilities.
    alpha: Weight for the KD loss (0.7 means 70% teacher guidance, 30% hard labels).
    """
    print("\n--- Starting Knowledge Distillation (KD) ---")
    teacher.eval() # CRITICAL: Teacher must be frozen
    student.train()
    
    optimizer = optim.Adam(student.parameters(), lr=0.001)
    
    for epoch in range(epochs):
        running_loss = 0.0
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)
            
            # 1. Teacher Forward Pass (No Gradients)
            with torch.no_grad():
                teacher_logits = teacher(img)
            
            # 2. Student Forward Pass
            student_logits = student(img)
            
            # 3. Hard Label Loss (Standard Cross Entropy)
            loss_hard = F.cross_entropy(student_logits, label)
            
            # 4. Soft Label Loss (KL Divergence)
            loss_soft = nn.KLDivLoss(reduction='batchmean')(
                F.log_softmax(student_logits / T, dim=1),
                F.softmax(teacher_logits / T, dim=1)
            ) * (T * T)
            
            # 5. Combined Loss
            loss = (1. - alpha) * loss_hard + alpha * loss_soft
            
            # Backprop
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"[KD] Epoch {epoch+1}/{epochs} | Loss: {running_loss/len(train_loader):.4f}")
        
    return student