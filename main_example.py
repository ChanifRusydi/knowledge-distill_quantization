import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Import the custom modules
import kd_example
import qat_example

# Check for GPU (QAT requires CUDA usually)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")

# ==========================================
# 1. PREPARE DATA (CIFAR10)
# ==========================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

# ==========================================
# 2. DEFINE ARCHITECTURES
# ==========================================

# A "Large" Model (The Teacher)
class TeacherNet(nn.Module):
    def __init__(self):
        super(TeacherNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(256 * 4 * 4, 10) 

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.reshape(-1, 256 * 4 * 4)
        x = self.fc(x)
        return x

# A "Small" Model (The Student) - Fewer Channels
class StudentNet(nn.Module):
    def __init__(self):
        super(StudentNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1) 
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1) 
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1) 
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(64 * 4 * 4, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = x.reshape(-1, 64 * 4 * 4)
        x = self.fc(x)
        return x

# Helper: Standard Evaluation Loop
def evaluate(model, loader, name="Model"):
    model.eval()
    # Detect model device — quantized models may not have standard parameters,
    # so fall back to buffers, then default to CPU
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        try:
            model_device = next(model.buffers()).device
        except StopIteration:
            model_device = torch.device("cpu")
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(model_device), labels.to(model_device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    acc = 100 * correct / total
    print(f"[{name}] Accuracy: {acc:.2f}%")
    return acc

if __name__ == "__main__":
    # ==========================================
    # 3. PHASE A: TRAIN TEACHER (BASELINE)
    # ==========================================
    print("\n--- Phase A: Training Teacher (FP32) ---")
    teacher = TeacherNet().to(device)
    optimizer = optim.Adam(teacher.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(5):
        teacher.train()
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)
            optimizer.zero_grad()
            loss = criterion(teacher(img), label)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1} done.")

    evaluate(teacher, test_loader, "Teacher FP32")

    # Save Teacher model (TorchScript for portable inference)
    teacher.cpu().eval()
    teacher_scripted = torch.jit.script(teacher)
    torch.jit.save(teacher_scripted, "cifar_teacher_fp32.pt")
    print("[Save] Teacher FP32 saved: cifar_teacher_fp32.pt")
    teacher.to(device)  # Move back for subsequent phases

    # ==========================================
    # 4. PHASE B: KNOWLEDGE DISTILLATION (KD)
    # ==========================================
    # Initialize a fresh student
    student = StudentNet().to(device)
    
    # Train using the external kd.py module
    student = kd_example.train_student_with_kd(
        teacher=teacher, 
        student=student, 
        train_loader=train_loader, 
        device=device, 
        epochs=5, 
        T=4.0, 
        alpha=0.7
    )
    
    evaluate(student, test_loader, "Student + KD")

    # Save Student model (TorchScript for portable inference)
    student.cpu().eval()
    student_scripted = torch.jit.script(student)
    torch.jit.save(student_scripted, "cifar_student_kd.pt")
    print("[Save] Student + KD saved: cifar_student_kd.pt")
    student.to(device)  # Move back in case needed

    # ==========================================
    # 5. PHASE C: QUANTIZATION AWARE TRAINING (QAT)
    # ==========================================
    # Apply QAT using PyTorch native quantization (qat_example.py)
    qat_model = qat_example.apply_qat_and_train(
        teacher_model=teacher, 
        train_loader=train_loader, 
        device=device, 
        epochs=2,
    )

    evaluate(qat_model, test_loader, "Teacher + QAT (Fake-Quant)")

    # ==========================================
    # 6. EXPORT (Convert to INT8 & Save)
    # ==========================================
    quantized_model = qat_example.convert_and_export(qat_model, filename="cifar_qat_int8.pt")

    # Evaluate the final INT8 model (runs on CPU)
    evaluate(quantized_model, test_loader, "Teacher + QAT (INT8 Quantized)")