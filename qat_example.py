# qat_example.py — PyTorch Native QAT (following YOLOv8-qat patterns)
#
# Uses torch.ao.quantization instead of NVIDIA's pytorch_quantization.
# Flow: deepcopy → fuse_modules → QAT wrapper → prepare_qat → fine-tune → convert → export

import torch
import torch.nn as nn
import torch.optim as optim
import copy

from torch.ao.quantization import (
    get_default_qat_qconfig,
    prepare_qat,
    convert,
    fuse_modules,
)


class QATWrapper(nn.Module):
    """
    Wraps an existing model with QuantStub/DeQuantStub for QAT.
    
    Following the YOLOv8-qat pattern: the wrapper injects quantization
    entry/exit points without modifying the original model class.
    """

    def __init__(self, model):
        super().__init__()
        self.quant = torch.quantization.QuantStub()
        self.model = model
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x


def fuse_teacher_modules(model):
    """
    Fuses Conv2d + BatchNorm2d layers in the TeacherNet architecture.
    
    TeacherNet has 3 blocks: (conv1, bn1), (conv2, bn2), (conv3, bn3).
    ReLU is applied via F.relu() in forward(), not as a module, so we
    only fuse Conv+BN pairs. If ReLU were a module, we'd fuse Conv+BN+ReLU.
    
    Fusion is required before QAT — it merges BN parameters into Conv
    weights so the quantized model doesn't need separate BN inference.
    """
    fuse_modules(
        model,
        [
            ["conv1", "bn1"],
            ["conv2", "bn2"],
            ["conv3", "bn3"],
        ],
        inplace=True,
    )
    return model


def apply_qat_and_train(teacher_model, train_loader, device, epochs=2, backend="x86"):
    """
    Full QAT pipeline using PyTorch native quantization.
    
    Args:
        teacher_model: Pre-trained FP32 model (TeacherNet)
        train_loader: Training DataLoader
        device: CUDA device for training
        epochs: Number of QAT fine-tuning epochs
        backend: Quantization backend — "x86" for server, "qnnpack" for mobile/ARM
    
    Returns:
        qat_model: Fine-tuned QAT model (still FP32 with fake-quant observers).
                    Call convert_and_export() to get the final INT8 model.
    """
    print("\n--- Starting Quantization Aware Training (QAT) ---")

    # 1. Deep copy to avoid modifying the original teacher
    qat_model = copy.deepcopy(teacher_model)

    # 2. Fuse Conv+BN modules (must be done before prepare_qat)
    #    Model must be on CPU and in eval mode for fusion
    qat_model.cpu()
    qat_model.eval()
    fuse_teacher_modules(qat_model)
    print(f"[QAT] Module fusion complete (Conv+BN fused)")

    # 3. Wrap with QuantStub/DeQuantStub
    qat_model = QATWrapper(qat_model)

    # 4. Set qconfig for all modules
    qat_model.qconfig = get_default_qat_qconfig(backend)
    print(f"[QAT] Using backend: {backend}")

    # 5. Prepare QAT — inserts fake-quant observers throughout the model
    #    Model must be in train mode for prepare_qat
    qat_model.train()
    prepare_qat(qat_model, inplace=True)
    print("[QAT] Model prepared with fake-quant observers")

    # 6. Move to GPU for fine-tuning
    qat_model = qat_model.to(device)

    # 7. Fine-tune with low learning rate
    optimizer = optim.SGD(qat_model.parameters(), lr=0.0001, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        qat_model.train()
        running_loss = 0.0
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)

            optimizer.zero_grad()
            loss = criterion(qat_model(img), label)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"[QAT] Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

    print("[QAT] Fine-tuning complete.")
    return qat_model


def convert_and_export(qat_model, filename="cifar_qat_int8.pt"):
    """
    Converts the QAT model to a true INT8 quantized model and saves it.
    
    Following YOLOv8-qat pattern:
      - Move to CPU (quantized ops are CPU-only for most backends)
      - convert() replaces fake-quant modules with real quantized modules
      - Save via TorchScript for deployment
    
    Args:
        qat_model: Fine-tuned QAT model (output of apply_qat_and_train)
        filename: Output file path
    
    Returns:
        quantized_model: INT8 quantized model on CPU
    """
    print(f"\n--- Converting & Exporting INT8 model to {filename} ---")

    # Must convert on CPU — quantized backends don't support CUDA inference
    qat_model.cpu()
    qat_model.eval()

    # Convert fake-quant → real INT8 quantized modules
    quantized_model = convert(qat_model)
    print("[Export] Converted to INT8 quantized model")

    # Save via TorchScript (preferred for quantized model deployment)
    scripted = torch.jit.script(quantized_model)
    torch.jit.save(scripted, filename)
    print(f"[Export] Saved TorchScript model: {filename}")

    return quantized_model
