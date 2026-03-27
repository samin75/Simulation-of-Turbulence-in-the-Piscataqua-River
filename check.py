from __future__ import print_function
import argparse
import torch
import os
import numpy as np
from model import ConvNet

# ---------------------------
# Argument Parser
# ---------------------------
parser = argparse.ArgumentParser(description='PyTorch Super Res Example')
parser.add_argument('--model', type=str, required=True, help='Path to trained model file')
parser.add_argument('--path', type=str, default='./test', help='Folder containing .npy input files')
parser.add_argument('--cuda', action='store_true', help='Use CUDA if available')
opt = parser.parse_args()


# ---------------------------
# Helper: Safe mkdir
# ---------------------------
def sdmkdir(x):
    if not os.path.isdir(x):
        os.makedirs(x)


# ---------------------------
# Process a single file
# ---------------------------
def data_process(filepath, outname1):
    print(f"Processing file: {filepath}")
    y = np.load(filepath)  # Shape could be [4, D, H, W] or [D, H, W]
    y = y.astype(np.float32)

    # 🧠 Handle shape safely
    if y.ndim == 4:
        y = y[0]  # Take first channel (u-velocity)
    elif y.ndim != 3:
        raise ValueError(f"Unexpected input shape: {y.shape}")

    # [D, H, W] → [1, 1, D, H, W]
    input_tensor = torch.from_numpy(y).unsqueeze(0).unsqueeze(0)

    # 🧠 Load model
    model = ConvNet()
    checkpoint = torch.load(opt.model, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    # 🧠 Send to GPU if requested
    if opt.cuda and torch.cuda.is_available():
        model = model.cuda()
        input_tensor = input_tensor.cuda()
    else:
        model = model.cpu()
        input_tensor = input_tensor.cpu()

    # 🧠 Run the model
    with torch.no_grad():
        output = model(input_tensor)

    # 🧠 Save result
    output_numpy = output[0].detach().cpu().numpy()
    np.save(outname1, output_numpy)
    print("✅ Output saved to:", outname1)


# ---------------------------
# Process all files in a folder
# ---------------------------
def path_process(path, out1):
    sdmkdir(out1)
    all_files = []
    for x in os.listdir(path):
        if x.endswith(".npy"):
            all_files.append((os.path.join(path, x), x))
    for full_path, name in all_files:
        out_path = os.path.join(out1, name)
        data_process(full_path, out_path)


# ---------------------------
# Main Execution
# ---------------------------
if __name__ == '__main__':
    input_path = opt.path
    output_path = f"{opt.path}/output/"
    path_process(input_path, output_path)
