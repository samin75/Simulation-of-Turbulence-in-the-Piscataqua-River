# main.py
# ------------------------------------------------------------
# Train on River Flow (RF), validate on RF, then test on SC/LOG
# ------------------------------------------------------------
from datetime import datetime
import os
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import ConvNet
from dataset import DatasetFromFolder


# ---------------------------
# Helpers
# ---------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_line(path: str, line: str) -> None:
    with open(path, "a") as f:
        f.write(line + "\n")


def build_loader(inp_dir: str, tgt_dir: str, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool):
    ds = DatasetFromFolder(inp_dir, tgt_dir, transform=False)
    return DataLoader(
        dataset=ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    loss_sum = 0.0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        pred = model(x)
        loss_sum += criterion(pred, y).item()
    return loss_sum / max(1, len(loader))


def save_checkpoint(model, optimizer, epoch, out_dir):
    ckpt_path = os.path.join(out_dir, f"model_epoch_{epoch}.tar")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        ckpt_path,
    )
    print(f"Checkpoint saved to {ckpt_path}")


# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Train RF, validate RF, test SC/LOG")
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])

    # Restart
    parser.add_argument("--restart", type=int, default=0, help="epoch number to restart from (0 = no restart)")

    # Paths
    # RF training + RF validation (same BC/distribution)
    parser.add_argument("--train_in", type=str, default="./datasets/train/rf/input/")
    parser.add_argument("--train_tg", type=str, default="./datasets/train/rf/target/")
    parser.add_argument("--val_in", type=str, default="./datasets/val/rf/input/")
    parser.add_argument("--val_tg", type=str, default="./datasets/val/rf/target/")

    # Final tests: different BCs (distribution shift)
    parser.add_argument("--test_sc_in", type=str, default="./datasets/test/sc/input/")
    parser.add_argument("--test_sc_tg", type=str, default="./datasets/test/sc/target/")
    parser.add_argument("--test_log_in", type=str, default="./datasets/test/log/input/")
    parser.add_argument("--test_log_tg", type=str, default="./datasets/test/log/target/")

    # Output
    parser.add_argument("--out_dir", type=str, default="./trained_model/")
    parser.add_argument("--ckpt_every", type=int, default=10)

    opt = parser.parse_args()

    # Device
    use_cuda = (opt.device == "cuda") and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")
    if use_cuda:
        print("Let's use", torch.cuda.device_count(), "GPUs!")

    # Reproducibility
    torch.manual_seed(opt.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(opt.seed)

    # Output dir + logs
    ensure_dir(opt.out_dir)
    train_log = os.path.join(opt.out_dir, "TrainingError_RF.dat")
    val_log = os.path.join(opt.out_dir, "ValidationError_RF.dat")
    test_sc_log = os.path.join(opt.out_dir, "TestError_SC.dat")
    test_log_log = os.path.join(opt.out_dir, "TestError_LOG.dat")

    # If fresh start, clear logs
    if opt.restart == 0:
        open(train_log, "w").close()
        open(val_log, "w").close()
        open(test_sc_log, "w").close()
        open(test_log_log, "w").close()

    # DataLoaders (only train+val are needed to start training)
    print("===> Loading RF train/val datasets")
    pin_memory = use_cuda
    train_loader = build_loader(opt.train_in, opt.train_tg, opt.batch_size, True, opt.num_workers, pin_memory)
    val_loader = build_loader(opt.val_in, opt.val_tg, opt.batch_size, False, opt.num_workers, pin_memory)

    # Model + optim
    print("===> Building model")
    model = ConvNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=400, gamma=0.7)
    criterion = nn.MSELoss()

    # Restart
    start_epoch = 1
    if opt.restart != 0:
        ckpt_path = os.path.join(opt.out_dir, f"model_epoch_{opt.restart}.tar")
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        # scheduler state not saved previously; we advance it manually:
        for _ in range(opt.restart):
            scheduler.step()
        start_epoch = opt.restart + 1
        print(f"Restarted from: {ckpt_path}")

    # ---------------------------
    # Train loop (RF train + RF val)
    # ---------------------------
    for epoch in range(start_epoch, opt.epochs + 1):
        model.train()
        start = datetime.now()
        epoch_loss = 0.0

        for iteration, batch in enumerate(train_loader, 1):
            x, y = batch[0].to(device), batch[1].to(device)

            pred = model(x)
            loss = criterion(pred, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            print(f"===> Epoch[{epoch}]({iteration}/{len(train_loader)}): Loss: {loss.item():.8f}")

        scheduler.step()
        train_avg = epoch_loss / max(1, len(train_loader))
        lr_now = scheduler.get_last_lr()[0]

        # RF validation (same distribution)
        val_avg = evaluate(model, val_loader, device, criterion)

        elapsed = datetime.now() - start
        print(f"Learning rate: {lr_now}")
        print(f"===> Epoch {epoch} Complete: Train(RF) Avg. Loss: {train_avg:.8f} | Val(RF) Avg. Loss: {val_avg:.8f}")
        print(f"Epoch {epoch} completed in: {elapsed}")

        write_line(train_log, f"{train_avg:.8f}, {elapsed}")
        write_line(val_log, f"{val_avg:.8f}, {elapsed}")

        if epoch % opt.ckpt_every == 0:
            save_checkpoint(model, optimizer, epoch, opt.out_dir)

    # ---------------------------
    # Final tests (SC + LOG)
    # These are loaded ONLY after training finishes.
    # ---------------------------
    print("\n===> Final evaluation on distribution-shift BCs (SC, LOG)")

    # Straight Channel test
    if os.path.isdir(opt.test_sc_in) and os.path.isdir(opt.test_sc_tg):
        sc_loader = build_loader(opt.test_sc_in, opt.test_sc_tg, opt.batch_size, False, opt.num_workers, pin_memory)
        sc_loss = evaluate(model, sc_loader, device, criterion)
        print(f"===> TEST (SC): Avg. Loss: {sc_loss:.8f}")
        write_line(test_sc_log, f"{sc_loss:.8f}")
    else:
        print("SC test folders not found; skipping SC test.")
        print(f"  expected: {opt.test_sc_in} and {opt.test_sc_tg}")

    # LOG test
    if os.path.isdir(opt.test_log_in) and os.path.isdir(opt.test_log_tg):
        log_loader = build_loader(opt.test_log_in, opt.test_log_tg, opt.batch_size, False, opt.num_workers, pin_memory)
        log_loss = evaluate(model, log_loader, device, criterion)
        print(f"===> TEST (LOG): Avg. Loss: {log_loss:.8f}")
        write_line(test_log_log, f"{log_loss:.8f}")
    else:
        print("LOG test folders not found; skipping LOG test.")
        print(f"  expected: {opt.test_log_in} and {opt.test_log_tg}")


if __name__ == "__main__":
    main()
