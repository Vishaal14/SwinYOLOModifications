# -*- coding: utf-8 -*-
import os, sys, subprocess, csv
from pathlib import Path
from copy import deepcopy
from tqdm import tqdm

PIP = [sys.executable, "-m", "pip"]
subprocess.run(PIP + ["install", "-q", "timm", "albumentations==1.3.1",
                "opencv-python", "pyyaml", "tqdm"], check=True)
subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5.git"], check=False)
subprocess.run(PIP + ["install", "-q", "-r", "yolov5/requirements.txt"], check=True)

HOME      = Path.home()
YOLO_ROOT = HOME / "yolov5"
DATA_YAML = YOLO_ROOT / "Pascal-Voc-0712-Standard" / "data.yaml"
HYP_YAML  = YOLO_ROOT / "data" / "hyps" / "hyp.scratch-low.yaml"
WEIGHTS   = YOLO_ROOT / "yolov5s.pt"
CSV_PATH  = HOME / "metrics_vanilla_standard.csv"
BEST_CKPT = HOME / "best_vanilla_standard.pt"
RESUME_DIR = HOME / "checkpoints_vanilla_standard"
RESUME_DIR.mkdir(exist_ok=True)

subprocess.run(["wget", "-q", "-nc",
    "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
    "-P", str(YOLO_ROOT)], check=True)

os.chdir(str(YOLO_ROOT))
sys.path.append(str(YOLO_ROOT))
assert DATA_YAML.exists(), "Run prepare_standard.py first to build the combined dataset!"

import torch, yaml
import torch.backends.cudnn as cudnn
from utils.dataloaders import create_dataloader
from utils.loss import ComputeLoss
from val import run as val_run
from utils.torch_utils import select_device
from models.yolo import Model

cudnn.benchmark = True

IMG_SIZE      = 384
BATCH_SIZE    = 8
EPOCHS        = 120
LR            = 1e-2
WARMUP_EPOCHS = 3
SAVE_INTERVAL = 5
VAL_INTERVAL  = 5

VOC_CLASSES = [
    "aeroplane","bicycle","bird","boat","bottle",
    "bus","car","cat","chair","cow",
    "diningtable","dog","horse","motorbike","person",
    "pottedplant","sheep","sofa","train","tvmonitor"
]

DEVICE = select_device("0" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

with open(DATA_YAML) as f: data = yaml.safe_load(f)
with open(HYP_YAML)  as f: hyp  = yaml.safe_load(f)
hyp['mosaic']=1.0; hyp['mixup']=0.1; hyp['label_smoothing']=0.1
nc = int(data["nc"])

with open(YOLO_ROOT / "models" / "yolov5s.yaml") as f: cfg = yaml.safe_load(f)
cfg['nc'] = nc
patched = HOME / "yolov5s_standard.yaml"
with open(patched, 'w') as f: yaml.dump(cfg, f)

model = Model(str(patched)).to(DEVICE)
model.names = VOC_CLASSES

ckpt_pt   = torch.load(str(WEIGHTS), map_location="cpu", weights_only=False)
state     = ckpt_pt["model"].float().state_dict()
model_state = model.state_dict()
matched   = {k: v for k, v in state.items()
             if k in model_state and v.shape == model_state[k].shape}
model_state.update(matched)
model.load_state_dict(model_state)
print(f"Loaded {len(matched)}/{len(model_state)} pretrained layers from yolov5s.pt")

model.hyp = hyp
print(f"Vanilla YOLOv5s VOC0712 | nc={nc} | "
      f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

compute_loss = ComputeLoss(model)
optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=5e-4)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)

START_EPOCH = 0; best_map50 = 0.0
ckpts = sorted(RESUME_DIR.glob("checkpoint_epoch*.pt"),
               key=lambda x: int(x.stem.split("epoch")[-1]))
if ckpts:
    c = torch.load(str(ckpts[-1]), map_location=DEVICE, weights_only=False)
    model.load_state_dict(c["model_state_dict"])
    optimizer.load_state_dict(c["optimizer_state_dict"])
    scheduler.load_state_dict(c["scheduler_state_dict"])
    START_EPOCH = c["epoch"] + 1; best_map50 = c["best_map50"]
    print(f"Resumed from epoch {START_EPOCH} | best: {best_map50:.4f}")
else:
    print("Starting fresh")

train_loader, _ = create_dataloader(
    path=data["train"], imgsz=IMG_SIZE, batch_size=BATCH_SIZE,
    stride=32, single_cls=False, hyp=hyp, augment=True,
    cache=False, rect=False, rank=-1, workers=4)
val_loader, _ = create_dataloader(
    path=data["val"], imgsz=IMG_SIZE, batch_size=BATCH_SIZE,
    stride=32, single_cls=False, hyp=hyp, augment=False,
    cache=False, rect=True, rank=-1, workers=4)

if START_EPOCH == 0:
    with open(CSV_PATH, "w", newline="") as f:
        csv.writer(f).writerow(["epoch","box_loss","obj_loss","cls_loss",
                                 "total_loss","precision","recall","map50","map5095","lr"])

for epoch in range(START_EPOCH, EPOCHS):
    model.train()
    pbar  = tqdm(train_loader, desc=f"[Vanilla-Std] Epoch {epoch+1}/{EPOCHS}")
    mloss = torch.zeros(3, device=DEVICE)

    for imgs, targets, paths, _ in pbar:
        imgs    = imgs.to(DEVICE).float() / 255.0
        targets = targets.to(DEVICE)
        loss, loss_items = compute_loss(model(imgs), targets)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        mloss = mloss * 0.9 + loss_items * 0.1
        pbar.set_postfix(box=f"{mloss[0]:.3f}", obj=f"{mloss[1]:.3f}",
                         cls=f"{mloss[2]:.3f}", total=f"{loss.item():.3f}")

    if epoch < WARMUP_EPOCHS:
        lr_scale = (epoch + 1) / WARMUP_EPOCHS
        for pg in optimizer.param_groups: pg['lr'] = LR * lr_scale
    else:
        scheduler.step()
    lr = optimizer.param_groups[0]['lr']
    print(f"[Vanilla-Std] Ep{epoch+1} loss={loss.item():.4f} lr={lr:.6f}")

    if (epoch + 1) % SAVE_INTERVAL == 0:
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_map50": best_map50},
                   str(RESUME_DIR / f"checkpoint_epoch{epoch+1}.pt"))

    P = R = mAP50 = mAP5095 = 0.
    if (epoch + 1) % VAL_INTERVAL == 0 or (epoch + 1) == EPOCHS:
        model.eval()
        with torch.no_grad():
            em = deepcopy(model).to(DEVICE)
            res, _, _ = val_run(data=data, model=em, dataloader=val_loader,
                                imgsz=IMG_SIZE, conf_thres=0.001, iou_thres=0.6,
                                device=DEVICE, single_cls=False,
                                save_json=False, verbose=False)
        del em; torch.cuda.empty_cache()
        P, R, mAP50, mAP5095 = res[:4]
        print(f"[Vanilla-Std] mAP@0.5={mAP50:.4f} mAP@0.5:0.95={mAP5095:.4f}")
        if mAP50 > best_map50:
            best_map50 = mAP50
            torch.save(model.state_dict(), str(BEST_CKPT))
            print(f"New best: {best_map50:.4f}")
        model.train(); torch.set_grad_enabled(True)

    with open(CSV_PATH, "a", newline="") as f:
        csv.writer(f).writerow([epoch+1, float(mloss[0]), float(mloss[1]), float(mloss[2]),
                                 float(loss.item()), float(P), float(R),
                                 float(mAP50), float(mAP5095), float(lr)])

print(f"\nVanilla Standard done | Best mAP@0.5: {best_map50:.4f}")

import os
os.system('sudo shutdown -h now')
