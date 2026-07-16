import os, sys, subprocess, csv, math
from pathlib import Path
from copy import deepcopy
from tqdm import tqdm

PIP = [sys.executable, "-m", "pip"]
subprocess.run(PIP + ["install", "-q", "timm", "albumentations==1.3.1",
                "opencv-python", "pyyaml", "tqdm"], check=True)
subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5.git"], check=False)
subprocess.run(PIP + ["install", "-q", "-r", "yolov5/requirements.txt"], check=True)

HOME       = Path.home()
YOLO_ROOT  = HOME / "yolov5"
DATA_YAML  = YOLO_ROOT / "Pascal-Voc-0712-Standard" / "data.yaml"
HYP_YAML   = YOLO_ROOT / "data" / "hyps" / "hyp.scratch-low.yaml"
WEIGHTS    = YOLO_ROOT / "yolov5s.pt"
CSV_PATH   = HOME / "metrics_swin_bifpn_standard.csv"
BEST_CKPT  = HOME / "best_swin_bifpn_standard.pt"
RESUME_DIR = HOME / "checkpoints_bifpn_standard"
RESUME_DIR.mkdir(exist_ok=True)

subprocess.run(["wget", "-q", "-nc",
    "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
    "-P", str(YOLO_ROOT)], check=True)

os.chdir(str(YOLO_ROOT))
sys.path.append(str(YOLO_ROOT))
assert DATA_YAML.exists(), "Run prepare_standard.py first!"

import torch, yaml
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import timm
from utils.dataloaders import create_dataloader
from utils.loss import ComputeLoss
from val import run as val_run
from utils.torch_utils import select_device
from models.yolo import Detect

cudnn.benchmark = True

class ConvBnAct(nn.Module):
    def __init__(self, c_in, c_out, k=1, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, bias=False)
        self.bn   = nn.BatchNorm2d(c_out)
        self.act  = nn.SiLU(inplace=True)
    def forward(self, x): return self.act(self.bn(self.conv(x)))

class CoordinateAttention(nn.Module):
    def __init__(self, inp, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1  = nn.Conv2d(inp, mip, 1, 1, 0)
        self.bn1    = nn.BatchNorm2d(mip)
        self.act    = nn.ReLU(inplace=True)
        self.conv_h = nn.Conv2d(mip, inp, 1, 1, 0)
        self.conv_w = nn.Conv2d(mip, inp, 1, 1, 0)
    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y   = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        return identity * torch.sigmoid(self.conv_h(x_h)) \
                        * torch.sigmoid(self.conv_w(x_w.permute(0, 1, 3, 2)))

class SwinBackbone(nn.Module):
    def __init__(self, variant="swin_base_patch4_window12_384"):
        super().__init__()
        self.swin = timm.create_model(variant, pretrained=True, num_classes=0)
        self.cv3  = nn.Conv2d(256, 256, 1)
        self.cv4  = nn.Conv2d(512, 512, 1)
        self.cv5  = nn.Conv2d(1024, 1024, 1)
        self.required_multiple = 384
    def forward(self, x):
        B, C, H0, W0 = x.shape; m = self.required_multiple
        pad_h = (math.ceil(H0/m)*m) - H0
        pad_w = (math.ceil(W0/m)*m) - W0
        if pad_h or pad_w: x = F.pad(x, (0, pad_w, 0, pad_h))
        Hp, Wp = x.shape[-2], x.shape[-1]
        x = self.swin.patch_embed(x)
        if hasattr(self.swin, "absolute_pos_embed") and self.swin.absolute_pos_embed is not None:
            x = x + self.swin.absolute_pos_embed
        if hasattr(self.swin, "pos_drop") and self.swin.pos_drop is not None:
            x = self.swin.pos_drop(x)
        def t2m(t, H, W): return t.view(B, H, W, t.shape[-1]).permute(0, 3, 1, 2).contiguous()
        Ht, Wt = Hp//4, Wp//4; outs = []
        for i, layer in enumerate(self.swin.layers):
            x = layer(x)
            if i > 0: Ht //= 2; Wt //= 2
            if i in (1, 2, 3): outs.append(t2m(x, Ht, Wt))
        f3, f4, f5 = outs
        return [self.cv3(f3), self.cv4(f4), self.cv5(f5)]

class FeatureSelector(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.fc(x).view(x.size(0), x.size(1), 1, 1)


class SeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dw  = nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch, bias=False)
        self.pw  = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class BiFPNLayer(nn.Module):

    EPS = 1e-4

    def __init__(self, ch):
        super().__init__()
        self.w_p4_td  = nn.Parameter(torch.ones(2))
        self.w_p3_out = nn.Parameter(torch.ones(2))
        self.w_p4_out = nn.Parameter(torch.ones(3))
        self.w_p5_out = nn.Parameter(torch.ones(2))
        self.conv_p4_td  = SeparableConv(ch, ch)
        self.conv_p3_out = SeparableConv(ch, ch)
        self.conv_p4_out = SeparableConv(ch, ch)
        self.conv_p5_out = SeparableConv(ch, ch)

    def _fuse(self, w, *feats):
        w = F.relu(w)
        w = w / (w.sum() + self.EPS)
        return sum(w[i] * feats[i] for i in range(len(feats)))

    def forward(self, p3, p4, p5):
        p4_td  = self.conv_p4_td(self._fuse(self.w_p4_td,
                     p4, F.interpolate(p5, size=p4.shape[2:], mode='nearest')))
        p3_out = self.conv_p3_out(self._fuse(self.w_p3_out,
                     p3, F.interpolate(p4_td, size=p3.shape[2:], mode='nearest')))
        p4_out = self.conv_p4_out(self._fuse(self.w_p4_out,
                     p4, p4_td, F.max_pool2d(p3_out, 2, 2)))
        p5_out = self.conv_p5_out(self._fuse(self.w_p5_out,
                     p5, F.max_pool2d(p4_out, 2, 2)))
        return p3_out, p4_out, p5_out


class BiFPNNeck(nn.Module):
    OUT_CH     = 256
    NUM_LAYERS = 2

    def __init__(self, ch=(256, 512, 1024)):
        super().__init__()
        c3, c4, c5 = ch
        d = self.OUT_CH
        self.proj_p3 = nn.Sequential(nn.Conv2d(c3, d, 1, bias=False),
                                     nn.BatchNorm2d(d), nn.ReLU(inplace=True))
        self.proj_p4 = nn.Sequential(nn.Conv2d(c4, d, 1, bias=False),
                                     nn.BatchNorm2d(d), nn.ReLU(inplace=True))
        self.proj_p5 = nn.Sequential(nn.Conv2d(c5, d, 1, bias=False),
                                     nn.BatchNorm2d(d), nn.ReLU(inplace=True))
        self.layers  = nn.ModuleList([BiFPNLayer(d) for _ in range(self.NUM_LAYERS)])

    def forward(self, features):
        p3, p4, p5 = features
        p3 = self.proj_p3(p3)
        p4 = self.proj_p4(p4)
        p5 = self.proj_p5(p5)
        for layer in self.layers:
            p3, p4, p5 = layer(p3, p4, p5)
        return [p3, p4, p5]


class SwinYOLO_BiFPN(nn.Module):
    CH = BiFPNNeck.OUT_CH   # 256

    def __init__(self, nc=20, anchors=None):
        super().__init__()
        d = self.CH
        self.backbone = SwinBackbone()
        self.neck     = BiFPNNeck(ch=(256, 512, 1024))
        self.ca_p3    = CoordinateAttention(d, reduction=16)
        self.ca_p4    = CoordinateAttention(d, reduction=16)
        self.ca_p5    = CoordinateAttention(d, reduction=16)
        self.fs_p3    = FeatureSelector(d, reduction=16)
        self.fs_p4    = FeatureSelector(d, reduction=16)
        self.fs_p5    = FeatureSelector(d, reduction=16)
        self.detect   = Detect(nc=nc, anchors=anchors, ch=[d, d, d])
        self.detect.stride = torch.tensor([8., 16., 32.])
        self.model    = nn.ModuleList([self.backbone, self.neck, self.detect])
        self.nc       = nc

    def forward(self, x, augment=False):
        if self.detect.anchors.device != x.device:
            self.detect.anchors = self.detect.anchors.to(x.device)
        feats      = self.backbone(x)
        feats      = self.neck(feats)
        p3, p4, p5 = feats
        p3 = self.fs_p3(self.ca_p3(p3))
        p4 = self.fs_p4(self.ca_p4(p4))
        p5 = self.fs_p5(self.ca_p5(p5))
        return self.detect([p3, p4, p5])


IMG_SIZE      = 384
BATCH_SIZE    = 8
EPOCHS        = 120
LR            = 2e-4
FREEZE_EPOCHS = 5
SAVE_INTERVAL = 2
VAL_INTERVAL  = 2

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
hyp['mosaic']=0.5; hyp['mixup']=0.05; hyp['label_smoothing']=0.0   # reduced to prevent BN distribution shift
nc = int(data["nc"])

anchors = [[10,13,16,30,33,23],[30,61,62,45,59,119],[116,90,156,198,373,326]]
model   = SwinYOLO_BiFPN(nc=nc, anchors=anchors).to(DEVICE)
model.names = VOC_CLASSES

ckpt  = torch.load(str(WEIGHTS), map_location="cpu", weights_only=False)
state = ckpt["model"].float().state_dict()
if "model.24.anchors" in state:
    model.detect.anchors = state["model.24.anchors"].clone()
    print("Loaded pretrained anchors")
model.detect.anchors = model.detect.anchors.to(DEVICE)
model.hyp = hyp
print(f"SwinYOLO-BiFPN | nc={nc} | "
      f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

compute_loss = ComputeLoss(model)
optimizer    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=8,
    min_lr=1e-6)

START_EPOCH = 0; best_map50 = 0.0
ckpts = sorted(RESUME_DIR.glob("checkpoint_epoch*.pt"),
               key=lambda x: int(x.stem.split("epoch")[-1]))
if ckpts:
    c = torch.load(str(ckpts[-1]), map_location=DEVICE, weights_only=False)
    model.load_state_dict(c["model_state_dict"])
    optimizer.load_state_dict(c["optimizer_state_dict"])
    scheduler.load_state_dict(c["scheduler_state_dict"])  # safe — just counters
    START_EPOCH = c["epoch"] + 1
    best_map50  = c["best_map50"]
    print(f"Resumed from epoch {START_EPOCH} | best: {best_map50:.4f} "
          f"| lr: {optimizer.param_groups[0]['lr']:.6f}")
else:
    print("Starting fresh")

if START_EPOCH == 0:
    with open(CSV_PATH, "w", newline="") as f:
        csv.writer(f).writerow(["epoch","box_loss","obj_loss","cls_loss",
                                 "total_loss","precision","recall","map50","map5095","lr"])
else:
    if CSV_PATH.exists():
        with open(CSV_PATH) as f:
            rows = list(csv.reader(f))
        header = rows[0]
        seen = {}
        for r in rows[1:]:
            if r and r[0].isdigit():
                seen[int(r[0])] = r  # latest occurrence wins
        clean = [header] + [seen[k] for k in sorted(seen.keys())]
        with open(CSV_PATH, "w", newline="") as f:
            csv.writer(f).writerows(clean)
        print(f"CSV deduped — {len(clean)-1} unique epochs preserved")

model.train()
if START_EPOCH == 0:
    for p in model.backbone.parameters(): p.requires_grad = False
    print(f"Backbone frozen for {FREEZE_EPOCHS} epochs")
elif START_EPOCH < FREEZE_EPOCHS:
    for p in model.backbone.parameters(): p.requires_grad = False

train_loader, _ = create_dataloader(
    path=data["train"], imgsz=IMG_SIZE, batch_size=BATCH_SIZE,
    stride=32, single_cls=False, hyp=hyp, augment=True,
    cache=False, rect=False, rank=-1, workers=4)
val_loader, _ = create_dataloader(
    path=data["val"], imgsz=IMG_SIZE, batch_size=BATCH_SIZE,
    stride=32, single_cls=False, hyp=hyp, augment=False,
    cache=False, rect=True, rank=-1, workers=4)

for epoch in range(START_EPOCH, EPOCHS):
    if epoch == FREEZE_EPOCHS:
        for p in model.backbone.parameters(): p.requires_grad = True
        optimizer.param_groups[0]['lr'] = LR / 10
        print(f"Epoch {epoch+1}: Backbone unfrozen at LR={LR/10:.6f}")
    elif epoch == FREEZE_EPOCHS + 5:
        optimizer.param_groups[0]['lr'] = LR / 2
        print(f"Epoch {epoch+1}: Backbone LR stepped to {LR/2:.6f}")

    model.train()
    pbar  = tqdm(train_loader, desc=f"[BiFPN-Std] Epoch {epoch+1}/{EPOCHS}")
    mloss = torch.zeros(3, device=DEVICE)

    for imgs, targets, paths, _ in pbar:
        imgs    = imgs.to(DEVICE).float() / 255.0
        targets = targets.to(DEVICE)
        loss, loss_items = compute_loss(model(imgs), targets)
        optimizer.zero_grad()
        loss.backward()
        attn_params  = [p for n, p in model.named_parameters() if 'ca_' in n or 'fs_' in n]
        other_params = [p for n, p in model.named_parameters() if 'ca_' not in n and 'fs_' not in n]
        torch.nn.utils.clip_grad_norm_(other_params, 1.0)
        torch.nn.utils.clip_grad_norm_(attn_params,  0.1)
        optimizer.step()
        mloss = mloss * 0.9 + loss_items * 0.1
        pbar.set_postfix(box=f"{mloss[0]:.3f}", obj=f"{mloss[1]:.3f}",
                         cls=f"{mloss[2]:.3f}", total=f"{loss.item():.3f}")

    if epoch < FREEZE_EPOCHS:
        lr_scale = (epoch + 1) / FREEZE_EPOCHS
        for pg in optimizer.param_groups: pg['lr'] = LR * lr_scale

    lr = optimizer.param_groups[0]['lr']
    print(f"[BiFPN-Std] Ep{epoch+1} loss={loss.item():.4f} lr={lr:.6f}")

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
        print(f"[BiFPN-Std] mAP@0.5={mAP50:.4f} mAP@0.5:0.95={mAP5095:.4f}")

        if epoch >= FREEZE_EPOCHS:
            scheduler.step(mAP50)

        if mAP50 > best_map50:
            best_map50 = mAP50
            torch.save(model.state_dict(), str(BEST_CKPT))
            print(f"New best: {best_map50:.4f}")
        model.train(); torch.set_grad_enabled(True)

    if (epoch + 1) % SAVE_INTERVAL == 0:
        torch.save({
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_map50":           best_map50,
        }, str(RESUME_DIR / f"checkpoint_epoch{epoch+1}.pt"))

    with open(CSV_PATH, "a", newline="") as f:
        csv.writer(f).writerow([epoch+1,
                                 float(mloss[0]), float(mloss[1]), float(mloss[2]),
                                 float(loss.item()),
                                 float(P), float(R), float(mAP50), float(mAP5095),
                                 float(lr)])

print(f"\nSwinYOLO-BiFPN done | Best mAP@0.5: {best_map50:.4f}")
os.system('sudo shutdown -h now')
