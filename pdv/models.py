"""Neural network definitions used by the app.

* Classifier  : ImageNet-pretrained MobileNetV3-Large (timm) fine-tuned -> 38 classes.
* SegUNet     : small U-Net -> 3 classes per pixel (background, healthy leaf, lesion).
* RestoreUNet : U-Net generator that turns diseased-looking pixels into healthy tissue (residual).
* PatchDisc   : PatchGAN discriminator used only while training the generator.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .classes import NUM_CLASSES


class DiseaseNet(nn.Module):
    """ImageNet-pretrained MobileNetV3-Large (timm) with a new 38-way head.

    Input is our usual [-1, 1] tensor; ImageNet mean/std normalisation happens inside.
    Pretrained features are what make the model survive real field photos: they already know
    textures, edges and plant-like shapes, so a few epochs of fine-tuning are enough.
    """

    def __init__(self, num_classes=NUM_CLASSES, pretrained_path=None):
        super().__init__()
        import timm
        self.net = timm.create_model("mobilenetv3_large_100", pretrained=False, drop_rate=0.2)
        if pretrained_path:
            self.net.load_state_dict(torch.load(pretrained_path, map_location="cpu"))
        self.net.reset_classifier(num_classes)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net(((x + 1) / 2 - self.mean) / self.std)


def build_classifier(num_classes: int = NUM_CLASSES, pretrained_path=None) -> nn.Module:
    return DiseaseNet(num_classes, pretrained_path)


def _block(cin, cout, norm=True):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(cout))
    layers += [nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, padding=1, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """Plain U-Net: 4 down-sampling stages, skip connections, bilinear up-sampling."""

    def __init__(self, in_ch, out_ch, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.enc = nn.ModuleList([_block(in_ch, c[0])] + [_block(c[i], c[i + 1]) for i in range(4)])
        self.dec = nn.ModuleList([_block(c[i + 1] + c[i], c[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(c[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for dec in self.dec:
            s = skips.pop()
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = dec(torch.cat([x, s], 1))
        return self.head(x)


class SegUNet(UNet):
    """RGB -> logits for {0: background, 1: healthy leaf, 2: lesion}."""

    def __init__(self, base=16):
        super().__init__(3, 3, base)


class RestoreUNet(UNet):
    """(possibly diseased RGB, mask of suspect pixels) -> healthy RGB, values in [-1, 1].

    Residual design: out = image + correction. The network only has to *change* what is wrong,
    so the leaf's veins and micro-texture survive underneath a thin coating such as mildew.
    Only pixels inside the mask are replaced; everything else is returned untouched.
    """

    def __init__(self, base=24):
        super().__init__(4, 3, base)

    def forward(self, img, mask):
        g = super().forward(torch.cat([img, mask], 1))
        pred = (img + g).clamp(-1, 1)
        return pred, pred * mask + img * (1 - mask)


class PatchDisc(nn.Module):
    """70x70-style PatchGAN (shallower for 128 px input)."""

    def __init__(self, in_ch=4, base=32):
        super().__init__()
        def d(ci, co, s, norm=True):
            l = [nn.Conv2d(ci, co, 4, s, 1)]
            if norm:
                l.append(nn.InstanceNorm2d(co))
            l.append(nn.LeakyReLU(0.2, inplace=True))
            return l
        self.net = nn.Sequential(*d(in_ch, base, 2, False), *d(base, base * 2, 2),
                                 *d(base * 2, base * 4, 2), *d(base * 4, base * 8, 1),
                                 nn.Conv2d(base * 8, 1, 4, 1, 1))

    def forward(self, img, mask):
        return self.net(torch.cat([img, mask], 1))
