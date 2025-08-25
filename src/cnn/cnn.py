import math
import torch
import torch.nn as nn

# --------- helper: weight decay selectivo (norm/bias sin decay) ----------
def add_weight_decay_named(model, weight_decay=1e-4, skip_norm=True):
    """
    Devuelve param groups para AdamW:
      - decay: pesos de capas 'grandes' (conv/linear)
      - no_decay: norm (BN/GN), biases y parámetros 1D
    """
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_norm = ('norm' in name) or ('bn' in name) or ('gn' in name)
        if (skip_norm and is_norm) or p.ndim == 1:
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

# --------- utils ---------
def _divisor_leq_k(c, k=8):
    for g in range(min(k, c), 0, -1):
        if c % g == 0:
            return g
    return 1

class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, dropout_p=0.1, use_pool=True, use_stride=False, gn_max_groups=8):
        super().__init__()
        stride = 2 if use_stride else 1
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, stride=stride, bias=False)
        g = _divisor_leq_k(c_out, gn_max_groups)
        self.norm = nn.GroupNorm(g, c_out)
        self.act  = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout_p)
        self.pool = nn.MaxPool2d(2) if (use_pool and not use_stride) else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.pool(x)
        return x

class FCN2DCNN_GN(nn.Module):
    """
    Entradas (B, C, 18, 18).
    - reduce_mode: "pool" (MaxPool2d) o "stride" (conv con stride=2)
    """
    def __init__(self,
                 in_channels=1,
                 chans=(32, 64, 128),
                 out_chan=96,
                 num_classes=2,
                 dropout_p=0.0,
                 reduce_mode="pool",      # "pool" | "stride"
                 gn_max_groups=8):
        super().__init__()

        assert reduce_mode in ("pool", "stride")
        use_pool   = (reduce_mode == "pool")
        use_stride = (reduce_mode == "stride")

        if len(chans) > 4:
            print(f"[WARN] Con 18x18 y {len(chans)} bloques podrías colapsar el mapa espacial.")

        blocks = []
        c_in = in_channels
        for c_out in chans:
            blocks.append(
                ConvBlock(c_in, c_out, dropout_p=dropout_p,
                          use_pool=use_pool, use_stride=use_stride,
                          gn_max_groups=gn_max_groups)
            )
            c_in = c_out
        self.backbone = nn.Sequential(*blocks)

        self.head = nn.Sequential(
            nn.Conv2d(c_in, out_chan, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_divisor_leq_k(out_chan, gn_max_groups), out_chan),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_p),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_chan, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.GroupNorm):
                if m.weight is not None:
                    nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # opción conveniente para crear param groups desde fuera
    def get_param_groups(self, weight_decay=1e-4, skip_norm=True):
        return add_weight_decay_named(self, weight_decay=weight_decay, skip_norm=skip_norm)

    def forward(self, x):  # x: (B, C, 18, 18)
        x = self.backbone(x)
        x = self.head(x)
        return x
