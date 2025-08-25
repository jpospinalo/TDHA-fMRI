import math
import torch
import torch.nn as nn

def _divisor_leq_k(c, k=8):
    # mayor divisor de c no mayor que k (≥1)
    for g in range(min(k, c), 0, -1):
        if c % g == 0:
            return g
    return 1

class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, dropout_p=0.1, use_pool=True, use_stride=False, gn_max_groups=8):
        super().__init__()
        # Si use_stride=True, reducimos con stride=2 en la conv; si no, reducimos con MaxPool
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
    Pensado para entradas (B, C, 18, 18), donde C = # de canales estadísticos (tu ablación).
    - `reduce_mode`: "pool" (MaxPool2d) o "stride" (conv stride=2).
    - `gn_max_groups`: tope de grupos de GroupNorm (se ajusta al divisor de c_out).
    """
    def __init__(self,
                 in_channels=1,
                 chans=(32, 64, 128),
                 out_chan=256,
                 num_classes=2,
                 dropout_p=0.1,
                 reduce_mode="pool",      # "pool" o "stride"
                 gn_max_groups=8):
        super().__init__()

        assert reduce_mode in ("pool", "stride")
        use_pool   = (reduce_mode == "pool")
        use_stride = (reduce_mode == "stride")

        # Chequeo suave: con 18x18, cuántas reducciones puedo aplicar
        # Cada reducción por 2 (ya sea pool o stride)
        max_reductions = int(math.floor(math.log2(18)))  # 18 -> como mínimo 5 daría <=0 (no válido), pero guardamos margen
        if len(chans) > 4:
            # 18/(2^4)=1.125 ~ 1 (todavía válido); con 5 bloques puede colapsar a 0.
            # Aviso preventivo (no detiene, pero te alerta).
            print(f"[WARN] Con 18x18 y {len(chans)} bloques podrías colapsar el mapa espacial. Vigila tamaños intermedios.")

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

        # Proyección final
        self.head = nn.Sequential(
            nn.Conv2d(c_in, out_chan, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_divisor_leq_k(out_chan, gn_max_groups), out_chan),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_p),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_chan, num_classes)
        )

    def forward(self, x):  # x: (B, C, H, W) típicamente H=W=18
        x = self.backbone(x)
        x = self.head(x)
        return x
