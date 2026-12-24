"""Create local-only CPU adapters from the checked research snapshots."""
import argparse
from hashlib import sha256
from pathlib import Path


SOURCES={
    "aptf":("APTF/ts_models/FCN_ResNet.py","7AF7A16080747958855781ACF0791679D83268E03BF8D1E50863BC71D16B76B2"),
    "softshape":("SoftShape/models/SoftShapeModel.py","153DDE06CC5C4EDF657A7CBD5518E908A17D2C19C08829D4C2E0D08F4362CA9A"),
    "timemixer":("TimeMixer_official/models/TimeMixer.py","798B9C13F6A2C0D9ACBDFA30A52AF37121F4A558669DB73AC8B73053DB653F9D")
}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--only",choices=SOURCES)
    args=p.parse_args()
    out=Path(__file__).resolve().parent/"local_adapters"
    out.mkdir(exist_ok=True)
    for name,(path,digest) in SOURCES.items():
        if args.only and name!=args.only:
            continue
        raw=(args.root/path).read_bytes()
        if sha256(raw).hexdigest().upper()!=digest:
            raise ValueError(f"Different snapshot: {path}. Review before adapting.")
        text=raw.decode("utf-8-sig").replace("\r\n","\n")
        if name=="aptf":
            # This snapshot's FCN uses static segment pooling, not SoftDTW.
            text=text.replace("from .softdtw_cuda import SoftDTW","")
        if name=="softshape":
            text=text.replace("from timm.models.layers import trunc_normal_",
                              "from torch.nn.init import trunc_normal_")
            text=text.replace("from fastai.basics import *","Module = nn.Module")
            text=text.replace("        ks = [ks //", "        super().__init__()\n        ks = [ks //")
            text=text.replace("def __init__(self, dim=1): self.dim = dim",
                              "def __init__(self, dim=1): super().__init__(); self.dim = dim")
            text=text.replace("init_linear(conv, None, init=init, bias_std=bias_std)",
                              "nn.init.kaiming_normal_(conv.weight)")
        (out/(name+".py")).write_text(text,encoding="utf-8")


if __name__=="__main__":
    main()
