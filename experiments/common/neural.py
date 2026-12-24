"""C1 evaluation using authorized inputs and frozen validation choices."""
import json
import sys
from types import ModuleType

import numpy as np
import torch

from archived import matrix
from model.TIC_Former import TIC_Former, EventResidual, LagHead
from ticformer.comparisons import build_baseline

ORDER = [1,2,5,6,7,8,24,25,26,29,30,31,3,4,*range(9,19),27,28,32,33,34,35,19,20,21,22,23,36]


def adapters(root):
    pkg = ModuleType("local_adapters")
    pkg.__path__ = [str(root/"local_adapters")]
    sys.modules["local_adapters"] = pkg


@torch.inference_mode()
def c1(root, key, seed, shared):
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    adapters(root)
    data = root/"local_data"
    runs = root/"local_runs"
    if shared or key=="tic":
        path = runs/"c1_v21_scaled_suite"/key/seed/"all"
        with np.load(data/"v21"/"C1"/"all"/"test.npz") as z:
            x,y = torch.from_numpy(z["x"]),z["y"]
        selection = json.loads((path/"selection.json").read_text())
        scale = selection["grid"][int(np.argmax(selection["validation"]))]
        if selection["alpha"] != scale:
            raise ValueError("Inconsistent validation selection")
        net = (TIC_Former.for_protocol("C1", event_scale=scale) if key=="tic"
               else EventResidual(build_baseline(key,36), scale))
        base = net.net
    else:
        path = runs/"c1_lag"/key/seed/"all"
        def windows(split):
            raw = np.load(data/"C1"/(split+"_data")/(split+"_X.npy"))
            return torch.from_numpy(np.ascontiguousarray(np.arcsinh(raw[:,:,ORDER+[0]]), dtype=np.float32))
        net = base = LagHead(build_baseline(key,37),windows("train"))
        x = windows("test")
        y = np.load(data/"C1"/"test_data"/"test_y.npy")
    net.load_state_dict(torch.load(path/"best.pth", weights_only=True, map_location="cpu"))
    if key=="softshape":
        base.epoch = json.loads((path/"validation.json").read_text())["best_epoch"]-1
    net.eval()
    order = torch.randperm(len(x),generator=torch.Generator().manual_seed(1701))
    logits = torch.empty(len(x),8)
    for idx in order.split(128):
        logits[idx] = net(x[idx])["logits"]
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid predictions")
    alarm = logits[:,:2].softmax(1)[:,1]>=.5
    kind = logits[:,2:].argmax(1)+1
    return matrix(y,(alarm*kind).numpy(),7)
