"""Matched C1/C2 baseline experiments; paper results are not inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
import numpy as np
import torch
from self_experiment import (build, set_seed, metrics, losses, calibrate, write, load_part,
                             StrengthenedSupConLoss, minimax_kl_loss)
from types import SimpleNamespace
from ticformer.structural import StructuralTIC, VARIANTS, cross_load_only
from ticformer.comparisons import DG, Transformer
from self_experiment import PHY, MAC, APP

METHODS = ("softshape","aptf","aptf_cdann","timesnet","itransformer","timemixer",
           "transformer","cdann","vrex","coral","groupdro","seed","dlinear")
LOADS = ("bg2M","bg10M","bg20M","bg35M")


def read(a,fold,part):
    if getattr(a, "validation_only", False) and part not in ("train", "val"):
        raise ValueError("Validation pilot cannot load test windows")
    window_time = getattr(a, "window_time", False)
    if a.input in ("c1", "c1-37"):
        if fold!="all":
            raise ValueError("C1 requires the full-domain chronological split")
        return load_part(a.data,part,None,include_time=a.input=="c1-37",window_time=window_time,
                         fluctuation=getattr(a,"fluctuation",False),signal=getattr(a,"signal",None))
    if a.input in ("kpi","kpi37"):
        return load_part(a.data/("fold_"+fold),part,LOADS.index(fold),include_time=a.input=="kpi37",
                         window_time=window_time,signal=getattr(a,"signal",None))
    path = a.data/fold
    meta = json.loads((path/"metadata.json").read_text())
    if (meta.get("recipe")=="events-v21")!=a.input.startswith("events-"):
        raise ValueError("Wrong event cache")
    if meta["held"]!=fold or meta["sources"]!=[k for k in LOADS if k!=fold]:
        raise ValueError("Mismatched split")
    with np.load(path/(part+".npz"),allow_pickle=False) as z:
        x,y,d = z["x"],z["y"],z["d"]
    expect = set(range(4)) if fold=="all" else {LOADS.index(fold)}
    if fold!="all" and part!="test":
        expect = set(range(4))-expect
    if (set(d)!=expect or set(y)!=set(range(7)) or x.shape!=(len(y),10,36)
            or len(d)!=len(y) or not np.isfinite(x).all()):
        raise ValueError("Invalid features")
    return torch.from_numpy(x),torch.LongTensor(y),torch.LongTensor(d)


@torch.inference_mode()
def predict(net,x,batch,*,offset=None,components=None):
    net.eval()
    # The archived TimesNet pools spectral amplitudes across each batch.
    # Fix an input-independent permutation rather than batching adjacent labels.
    order = torch.randperm(len(x),generator=torch.Generator().manual_seed(1701))
    z = torch.empty(len(x),8)
    for idx in order.split(batch):
        z[idx] = net(x[idx])["logits"]
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite outputs")
    if offset is not None:
        if offset.shape!=z.shape or not torch.isfinite(offset).all():
            raise ValueError("Expected aligned finite offsets")
        if components is not None:
            components.update(neural=z.numpy(),prior=offset.numpy())
        z = z+offset
    return z[:,:2].softmax(1)[:,1].numpy(),z[:,2:].argmax(1).numpy()+1


def config(a,method,seed,fold):
    settings = dict(method=method,seed=seed,held=fold,epochs=a.epochs,step=a.step,
                batch=a.batch,clean_weight=a.clean_weight,patience=a.patience,
                lr=a.lr,threads=a.threads,torch=str(torch.__version__),
                data=str(a.data.resolve()),recipe=a.input)
    if a.tic_variant!="legacy":
        settings["tic_variant"] = a.tic_variant
    if getattr(a,"variable_encoder",None):
        settings["variable_encoder"] = a.variable_encoder
    if getattr(a,"classwise",False):
        if (a.input!="c1-37" or method!="tic" or fold!="all" or
                settings.get("variable_encoder")!="ordered_v1"):
            raise ValueError("Expected the C1 ordered reference")
        settings["classwise"]=True
    if getattr(a, "scale_events", False):
        settings["scale_events"] = True
    if getattr(a, "matched", False):
        settings.update(transformer_width=64, transformer_ff=136, structural_width=72)
    if getattr(a, "window_time", False):
        settings["time_origin"] = "window_seconds"
    if getattr(a,"fluctuation",False):
        settings["transform"]="window_family_rms_v1"
    if getattr(a,"intervals",False):
        settings["intervals"]=True
    if getattr(a,"unit_mask",False):
        if a.input!="kpi37" or a.clean_weight!=1. or a.tic_variant!="legacy":
            raise ValueError("Unit mask requires C2 RAW37 and unweighted alarm CE")
        settings["transform"]="unit_hide_v1"
    if getattr(a,"signal",None):
        c1_radio = (a.input=="c1-37" and a.signal=="radio" and a.clean_weight==6**.5
                    and getattr(a,"window_time",False) and fold=="all")
        if (not (c1_radio or (a.input=="kpi37" and not getattr(a,"window_time",False)))
                or a.tic_variant!="legacy" or
                (a.signal,a.clean_weight) not in (("support",1.),("support",6**.5),("radio",6**.5))
                or any(getattr(a,k,False) for k in ("unit_mask","stage_aware","strict_pairs",
                       "fluctuation","intervals","scale_events","variable_encoder"))):
            raise ValueError("Invalid signal comparison recipe")
        settings["transform"]=("unit_" if a.clean_weight==1. else "root_")+a.signal+"_v1"
    if getattr(a, "stage_aware", False):
        settings.update(stage_aware=True, structural_width=72)
    if getattr(a,"strict_pairs",False):
        settings.update(strict_pairs=True)
        if method.startswith("struct_"):
            settings.update(structural_width=72)
    return settings


def train(net,a,fold,method,out,*,source_pair=None,augment=None,prototypes=False,spectrum=False,
          offsets=None,alarm_aux=None,source_weight=None):
    if alarm_aux is not None and (method!="tic" or source_pair is None or offsets is not None):
        raise ValueError("Alarm auxiliary requires direct TIC source data")
    if (prototypes or spectrum) and (method != "struct_full" or source_pair is None or
                                    (prototypes and spectrum)):
        raise ValueError("Use one auxiliary objective in the structural source pilot")
    if source_pair is None:
        source_pair = read(a,fold,"train"), read(a,fold,"val")
    (x,y,d), (xv,yv,_) = source_pair
    if source_weight is not None:
        if (source_weight.shape!=y.shape or source_weight.requires_grad or
                not torch.isfinite(source_weight).all() or (source_weight<=0).any()):
            raise ValueError("Expected positive fixed per-window source weights")
    if offsets is not None:
        if (len(offsets)!=2 or any(v.shape!=(n,8) or not torch.isfinite(v).all() or v.requires_grad
                                    for v,n in zip(offsets,(len(x),len(xv))))):
            raise ValueError("Training offsets must be fixed and aligned")
    if getattr(a,"fused_alignment",False):
        if method!="struct_full" or len(d.unique())<2:
            raise ValueError("Alignment requires the full multi-load classifier")
        from ticformer.conditional_alignment import alignment
    coverage = []
    episodes = []
    rankings = []
    gradients = []
    if getattr(a,"head_agreement",False):
        if method!="struct_full" or not isinstance(net,StructuralTIC) or len(d.unique())!=2:
            raise ValueError("Head agreement requires a two-source structural model")
        from ticformer.head_agreement import agreement
    if getattr(a,"alarm_order",False):
        if method!="struct_full" or len(d.unique())<2:
            raise ValueError("Alarm ranking needs the full multi-load encoder")
        from ticformer.alarm_order import loss as order_loss
    if getattr(a,"episode",False):
        if method!="struct_full" or len(d.unique())<2 or getattr(a,"classwise",False):
            raise ValueError("Episodes require the full multi-load classifier")
        from ticformer.episode import episode
    if getattr(a,"classwise",False):
        from ticformer.class_domains import pairs
        head = net.domain_head if method=="tic" else net.domain
        if head.active.tolist()!=[i in d.unique().tolist() for i in range(4)]:
            raise ValueError("Domain mask differs from training support")
    if getattr(a,"intervals",False):
        from ticformer.interval_tokens import fit_tokens
        fit_tokens(net,x)
    opt = torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.0002)
    best,epoch,history = -1,0,[]
    if method=="tic":
        contrast = (cross_load_only if getattr(a,"strict_pairs",False) else
                    StrengthenedSupConLoss(temperature=.07,ignore_index=-1,beta=3))
    for ep in range(a.epochs):
        net.train()
        if method == "softshape":
            (net.net if a.input.startswith("events-") else net).epoch = ep
        if method=="tic":
            net.set_grl(ep>=3,.1*min(ep/10,1))
        ids = torch.arange(ep%a.step,len(x),a.step)
        ids = ids[torch.randperm(len(ids))]
        for ix in ids.split(a.batch):
            if getattr(a,"classwise",False):
                coverage.append(pairs(y[ix],d[ix]))
            opt.zero_grad(set_to_none=True)
            conditional = method=="tic" and a.tic_variant in ("conditional","both")
            batch_x = x[ix] if augment is None else augment(x[ix])
            res = net(batch_x,y[ix]) if conditional else net(batch_x)
            if offsets is not None:
                res["logits"] = res["logits"]+offsets[0][ix]
            ce = losses(res["logits"],y[ix],a.clean_weight)
            if source_weight is not None:
                ce = ce * source_weight[ix]
            if isinstance(net, StructuralTIC):
                loss = net.objective(res, ce, d[ix], y[ix], ep)
                if getattr(a,"head_agreement",False):
                    aux,cosines = agreement(res["features"],res["logits"],y[ix],d[ix])
                    loss = loss + .1*aux
                    gradients.append([ep+1,len(ix),*cosines,float(aux.detach())])
                if getattr(a,"alarm_order",False):
                    aux,cells,n = order_loss(res["logits"],y[ix],d[ix])
                    loss = loss + .5*aux
                    rankings.append([ep+1,len(ix),int((y[ix]==0).sum()),cells,n,float(aux.detach())])
                if getattr(a,"episode",False):
                    aux,valid = episode(res["features"],y[ix],d[ix])
                    loss = loss + .25*aux
                    episodes.append([ep+1,len(ix),len(d[ix].unique()),*valid,float(aux.detach())])
                if getattr(a,"fused_alignment",False):
                    loss = loss + alignment(res["features"],y[ix],d[ix])
                if prototypes:
                    from ticformer.cross_load import prototype_loss
                    loss = loss + .1 * prototype_loss(res["features"],y[ix],d[ix])
                if spectrum:
                    from ticformer.spectral_groups import spectral_loss
                    loss = loss + .1 * spectral_loss(res["logits"],y[ix])
            elif method=="tic":
                # Same auxiliary objectives and warm-up as self_experiment.fit.
                loss = ce.mean()+.05*contrast(res["proj_feat"],y[ix],d[ix])+res["loss_gate"]
                if ep>=3:
                    loss = loss+torch.nn.functional.cross_entropy(res["logits_bg"],d[ix])
                if getattr(a,"ordered_prior",False):
                    from ticformer.ordered_prior import association
                    loss = loss+.1*association(res)
                elif ep>=5:
                    loss = loss+.2*ep/a.epochs*torch.stack([
                        minimax_kl_loss(p,s.detach()).mean()
                        for p,s in zip(res["prior"],res["series"])]).mean()
            else:
                loss = net.objective(res,ce,d[ix],y[ix])
            if alarm_aux is not None:
                loss = loss + alarm_aux(net,batch_x,y[ix],a.clean_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
        sched.step()
        prob,kind = predict(net,xv,a.batch,offset=None if offsets is None else offsets[1])
        row = metrics(yv.numpy(),prob,kind)
        history.append(row)
        if row["e2e_mf1"]>best:
            best = row["e2e_mf1"]
            epoch = ep+1
            torch.save(net.state_dict(),out/"best.pth")
            if method=="transformer":
                threshold = calibrate(yv.numpy(),prob)
        elif ep+1-epoch>=a.patience:
            break
        write(out/"progress.json",dict(epoch=ep+1,best_epoch=epoch,best=best))
    val = dict(best_epoch=epoch,history=history)
    if gradients:
        write(out/"gradients.json",gradients)
    if rankings:
        write(out/"rankings.json",rankings)
    if episodes:
        write(out/"episodes.json",episodes)
    if coverage:
        write(out/"coverage.json",coverage)
    if method=="transformer":
        val["source_cut"] = threshold
    write(out/"validation.json",val)
    return best


def make_network(a, method, cfg):
    if cfg.get("classwise"):
        from ticformer.class_domains import ClassDomains
        if cfg.get("variable_encoder")!="ordered_v1":
            raise ValueError("Expected ordered C1 streams")
        net = make_network(a,method,dict(cfg,classwise=False))
        net.domain_head = ClassDomains(net.domain_head,range(4))
        return net
    if cfg.get("variable_encoder"):
        if a.input not in ("c1-37","kpi37") or a.tic_variant!="both" or method!="tic" or cfg.get("intervals"):
            raise ValueError("Ordered stream requires the conditional, tail-complete 37-KPI model")
        from ticformer.ordered_stream import attach
        return attach(make_network(a,method,dict(cfg,variable_encoder=None)),cfg["variable_encoder"])
    if cfg.get("intervals"):
        from ticformer.interval_tokens import attach
        if a.input not in ("c1-37","kpi37") or method not in ("tic","struct_full"):
            raise ValueError("Interval control requires the full 37-input TIC")
        return attach(make_network(a,method,dict(cfg,intervals=False)))
    extra = a.input in ("c1-37", "kpi37")
    groups = (len(PHY), len(MAC), len(APP) + int(extra))
    if method.startswith("struct_"):
        return StructuralTIC(method[len("struct_"):], groups, width=cfg.get("structural_width", 32),
                             stage_aware=cfg.get("stage_aware", False),
                             strict_pairs=cfg.get("strict_pairs",False))
    if method in DG and "transformer_width" in cfg:
        return Transformer(method, sum(groups), width=cfg["transformer_width"], ff=cfg["transformer_ff"])
    return build(SimpleNamespace(method=method,device="cpu",tic_variant=a.tic_variant,
                                 include_time=extra))


def check_mask_selection(net,a,fold,method,val):
    from audit_source_transfer import verify_selection
    verify_selection(val,a.epochs,a.patience)
    x,y,_ = read(a,fold,"val")
    prob,kind = predict(net,x,a.batch)
    scores = metrics(y.numpy(),prob,kind)
    saved = val["history"][val["best_epoch"]-1]
    for key,value in scores.items():
        np.testing.assert_allclose(value,saved[key],rtol=0,atol=1e-9,equal_nan=False)
    if method=="transformer":
        cut = calibrate(y.numpy(),prob)
        np.testing.assert_allclose(cut,val["source_cut"],rtol=0,atol=1e-6,equal_nan=False)
        np.testing.assert_array_equal(prob>=cut,prob>=val["source_cut"])


def task(a,method,seed,fold):
    torch.set_num_threads(a.threads)
    set_seed(seed)
    start = time.monotonic()
    out = a.runs/method/str(seed)/fold
    cfg = config(a,method,seed,fold)
    if out.exists():
        if json.loads((out/"config.json").read_text())!=cfg:
            raise RuntimeError("Config mismatch; use a fresh output directory")
        if (out/"metrics.json").exists() and not a.replay:
            return "skip "+str(out)
    else:
        if a.replay:
            raise FileNotFoundError(out)
        out.mkdir(parents=True)
        write(out/"config.json",cfg)
    net = make_network(a, method, cfg)
    if a.input.startswith("events-"):
        from ticformer.event_prior import EventResidual
        net = EventResidual(net)
    if not (out/"validation.json").exists():
        if a.replay:
            raise RuntimeError("Incomplete training")
        augment = None
        if getattr(a,"unit_mask",False) or getattr(a,"signal",None):
            from ticformer.layer_noise import layer_mask
            augment = layer_mask((len(PHY),len(MAC),len(APP)),seed)
        train(net,a,fold,method,out,augment=augment)
    val = json.loads((out/"validation.json").read_text())
    if getattr(a, "validation_only", False):
        score = val["history"][val["best_epoch"]-1]["e2e_mf1"]
        return f"{method} {seed} {fold} val_e2e={score:.5f} {time.monotonic()-start:.1f}s"
    if method == "softshape":
        (net.net if a.input.startswith("events-") else net).epoch = val["best_epoch"] - 1
    net.load_state_dict(torch.load(out/"best.pth",map_location="cpu",weights_only=True))
    if a.replay and (getattr(a,"unit_mask",False) or getattr(a,"signal",None)):
        check_mask_selection(net,a,fold,method,val)
    if cfg.get("intervals"):
        from ticformer.interval_tokens import verify_cuts
        verify_cuts(net,read(a,fold,"train")[0])
    if getattr(a, "scale_events", False):
        from tic_former_c1_c2_calibrate import parts, select, GRID, predict as from_logits
        xv, yv, _ = read(a, fold, "val")
        prior, residual = parts(net, xv, a.batch)
        alpha, validation = select(yv.numpy(), prior, residual)
        selection = dict(alpha=alpha, grid=list(GRID), validation=validation)
        if method == "transformer":
            val["source_cut"] = calibrate(yv.numpy(), from_logits(prior + alpha * residual)[0])
            selection["source_cut"] = val["source_cut"]
        if a.replay:
            if json.loads((out/"selection.json").read_text()) != selection:
                raise ValueError("Validation selection mismatch")
        else:
            write(out/"selection.json", selection)
    x,y,d = read(a,fold,"test")
    if getattr(a, "scale_events", False):
        prior, residual = parts(net, x, a.batch)
        prob, kind = from_logits(prior + alpha * residual)
    else:
        prob,kind = predict(net,x,a.batch)
    scores = {method:metrics(y.numpy(),prob,kind)}
    if method=="transformer":
        scores["calibrated"] = metrics(y.numpy(),prob,kind,val["source_cut"])
    arrays = dict(y=y.numpy(),domain=d.numpy(),alarm_prob=prob,type_pred=kind)
    if a.replay:
        with np.load(out/"predictions.npz") as old:
            for k,v in arrays.items():
                np.testing.assert_allclose(v,old[k],rtol=0,atol=1e-6)
            for cut in ([.5,val["source_cut"]] if method=="transformer" else [.5]):
                np.testing.assert_array_equal(prob>=cut,old["alarm_prob"]>=cut)
    else:
        np.savez_compressed(out/"predictions.npz",**arrays)
        write(out/"metrics.json",scores)
    return "%s %d %s ep=%d e2e=%.5f %.1fs"%(method,seed,fold,val["best_epoch"],
        scores[method]["e2e_mf1"],time.monotonic()-start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",choices=("fisher-v18","kpi","kpi37","c1","c1-37","events-c1","events-c2"),default="fisher-v18")
    p.add_argument("--data",type=Path)
    p.add_argument("--runs",type=Path)
    p.add_argument("--tic-variant",choices=("legacy","tail","conditional","both"),default="legacy")
    p.add_argument("--methods",nargs="+",choices=(*METHODS,"tic"))
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--epochs",type=int,default=18)
    p.add_argument("--patience",type=int,default=6)
    p.add_argument("--step",type=int)
    p.add_argument("--clean-weight",type=float)
    p.add_argument("--lr",type=float,default=.002)
    p.add_argument("--replay",action="store_true")
    p.add_argument("--window-time", action="store_true", help="Use elapsed seconds within each 37-feature window")
    p.add_argument("--fluctuation",action="store_true",help="Window family deviations instead of five 2*SD channels")
    p.add_argument("--intervals",action="store_true",help="Add source-fitted interval embeddings to C1 TIC")
    p.add_argument("--strict-pairs",action="store_true",
                   help="Exclude same-label same-load pairs in the joint contrastive loss")
    p.add_argument("--stage-aware", action="store_true",
                   help="Separate alarm and type objectives for 37-input structural controls")
    p.add_argument("--validation-only", action="store_true", help="Run training and selection without loading test data")
    p.add_argument("--matched", action="store_true",
                   help="Run the parameter-matched Transformer controls and C2 component tests on 37 inputs")
    p.add_argument("--ablations", nargs="+", choices=("all", *VARIANTS),
                   help="C2 KPI-only structural controls; add --methods for matched baselines")
    p.add_argument("--plan", action="store_true", help="List tasks without reading data or fitting")
    p.add_argument("--scale-events", action="store_true",
                   help="Apply V21 validation-only residual calibration to every C1 method")
    p.add_argument("--all-baselines", action="store_true",
                   help="Include 13 baseline fits plus the Transformer threshold control")
    a = p.parse_args()
    if a.intervals and (a.input!="c1-37" or a.runs is None or not a.window_time or
                        a.methods!=["tic"] or a.strict_pairs or a.fluctuation or
                        a.tic_variant!="legacy" or a.ablations or a.all_baselines):
        p.error("Use --intervals with --input c1-37 --methods tic --window-time and separate --runs")
    if a.fluctuation and (a.input!="c1-37" or a.runs is None or not a.window_time or
                          a.strict_pairs or a.tic_variant!="legacy" or a.ablations):
        p.error("Use --fluctuation with --input c1-37 --window-time and a separate --runs directory")
    if a.strict_pairs:
        c1 = a.input=="c1-37" and a.methods==["tic"] and not a.ablations
        c2 = a.input=="kpi37" and a.ablations and not a.methods
        if (not (c1 or c2) or a.runs is None or a.all_baselines or a.matched
                or a.stage_aware or a.tic_variant!="legacy"):
            p.error("--strict-pairs needs a separate --runs with C1 tic or C2 structural variants")
    if a.stage_aware and (a.input != "kpi37" or not a.ablations or a.methods or a.all_baselines
                          or a.matched or a.runs is None or a.window_time):
        p.error("--stage-aware requires --input kpi37 --ablations ... and an isolated --runs directory")
    if a.window_time and (a.input not in ("kpi37","c1-37") or a.runs is None):
        p.error("Use --window-time with c1-37 or kpi37 and a separate --runs directory")
    if a.validation_only and (a.replay or a.scale_events):
        p.error("--validation-only cannot be combined with replay or event calibration")
    if a.scale_events:
        if a.input != "events-c1":
            p.error("Residual scale comparison requires --input events-c1")
        a.runs = a.runs or Path("local_runs/c1_v21_scaled_suite")
    if a.matched:
        if (a.input not in ("kpi37", "c1-37") or a.tic_variant != "legacy"
                or a.methods or a.ablations or a.all_baselines):
            p.error("--matched requires c1-37 or kpi37 with the default method list")
        a.runs = a.runs or Path("local_runs") / ("matched_" + a.input)
        a.methods = list(DG)
        if a.input == "kpi37":
            a.methods = ["struct_full", *DG, *("struct_" + k for k in VARIANTS if k != "full")]
    if a.all_baselines:
        if a.methods:
            p.error("Choose either --methods or --all-baselines")
        a.methods = list(METHODS) if a.ablations else ["tic", *METHODS]
    if a.ablations:
        if (a.input != "kpi" and not (a.stage_aware or a.strict_pairs)) or a.tic_variant != "legacy" or "tic" in (a.methods or ()):
            p.error("Use --input kpi and structural full instead of the legacy tic model")
        if "all" in a.ablations and len(a.ablations) > 1:
            p.error("Use all alone")
        variants = VARIANTS if a.ablations == ["all"] else a.ablations
        a.methods = [*(a.methods or []), *("struct_" + name for name in variants)]
        a.runs = a.runs or Path("local_runs/c2_structural")
    if a.input=="kpi37":
        if a.tic_variant!="legacy":
            p.error("kpi37 currently supports the default TIC backbone only")
        a.data = a.data or Path("local_data/C2")
        a.runs = a.runs or Path("local_runs/c2_v24_time37")
        a.methods = a.methods or ("tic",*METHODS)
    if a.input.startswith("events-"):
        protocol = a.input.split("-")[1]
        a.data = a.data or Path("local_data/v21")/protocol.upper()
        a.runs = a.runs or Path("local_runs")/(protocol+"_v21")
        a.methods = a.methods or ["tic","timesnet" if protocol=="c1" else "coral"]
    elif a.tic_variant!="legacy":
        if a.runs is None or a.methods not in (None,["tic"]):
            p.error("A TIC variant needs a separate --runs directory and only --methods tic")
        a.methods=["tic"]
    full = a.input in ("c1","c1-37","events-c1")
    folds = ("all",) if full else LOADS
    if a.step is None:
        a.step = 3 if full else 10
    if a.clean_weight is None:
        a.clean_weight = 1. if full else 4.
    if a.input=="c1-37":
        a.data = a.data or Path("local_data/C1")
        a.runs = a.runs or Path("local_runs/c1_time37")
        a.methods = a.methods or ("tic", *METHODS)
    if a.input=="c1":
        a.data = a.data or Path("local_data/C1")
        a.runs = a.runs or Path("local_runs/c1_v20")
    if a.data is None:
        a.data = Path("local_data/C2" if a.input=="kpi" else "local_data/c2_baselines_v18")
    if a.runs is None:
        a.runs = Path("local_runs/c2_kpi_v19" if a.input=="kpi" else "local_runs/c2_baselines_v18")
    if a.methods is None:
        a.methods = ("tic",*METHODS) if a.input in ("c1","kpi") else METHODS
    if len(set(a.seeds))!=len(a.seeds) or len(set(a.methods))!=len(a.methods):
        p.error("Repeated seed or method")
    if a.plan:
        print(f"{a.input}: {len(a.seeds)*len(folds)*len(a.methods)} fits; output={a.runs}")
        for name in a.methods:
            print(name, VARIANTS.get(name[len('struct_'):], '') if name.startswith('struct_') else '')
        if "transformer" in a.methods:
            print("calibrated: shared transformer checkpoint, source validation cutoff")
        return
    failed = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = {pool.submit(task,a,m,s,f):(m,s,f)
                for s in a.seeds for f in folds for m in a.methods}
        for job in as_completed(jobs):
            try:
                print(job.result(),flush=True)
            except Exception as exc:
                print(jobs[job],repr(exc),flush=True)
                failed.append(jobs[job])
    if failed:
        raise RuntimeError("Failed jobs: "+str(failed))


if __name__=="__main__":
    main()
