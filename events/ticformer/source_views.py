"""Source-transfer experiment identities and window-local KPI observation rules."""
import numpy as np


VIEWS = [dict(dynamics=True), dict(jitter=True), dict(observed=True),
         dict(observed=True,jitter=True), dict(prototypes=True),
         dict(nonlinear=True), dict(scopes=True), dict(spectrum=True), dict(ranks=True),
         dict(strict=True),dict(subspace=True),dict(fluctuation=True),dict(intervals=True),
         dict(intervals=True,jitter=True), dict(affine=True), dict(events=True),
         dict(context=True),dict(pooling=True),dict(transport=True),
         dict(layerhide=True),dict(layershift=True),dict(layerboth=True),
         dict(rootweight=True),dict(roothide=True),
         dict(unitweight=True),dict(unithide=True)]


def add_views(parser):
    group = parser.add_mutually_exclusive_group()
    from ticformer.window_evidence import MODES
    group.add_argument("--evidence",choices=MODES)
    group.add_argument("--root-evidence",choices=("radio","support"))
    for view in VIEWS:
        if len(view)==1:
            key = next(iter(view))
            (parser if key in ("observed","intervals") else group).add_argument("--"+key,action="store_true")


def view_options(args):
    flags = {key: True for view in VIEWS for key in view if getattr(args,key)}
    if args.evidence:
        flags.update(evidence=args.evidence,unithide=True)
    if args.root_evidence:
        flags.update(evidence=args.root_evidence,roothide=True)
    return flags


def identity(dynamics=False, jitter=False, observed=False, prototypes=False, nonlinear=False,
             scopes=False, spectrum=False, ranks=False, strict=False, subspace=False,
             fluctuation=False,intervals=False,affine=False,events=False,context=False,pooling=False,
             transport=False,layerhide=False,layershift=False,layerboth=False,
             rootweight=False,roothide=False,unitweight=False,unithide=False,evidence=None,
             phase=False,classwise=False,alignment=False,episode=False,app_lag=False,alarm_order=False,
             head_agreement=False,level_exchange=False,kpi_prior=False):
    if kpi_prior and not (roothide and evidence=="radio" and not any((
            phase,classwise,alignment,episode,app_lag,alarm_order,head_agreement,level_exchange))):
        raise ValueError("KPI prior requires an isolated root_radio reference")
    if kpi_prior is not False and kpi_prior is not True and kpi_prior!="scaled":
        raise ValueError("Unknown Fisher input recovery")
    if level_exchange and not (roothide and evidence=="radio" and
                               not any((phase,classwise,alignment,episode,app_lag,alarm_order,head_agreement))):
        raise ValueError("Level exchange requires an isolated root_radio reference")
    if head_agreement and not (roothide and evidence=="radio" and
                               not any((phase,classwise,alignment,episode,app_lag,alarm_order))):
        raise ValueError("Head agreement requires an isolated root_radio reference")
    if alarm_order and not (roothide and evidence=="radio" and
                            not any((phase,classwise,alignment,episode,app_lag))):
        raise ValueError("Alarm ordering requires an isolated root_radio reference")
    if app_lag and not (roothide and evidence=="radio" and not any((phase,classwise,alignment,episode))):
        raise ValueError("App lag requires an isolated root_radio reference")
    if episode and not (roothide and evidence=="radio" and not any((phase,classwise,alignment))):
        raise ValueError("Episodes require an isolated root_radio reference")
    if alignment and not (roothide and evidence=="radio" and not phase and not classwise):
        raise ValueError("Fused alignment requires the root_radio reference")
    if classwise and not (roothide and evidence=="radio" and not phase):
        raise ValueError("Classwise comparison requires the root_radio reference")
    if phase and not (roothide and evidence=="radio"):
        raise ValueError("Phase comparison requires the root_radio reference")
    if evidence=="residual" and not roothide:
        raise ValueError("Residual signal requires the root mask")
    if evidence is not None and not (unithide or (roothide and evidence in ("radio","support","residual"))):
        raise ValueError("Use an approved mask reference for local evidence")
    if rootweight or roothide or unitweight or unithide:
        if sum((rootweight,roothide,unitweight,unithide))!=1 or any((dynamics,jitter,observed,prototypes,
                nonlinear,scopes,spectrum,ranks,strict,subspace,fluctuation,intervals,affine,
                events,context,pooling,transport,layerhide,layershift,layerboth)):
            raise ValueError("Keep alarm weighting controls isolated")
        if evidence is not None:
            from ticformer.window_evidence import MODES
            if evidence not in MODES+("residual",):
                raise ValueError("Unknown window evidence")
            if phase:
                return "source_phase","root_radio_phase_v1","dispersed start phases"
            if classwise:
                return "source_classwise","root_radio_classwise_v1","class-specific domains"
            if alignment:
                return "source_alignment","root_radio_alignment_v1","fused conditional alignment"
            if episode:
                return "source_episode","root_radio_episode_v1","cross-source task decoders"
            if app_lag:
                return "source_app_lag","root_radio_app_lag_v1","training-only app lag"
            if alarm_order:
                return "source_alarm_order","root_radio_alarm_order_v1","cross-load alarm ranking"
            if head_agreement:
                return "source_gradient","root_radio_gradient_v1","supervised head gradient agreement"
            if level_exchange:
                return "source_level","root_radio_level_v1","target RSSI exchange"
            if kpi_prior=="scaled":
                return "source_scaled_prior","root_radio_kpi_prior_v2","scale-aware KPI Fisher residual"
            if kpi_prior is True:
                return "source_kpi_prior","root_radio_kpi_prior_v1","KPI-only Fisher residual"
            name = ("root_" if roothide else "unit_")+evidence
            title = "masked sqrt(6) CE plus " if roothide else "masked CE plus "
            return "source_"+name,name+"_v1",title+evidence+" evidence"
        if unithide:
            return "source_unithide","unit_hide_v1","unweighted CE and training layer masking"
        if unitweight:
            return "source_unitweight","unit_weight_v1","unweighted CE"
        if roothide:
            return "source_roothide","root_hide_v1","sqrt(6) and training layer masking"
        return "source_rootweight","root_weight_v1","sqrt(6) clean weight"
    if layerhide or layershift or layerboth:
        if sum((layerhide,layershift,layerboth))!=1 or any((dynamics,jitter,observed,prototypes,
                nonlinear,scopes,spectrum,ranks,strict,subspace,fluctuation,intervals,affine,
                events,context,pooling,transport)):
            raise ValueError("Keep layer noise controls isolated")
        if layerhide:
            return "source_layerhide","layer_hide_v1","training layer masking"
        if layershift:
            return "source_layershift","layer_shift_v1","layerwise training shifts"
        return "source_layerboth","layer_both_v1","layerwise shifts and masking"
    if context or pooling or transport:
        if sum((context,pooling,transport))!=1 or any((dynamics,jitter,observed,prototypes,nonlinear,scopes,
                                   spectrum,ranks,strict,subspace,fluctuation,intervals,affine,events)):
            raise ValueError("Keep packet exposure controls isolated")
        if context:
            return "source_context","global_context_v1","global traffic trend removal"
        if transport:
            return "source_transport","training_trend_v1","training-only traffic trend perturbation"
        return "source_pooling","target_pool_v1","target packet moment shrinkage"
    if events:
        if any((dynamics,jitter,observed,prototypes,nonlinear,scopes,spectrum,ranks,strict,
                subspace,fluctuation,intervals,affine)):
            raise ValueError("Keep rate events isolated")
        return "source_events", "source_rate_moments_v1", "rate moments and frame counts"
    if affine:
        if any((dynamics,jitter,observed,prototypes,nonlinear,scopes,spectrum,ranks,strict,
                subspace,fluctuation,intervals)):
            raise ValueError("Keep affine jitter isolated")
        return "source_affine", "train_load_affine_v1", "load jitter with temporal scale"
    if intervals:
        if any((dynamics,observed,prototypes,nonlinear,scopes,spectrum,ranks,strict,subspace,fluctuation)):
            raise ValueError("Keep interval tokens isolated")
        if jitter:
            return "source_binned_jitter", "interval_jitter_v1", "interval tokens with load jitter"
        return "source_intervals", "source_interval_tokens_v1", "temporal interval embeddings"
    if fluctuation:
        if any((dynamics,jitter,observed,prototypes,nonlinear,scopes,spectrum,ranks,strict,subspace)):
            raise ValueError("Keep the window fluctuation view isolated")
        return "source_fluctuation", "window_family_rms_v1", "within-window family fluctuations"
    if subspace:
        if dynamics or jitter or observed or prototypes or nonlinear or scopes or spectrum or ranks or strict:
            raise ValueError("Keep the source load filter isolated")
        return "source_subspace", "block_ridge_levels_v1", "layerwise load filter"
    if strict:
        if dynamics or jitter or observed or prototypes or nonlinear or scopes or spectrum or ranks:
            raise ValueError("Keep strict pair masking isolated")
        return "source_strict", "strict_pairs_v1", "cross-load positives only"
    if ranks:
        if dynamics or jitter or observed or prototypes or nonlinear or scopes or spectrum:
            raise ValueError("Keep marginal normalization isolated")
        return "source_ranks", "train_midranks_v1", "train-only marginal normal scores"
    if spectrum:
        if dynamics or jitter or observed or prototypes or nonlinear or scopes:
            raise ValueError("Keep spectral supervision isolated")
        return "source_spectrum", "spectral_groups_v1", "bandwidth and offset supervision"
    if scopes:
        if dynamics or jitter or observed or prototypes or nonlinear:
            raise ValueError("Keep scope contrasts isolated")
        return "source_scopes", "scope_contrasts_v1", "target vs other packet contrasts"
    if nonlinear:
        if dynamics or jitter or observed or prototypes:
            raise ValueError("Keep the nonlinear discriminator isolated")
        return "source_nonlinear", "nonlinear_domain_v1", "nonlinear conditional discriminator"
    if prototypes:
        if dynamics or jitter or observed:
            raise ValueError("Keep the prototype control isolated")
        return "source_prototypes", "joint_prototypes_v1", "joint cross-load prototypes"
    if dynamics and (observed or jitter):
        raise ValueError("Use dynamics alone")
    if observed:
        name = "observed_jitter" if jitter else "observed"
        return "source_"+name, name+"_v1", "observed KPI fill" + (" and train-only load jitter" if jitter else "")
    if jitter:
        return "source_jitter", "train_load_jitter_v1", "train-only load jitter"
    if dynamics:
        return "source_dynamics", "local_dynamics_v1", "local dynamics"
    return "source_transfer", None, "source scaling"


def alarm_weight(view):
    if view.get("unitweight") or view.get("unithide"):
        return 1.
    return 6**.5 if view.get("rootweight") or view.get("roothide") else 4.


def rate_events(train, mean, scale, *others):
    """Recover within-bin sufficient statistics without reading individual frames."""
    if (mean.shape != (37,) or scale.shape != (37,) or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or not (scale>0).all()):
        raise ValueError("Invalid outer scaler")
    out = []
    for i, x in enumerate((train, *others)):
        if (x.ndim!=3 or x.shape[1:]!=(10,37) or not np.isfinite(x).all()
                or not np.allclose(x[:,:,29:34],x[:,:,[2,6,8,14,17]],atol=1e-5,rtol=1e-5)):
            raise ValueError("Expected finite RAW37 with standardized 2*SD proxies")
        def raw(k):
            return x[:,:,k].astype(float)*scale[k] + mean[k]
        def counts(a):
            b = np.rint(a)
            if (b<0).any() or not np.allclose(a,b,atol=.001,rtol=0):
                raise ValueError("Invalid frame counts")
            return b
        n, g = counts(raw(15)), counts(raw(18))
        retry, bad = counts(n*raw(11)), counts(g*raw(9))
        if (n>g).any() or (retry>n).any() or (bad>g).any():
            raise ValueError("Frame subset larger than total")
        rate = raw(7)
        if i == 0:
            if not (n>0).any():
                raise ValueError("No training rate measurements")
            reference = np.median(rate[n>0])
        offset = rate - reference
        # S1 and S2 sum the packet-level deviations and squared deviations.
        s1 = n*offset
        s2 = np.maximum(n-1,0)*raw(8)**2 + n*offset**2
        effective = np.divide(s1**2, s2, out=np.zeros_like(s2), where=s2>1e-6)
        z = x.copy()
        z[:,:,29:34] = np.stack((s1,s2,effective,retry,bad),axis=-1)
        out.append(z)
    return out


def family_fluctuations(train, *others):
    """Replace redundant range proxies with time-resolved deviations by KPI family."""
    cols = np.array([[1,2,24],[5,6,25],[7,8,26],[13,14,27],[16,17,28]])
    out = []
    for i,x in enumerate((train,*others)):
        if x.ndim!=3 or x.shape[1:]!=(10,37) or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected nonempty finite 10 x 37 windows")
        if not np.allclose(x[:,:,cols[:,1]],x[:,:,29:34],atol=1e-5,rtol=1e-5):
            raise ValueError("Expected source-standardized 2*SD duplicates")
        z=x[:,:,cols].astype(np.float64)
        deviation=z-z.mean(1,keepdims=True)
        if i==0:
            scales=np.maximum(np.sqrt(np.mean(deviation**2,axis=(0,1))),1e-8)
        rms=np.sqrt(np.mean((deviation/scales)**2,axis=-1))
        changed=x.copy()
        changed[:,:,29:34]=rms
        out.append(changed)
    return out


def scope_contrasts(x, mean, scale):
    """Replace five redundant 2*SD channels before refitting source scaling."""
    if (x.ndim!=3 or x.shape[1:]!=(10,37) or not np.isfinite(x).all()
            or mean.shape!=(37,) or scale.shape!=(37,) or not np.isfinite(mean).all()
            or not np.isfinite(scale).all() or not (scale>0).all()):
        raise ValueError("Invalid standardized KPI windows or scaler")
    def raw(i):
        return x[:,:,i].astype(float)*scale[i]+mean[i]

    counts = np.stack([raw(15),raw(18)])
    n,g = np.rint(counts)
    b = g-n
    if (n<0).any() or (b<0).any() or not np.allclose(counts,np.rint(counts),atol=.001,rtol=0):
        raise ValueError("Target counts must be a subset of global counts")
    out = x.copy()
    out[:,:,31] = np.log1p(n)-np.log1p(b)
    for target,total,dest in ((1,5,29),(13,16,32)):
        # Invert pooled sample variance, including between-group variation.
        delta = raw(target)-raw(total)
        diff = delta*g/np.maximum(b,1)
        total_ss = np.maximum(g-1,0)*raw(total+1)**2
        other_ss = total_ss-np.maximum(n-1,0)*raw(target+1)**2-n*delta*diff
        if ((b>1)&(other_ss < -1e-5*(total_ss+1))).any():
            raise ValueError("Inconsistent sample variances")
        other_sd = np.sqrt(np.maximum(other_ss,0)/np.maximum(b-1,1))
        target_sd = np.maximum(raw(target+1),0)
        out[:,:,dest] = np.where((n>0)&(b>0),diff,0.)
        out[:,:,dest+1] = np.where((n>1)&(b>1),np.log1p(target_sd)-np.log1p(other_sd),0.)
    return out


def observed_windows(x, count_mean, count_scale):
    """Impute unobserved target statistics, not legitimate zero observations."""
    if x.ndim != 3 or x.shape[1:] != (10,37) or not np.isfinite(x).all() or not count_scale > 0:
        raise ValueError("Expected standardized 10 x 37 windows")
    count = x[:,:,15].astype(float)*count_scale + count_mean
    n = np.rint(count)
    if (not np.isfinite(n).all() or (n < 0).any() or not np.allclose(count,n,rtol=0,atol=1e-4)):
        raise ValueError("Invalid target packet counts")
    out = x.copy()
    # The recorder zero-fills absent means and undefined sample SDs.
    for minimum, cols in ((1,[1,3,7,11,13,34,35]),(2,[2,4,8,12,14,24,26,27,29,31,32])):
        valid = (n >= minimum)[:,:,None]
        size = valid.sum(1,keepdims=True)
        block = x[:,:,cols]
        center = np.where(valid,block,0.).sum(1,keepdims=True,dtype=float)/np.maximum(size,1)
        # If no estimate exists within this window, retain the recorder's fill.
        out[:,:,cols] = np.where(valid | (size == 0), block, center)
    return out
