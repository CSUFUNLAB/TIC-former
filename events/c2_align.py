from ticformer.c2_gate import views
KPI = ("target", "relative", "level", "power", "service", "coupling")
EXTRA = ("link", "quality", "combined", "frame_mix", "timing", "mcs", "rate", "rssi", "change", "offsets", "shares", "shape")
def features(x, kpi_only):
 if not kpi_only:
  x.update(views(x))
 return x
