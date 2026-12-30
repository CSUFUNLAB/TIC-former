from c2_align import EXTRA, KPI, features
from c2_packet import load
def read(a, domains, part):
 lengths = []
 x, y, d = load(a.cache, domains, part, KPI if a.kpi_only else KPI + EXTRA, lengths)
 return features(x, a.kpi_only), y, d, lengths
