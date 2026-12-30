from c2_packet import load
from ticformer.c2_moments import CLOCK, KPI, POWER
def read_new(a, domains, part):
 lengths = []
 keys = KPI if a.kpi_only else KPI + POWER + CLOCK
 x, y, d = load(a.extra, domains, part, keys, lengths)
 return x, y, d, lengths
