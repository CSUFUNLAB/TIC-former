import argparse
from pathlib import Path
from types import SimpleNamespace
def build_views(data, stats, out):
 import c2_events
 import c2_packet
 import prepare
 import tic_former_c1_c2_prepare as c1
 from ticformer.c2_align import extract
 from ticformer.c2_moments import local as moments
 from ticformer.c2_profile import local as distributions
 for source, version, transform in [(9, 11, extract), (15, 15, moments), (16, 16, distributions)]:
  print(f"Preparing c2_v{version}", flush=True)
  c2_packet.prepare(SimpleNamespace(data=data, capture=stats / f"capture{source}",
          cache=out / f"c2_v{version}"), transform)
 c2_events.prepare(SimpleNamespace(data=stats, events=out / "c2_v17"))
 prepare.build_self(data, out / "C1", "C1")
 c1.prepare(SimpleNamespace(root=out, out=out / "v21", protocol="C1"))
def main():
 parser = argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--data", type=Path, required=True, help="Extracted Round1 KPI directory")
 parser.add_argument("--stats", type=Path, required=True, help="Directory with capture9, capture15, capture16")
 parser.add_argument("--out", type=Path, default=Path("local_data"), help="New output directory")
 args = parser.parse_args()
 if args.out.exists():
  parser.error("--out must be a new directory")
 build_views(args.data, args.stats, args.out)
if __name__ == "__main__":
 main()
