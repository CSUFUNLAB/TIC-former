#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
trap 'echo "failed at line $LINENO" > A.status' ERR
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
raw=$1
test ! -e runs
for act in prepare train evaluate create-manifest verify; do
  echo "$act" > A.status
  echo "$(date -Is) A $act"
  sha256sum --quiet -c source.sha256
  /opt/conda/bin/python -B -u audit.py "$act" A --raw "$raw" --out runs --device cuda
  echo "$act 0" >> A.exit
done
(cd runs/fresh/A && sha256sum -c --quiet artifact_manifest.sha256)
sha256sum --quiet -c source.sha256
tar -czf TIC-opt1-A.tar.gz runs/fresh/A runs/prepared/A A.exit source.sha256 *.py *.json *.csv requirements.txt launch-A.sh
sha256sum TIC-opt1-A.tar.gz runs/fresh/A/artifact_manifest.sha256 > TIC-opt1-A.tar.gz.sha256
sha256sum -c TIC-opt1-A.tar.gz.sha256
echo complete > A.status
