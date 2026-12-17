#!/bin/sh
# M3 registered protocol: wait for expired-tape backfills, build datasets, 6-config sweep on three GPUs, eval best.
# GPUS lists the three CUDA device ids to use (default "2 3 7"); PYTHON overrides the interpreter.
cd "$(dirname "$0")" || exit 1
P=${PYTHON:-../env/bin/python}
set -- ${GPUS:-2 3 7}
mkdir -p ../tmp
export OMP_NUM_THREADS=8 CUDA_DEVICE_ORDER=PCI_BUS_ID TMPDIR="$(cd ../tmp && pwd)"
while ps -eo args | grep -q "[c]ollect.py expired"; do sleep 60; done
$P -u m3_pricer.py build train && $P -u m3_pricer.py build test || exit 1
(CUDA_VISIBLE_DEVICES=$1 $P -u m3_pricer.py train 128 3; CUDA_VISIBLE_DEVICES=$1 $P -u m3_pricer.py train 128 4) &
(CUDA_VISIBLE_DEVICES=$2 $P -u m3_pricer.py train 256 3; CUDA_VISIBLE_DEVICES=$2 $P -u m3_pricer.py train 256 4) &
(CUDA_VISIBLE_DEVICES=$3 $P -u m3_pricer.py train 512 3; CUDA_VISIBLE_DEVICES=$3 $P -u m3_pricer.py train 512 4) &
wait
BEST=$($P -c "import json,glob; r=[json.load(open(f)) for f in glob.glob('../runs/m3/h*_d*.json')]; print(min(r, key=lambda x: x['val_loss'])['tag'])")
echo "best on validation: $BEST"
$P -u m3_valcheck.py $BEST
$P -u m3_pricer.py eval $BEST
