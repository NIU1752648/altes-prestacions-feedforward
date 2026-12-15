#!/bin/bash
# Experiment gang/vector sobre la V2: envia una variant per treball (vegeu
# les macros FWD_* i DW_SWAP a training/training.c). Cada variant fa REPS
# repeticions a la 5070 i a la 3080 i una execució amb nsys.
# Logs: logs/V2-gangvec-<variant>/
#
# Ús:  ./run_sweep.sh <pas> [vector_length]
#   pas 1   base, vl64, vl128, vl256        (vector_length del forward)
#   pas 2   g1024, g4096 amb el millor vl   (num_gangs del forward; cal vl)
#   pas 3   tile8x32, tile16x16             (tile del forward)
#   pas 4   dwswap                          (ordre del collapse de dw)
#
# Exemples:  ./run_sweep.sh 1
#            ./run_sweep.sh 2 128
#
# Resum:     ./summarize.sh logs/V2-gangvec-*

PAS=${1:?Indiqueu el pas (1-4)}
VL=${2:-}
REPS=${REPS:-5}
BASE="-Ofast -gpu=fastmath"

variant() {  # variant <nom> <opcions -D>
    bash run_gpus.sh "V2-gangvec-$1" "$REPS" 0 1 "$BASE $2"
}

case "$PAS" in
    1) variant base  ""
       variant vl64  "-DFWD_VL=64"
       variant vl128 "-DFWD_VL=128"
       variant vl256 "-DFWD_VL=256" ;;
    2) [ -n "$VL" ] || { echo "Pas 2: indiqueu el vector_length guanyador del pas 1"; exit 1; }
       variant "g1024-vl$VL" "-DFWD_GANGS=1024 -DFWD_VL=$VL"
       variant "g4096-vl$VL" "-DFWD_GANGS=4096 -DFWD_VL=$VL" ;;
    3) variant tile8x32  "-DFWD_TILE=8,32"
       variant tile16x16 "-DFWD_TILE=16,16" ;;
    4) variant dwswap "-DDW_SWAP" ;;
    *) echo "Pas desconegut: $PAS"; exit 1 ;;
esac
