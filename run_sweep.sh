#!/bin/bash
# Experiments sobre la V2: envia una variant per treball (vegeu les macros
# FWD_*, DW_SWAP i USE_ASYNC a training/). Cada variant fa REPS repeticions
# a la 5070 i a la 3080 i una execució amb nsys.
# Logs: logs/V2-gangvec-<variant>/ (passos 1-4), logs/V2-async*/ (pas 5),
#       logs/V3-fusion-<pas>/ (pas 6), logs/V3-e-<variant>/ (pas 7)
#
# Ús:  ./run_sweep.sh <pas> [vector_length]
#   pas 1   base, vl64, vl128, vl256        (vector_length del forward)
#   pas 2   g1024, g4096 amb el millor vl   (num_gangs del forward; cal vl)
#   pas 3   tile8x32, tile16x16             (tile del forward)
#   pas 4   dwswap                          (ordre del collapse de dw)
#   pas 5   async (cua async(1)) i la seva base, totes dues amb vl64
#   pas 6   fusió (branca OpenACC-V2.F), acumulativa sobre vl64 + async:
#           base, a (backward), b (+ update), d (+ loss)
#   pas 7   resta del pla de fusió, cada variant canvia una sola cosa
#           respecte d'una base (per defecte la fusió completa; es pot
#           passar com a segon argument, entre cometes):
#           vl32, vl16 (forward), feedvl64, feedvl256 (gather), xfloat,
#           lossq2 (loss a la cua 2 en lloc de FUSE_LOSS),
#           bpq2 (dactv a la cua 2; backward sense fusionar)
#
# Exemples:  ./run_sweep.sh 1
#            ./run_sweep.sh 2 128
#
# Resum:     ./summarize.sh logs/V2-gangvec-*

PAS=${1:?Indiqueu el pas (1-7)}
VL=${2:-}
REPS=${REPS:-5}
BASE="-Ofast -gpu=fastmath"

run() {      # run <carpeta de logs> <opcions -D>
    bash run_gpus.sh "$1" "$REPS" 0 1 "$BASE $2"
}
variant() {  # variant <nom> <opcions -D>
    run "V2-gangvec-$1" "$2"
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
    # Una sola variable: les dues porten vector_length(64) al forward (el
    # guanyador del pas 1); la base es torna a executar a la mateixa sessió
    # per comparar en les mateixes condicions.
    5) run V2-async-base "-DFWD_VL=64"
       run V2-async      "-DFWD_VL=64 -DUSE_ASYNC" ;;
    # Cada pas afegeix una fusió a l'anterior; la base (vl64 + async) es
    # torna a executar a la mateixa sessió.
    6) F="-DFWD_VL=64 -DUSE_ASYNC"
       run V3-fusion-base   "$F"
       run V3-fusion-a-bp   "$F -DFUSE_BP"
       run V3-fusion-b-upd  "$F -DFUSE_BP -DFUSE_UPD"
       run V3-fusion-d-loss "$F -DFUSE_BP -DFUSE_UPD -DFUSE_LOSS" ;;
    7) F=${2:-"-DFWD_VL=64 -DUSE_ASYNC -DFUSE_BP -DFUSE_UPD -DFUSE_LOSS"}
       NOLOSS=${F/ -DFUSE_LOSS/}
       NOBP=${NOLOSS/ -DFUSE_BP/}
       run V3-e-base      "$F"
       run V3-e-vl32      "${F/-DFWD_VL=64/-DFWD_VL=32}"
       run V3-e-vl16      "${F/-DFWD_VL=64/-DFWD_VL=16}"
       run V3-e-feedvl64  "$F -DFEED_VL=64"
       run V3-e-feedvl256 "$F -DFEED_VL=256"
       run V3-e-xfloat    "$F -DX_FLOAT"
       run V3-e-lossq2    "$NOLOSS -DLOSS_Q2"
       run V3-e-bpq2      "$NOBP -DBP_Q2" ;;
    *) echo "Pas desconegut: $PAS"; exit 1 ;;
esac
