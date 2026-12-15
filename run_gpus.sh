#!/bin/bash
# Envia un treball per node GPU; cada treball executa la versió OpenACC a les
# dues GPU del node (vegeu gpus.sub).
#
# Ús:  ./run_gpus.sh [versio] [repeticions] [seq] [profile] [flags nvc]
#   versio       carpeta dels logs, per defecte V1  -> logs/V1/
#   repeticions  execucions per GPU, per defecte 1
#   seq          1 = executa també la seqüencial a cada node (per defecte 1)
#   profile      1 = una execució extra amb nsys per GPU (per defecte 1)
#   flags nvc    opcions d'optimització de nvc, entre cometes (per defecte -O3)
#
# Exemples:  ./run_gpus.sh V1 10 1 1
#            ./run_gpus.sh V2-fastmath 1 0 1 "-Ofast -gpu=fastmath"

VERSIO=${1:-V1}
REPS=${2:-1}
SEQ=${3:-1}
PROFILE=${4:-1}
# Es passa per l'entorn (--export=ALL): amb espais no es pot posar a --export.
export NVC_FLAGS=${5:-"-O3"}
# Només aolin-gpu-1 (RTX 5070 i RTX 3080). A aolin-gpu-4, nvc no compila
# ("Unsupported processor").
NODES="aolin-gpu-1"

mkdir -p "logs/$VERSIO/nsys"

for node in $NODES; do
    sbatch -w "$node" \
           --export=ALL,REPS="$REPS",RUN_SEQ="$SEQ",PROFILE="$PROFILE",LOGDIR="logs/$VERSIO" \
           -o "logs/$VERSIO/gpus-%N-%j.out" \
           gpus.sub
done

echo "Seguiment: squeue -u \$USER"
