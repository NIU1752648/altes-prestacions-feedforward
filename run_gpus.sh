#!/bin/bash
# Envia un treball per node GPU; cada treball executa la versió OpenACC a les
# dues GPU del node (vegeu gpus.sub).
#
# Ús:  ./run_gpus.sh [versio] [repeticions] [seq] [profile]
#   versio       carpeta dels logs, per defecte V1  -> logs/V1/
#   repeticions  execucions per GPU, per defecte 1
#   seq          1 = executa també la seqüencial a cada node (per defecte 1)
#   profile      1 = una execució extra amb nsys per GPU (per defecte 1)
#
# Exemple:  ./run_gpus.sh V1 10 1 1

VERSIO=${1:-V1}
REPS=${2:-1}
SEQ=${3:-1}
PROFILE=${4:-1}
NODES="aolin-gpu-1 aolin-gpu-4"

mkdir -p "logs/$VERSIO/nsys"

for node in $NODES; do
    sbatch -w "$node" \
           --export=ALL,REPS="$REPS",RUN_SEQ="$SEQ",PROFILE="$PROFILE",LOGDIR="logs/$VERSIO" \
           -o "logs/$VERSIO/gpus-%N-%j.out" \
           gpus.sub
done

echo "Seguiment: squeue -u \$USER"
