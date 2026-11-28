#!/bin/bash
#SBATCH -J zeus-GuatSeils-SubTokenizedMens
#SBATCH -p gpu-ms,gpu-troja
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH --constraint="gpuram48G|gpuram24G"
#SBATCH --mem=32G
#SBATCH -o logs/slurm-%x.%j.out
#SBATCH -e logs/slurm-%x.%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=elias@ufal.mff.cuni.cz
#SBATCH --time="3-0"

# make cuda available
module load cuda/11.8-cudnn8.6

time .venv/bin/zeus train \
    --experiment zeus-GuatSeils-SubTokenizedMens \
    --architecture solo26 \
    --input-subdivisions Staves \
    --train datasets/Exp1-GuatSeils-SubTokenizedMens/samples.train.pickle \
    --augment "h:8,rotate:1,v:4,de,en3:0.2,n:0.01,c:-1:1,b:-0.5:0.2" \
    --dev datasets/Exp1-GuatSeils-SubTokenizedMens/samples.dev.pickle \
    --test datasets/Exp1-GuatSeils-SubTokenizedMens/samples.test.pickle \
    --epochs 500 \
    --evaluation-from 10 \
    --evaluation-each 10 \
    --batch-size 64 \
    --learning-rate 1e-3 \
    --lr-decay cos \
    --quiet-tf
