#!/bin/bash
# Search-window sweeps (task 20261217T094839Z-ortho-loc-generalization). Sequential: GPU is shared.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=".venv/bin/python tools/eval_window.py"
TR=30,50,100,200,400,800,1600
MR=30,50,100,200,300
set -x
$P --area toronto_full --split val --radii $TR --variant seg --name win_tor_val_seg
$P --area toronto_full --split val --radii $TR --variant als --name win_tor_val_als
$P --area tum --n 2000 --radii $MR --variant seg --name win_tum_seg_n2000
$P --area tum --n 2000 --radii $MR --variant als --name win_tum_als_n2000
$P --area toronto_full --split train --radii $TR --variant seg --name win_tor_train_seg
$P --area toronto_full --split val --n 400 --radii 30,100,400,1600 --yaw-range 180 --variant seg --name win_tor_val_seg_fullyaw_n400
$P --area tum --n 400 --radii 30,100,300 --yaw-range 180 --variant seg --name win_tum_seg_fullyaw_n400
$P --area tum --n 400 --radii 30,100,300 --yaw-range 180 --variant als --name win_tum_als_fullyaw_n400
