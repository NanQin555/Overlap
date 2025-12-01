#!/bin/bash
# run.sh

clear
echo "Setting up distributed environment with 2 GPUs..."
torchrun --nproc_per_node=2 --master_port=12355 simply.py