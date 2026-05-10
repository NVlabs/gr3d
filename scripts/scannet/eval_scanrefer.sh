#!/bin/bash
torchrun --nproc-per-node=8 llava/eval/model_scanrefer_rvila_multiframe.py
