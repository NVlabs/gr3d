# Metropolis KPIs

## 💡 Introduction

Metropolis currently supports 3 custom benchmarks:
- nv-ITS: Intelligent Traffic Systems Benchmark
- nv-Metropolis: Video VQA Benchmark
- nv-Temporal: Temporal Localization Benchmark

## Evaluations

Once the environment has been setup, the evaluation can be launched via

### nv-Metropolis
```
vila-run -J $JOB_NAME --nodes 1 bash scripts/v1_5/eval/nv-metropolis.sh "$CKPT_PATH" $CONV_MODE $NUM_VIDEO_FRAMES
```

### nv-Temporal
```
vila-run -J $JOB_NAME --nodes 1 bash scripts/v1_5/eval/nv-lita-rtl.sh "$CKPT_PATH"
```

### nv-ITS
For non-finetuned models, set IS_ZERO_SHOT to True.
```
vila-run -J $JOB_NAME --nodes 1 bash scripts/v1_5/eval/its.sh "$CKPT_PATH" $IS_ZERO_SHOT
```

## Results

You can refer to the detailed slide deck at [Metropolis Benchmarks](https://docs.google.com/presentation/d/1xsaobGPL7m10RaWkIEe98zgGPV6rMaktW3IFsMfxiaQ/edit#slide=id.g32c82909f01_0_406) for the latest results, leaderboard and more details about the benchmarks.
