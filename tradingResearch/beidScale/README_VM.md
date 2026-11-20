# beidScale on the GPU VM

Large-scale learning on the BEID framework (see SPEC.md). Everything below runs on the VM; locally only unit tests were run. All commands are from the `beidScale/` folder.

## 0. Setup (once)
```bash
git pull                                  # code
pip install -r requirements.txt           # torch with CUDA must already match the VM driver
export BEID_DATA=/path/to/beidScale_bundle   # the 463 MB bundle uploaded from the Mac (m1_<PAIR>.parquet x4 + days.parquet)
export OUT=/path/with/50GB/free/beid      # Table A and runs go here
export NUMBA_NUM_THREADS=$(nproc)
cd tests && pytest -q && cd ..            # ~2 min; one test skips if the goal335 repo is absent
```

## 1. Build Table A (event-action table), CPU
Time one shard first, then scale:
```bash
time python src/build_table.py shard --pair EURUSD --tf 60 --reset ny --out $OUT
time python src/build_table.py shard --pair EURUSD --tf 1  --reset ny --out $OUT     # biggest shard (~250k zones)
python src/build_table.py all --out $OUT          # 4 pairs x tf {1,5,15,60} x reset {ny,utc} = 32 shards, then merge
# or run pairs in parallel processes, then:  python src/build_table.py merge --out $OUT
```
Output: `$OUT/tableA/{R,V,F,RISK,FIL,X}.npy` (memory-mapped) + `zones.parquet`. Expect about 1.5-3M zones and 3-6 GB.

## 2. Approach 1: policy learning over the 420 actions (GPU)
Quick check on one GPU (a few minutes):
```bash
python src/train.py --table $OUT/tableA --out $OUT/runs/check --size tiny --test_year 2020 --epochs 2 --max_rows 200000
```
Walk-forward with all GPUs (one command per test year; sizes tiny/small/base/large; use `--grad_ckpt` for base/large on 8 GB cards):
```bash
for Y in 2013 2014 2015 2016 2017 2018 2019 2020 2021 2022; do
  torchrun --nproc_per_node=6 src/train.py --table $OUT/tableA --out $OUT/runs/a1 --size small --test_year $Y --epochs 6 --batch 512
done
python src/report.py --table $OUT/tableA --runs $OUT/runs/a1 --years 2013-2022 --out $OUT/runs/a1_report.csv --baselines
```
Options: `--tf 5 15` / `--reset ny` / `--pairs EURUSD` restrict the data; `--objective logg` for log-growth; `--train_spread 1.0` is the cost used in training (evaluation always shows 0 / 0.5 / 1.0 / 1.3 / 1.6).
Hyperparameters are chosen on 2012-2019 only. The sealed block 2023-2026 is run ONCE at the end with frozen settings (years 2023..2026).

## 3. Controls
```bash
python src/controls.py plan --table $OUT/tableA --runs $OUT/runs --years 2013-2022 --size small --shifts 8 --gpus 6 > ctrl_cmds.sh   # real + 8 circular-shift nulls + planted edge
bash ctrl_cmds.sh
python src/controls.py collect --table $OUT/tableA --runs $OUT/runs --years 2013-2022 --shifts 8     # null_summary.csv, plant_recovery.csv
```
Baselines: `python src/baselines.py fixed --table $OUT/tableA --test_year 2020 --out $OUT/runs` and `python src/baselines.py xgb --table $OUT/tableA --test_year 2020 --out $OUT/runs` (GPU xgboost).

## 4. Scaling study
```bash
python src/scaling.py plan --table $OUT/tableA --runs $OUT/runs --years 2016,2019,2022 --gpus 6 > scale_cmds.sh && bash scale_cmds.sh
python src/scaling.py collect --table $OUT/tableA --runs $OUT/runs --years 2016,2019,2022
```

## 5. Approach 2: strategy-definition embeddings
```bash
# corpus: split definitions over processes/machines; each writes corpus_<start>_<end>.npz (about 10-20 s per definition per core)
python src/definitions.py --out $OUT/corpus --start 0 --end 1000 --workers $(nproc) --max_zones 40000
# surrogate + walk-forward selection test (held-out definitions, select on years < Y, realize on Y)
python src/embed_surrogate.py --corpus "$OUT/corpus/corpus_*.npz" --out $OUT/runs/surrogate_walk.csv --test_years 2013-2025
# propose unseen definitions x actions, then verify them with the real engine on held-out years
python src/search.py propose --corpus "$OUT/corpus/corpus_*.npz" --select_year 2017 --n_new 3000 --topk 40 --out $OUT/runs/cand.json
python src/search.py verify --cand $OUT/runs/cand.json --years 2018-2026 --out $OUT/runs/verify.csv
```

## 6. Approach 3: RL trade management (PPO on replayed M1 paths)
```bash
for Y in 2018 2019 2020 2021 2022; do python src/ppo_manage.py --table $OUT/tableA --test_year $Y --out $OUT/runs/a3 --iters 300 --episodes 4096 --K 5 ; done
```
Base entry for management is `--base 2 0 1` (50% limit, far-edge stop, 1R target); the learned policy is compared with hold-only (Table A static exit) and a random policy on the same episodes.

## 7. Optional: self-supervised pretraining, then fine-tune
```bash
torchrun --nproc_per_node=1 src/pretrain.py --out $OUT/runs/pre --size small --steps 20000 --end_year 2017
torchrun --nproc_per_node=6 src/train.py ... --init $OUT/runs/pre/encoder.pt   # compare with training from scratch
```

## What to send back (small files)
`runs/*_report.csv`, `runs/null_summary.csv`, `runs/plant_recovery.csv`, `runs/scaling.csv`, `runs/surrogate_walk.csv`, `runs/verify.csv`, `runs/a3/manage_*.json`, `runs/baseline_*.csv`, and the `log_<year>.csv` training logs. Nothing needs to be committed.

## Sizing notes (8 GB cards)
Each process holds the bar store on its GPU (about 0.8 GB). tiny (about 0.5M parameters) and small (about 7M) fit comfortably at batch 512; base (about 40M) and large (about 110M) need `--grad_ckpt` and batch 128-256. Training is bf16 autocast on CUDA. Table A is memory-mapped, so RAM use is small but disk read speed matters (use local NVMe).
