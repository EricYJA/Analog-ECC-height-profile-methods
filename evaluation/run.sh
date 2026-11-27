export PYTHONPATH="/tmp/ecc-overlay/package${PYTHONPATH:+:$PYTHONPATH}"
  export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
  export OMP_PROC_BIND=close OMP_PLACES=cores MPLBACKEND=Agg

  python eval_all_methods.py \
    --resume --output-dir ../build/evaluation/full \
    --n-min 5 --n-max 16 --samples 50 --num-threads 16 \
    --backends python cpp cpp-glpk cpp-highs cuda \
  && python plot_eval_result.py \
    --input ../build/evaluation/full/summary.csv \
    --split-ranges --output-dir evaluation/figures