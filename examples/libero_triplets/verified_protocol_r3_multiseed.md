# R3 training-seed replication

This protocol extends `verified_protocol_r34.md`; the dataset, model, loss,
normalization, optimizer, batch4, 30,000 updates, trainable scope and checkpoint
selection remain unchanged. R3 is the original pi0 architecture, without an
additional language head. Every run starts independently from pi0_base.

New training seeds: **43 and 44**, alongside the existing seed42. Names:
`verified_r3_30k_seed43` and `verified_r3_30k_seed44`.
Pass `--seed` to the trainer: it controls initialization/training RNG and the
data-loader shuffle. Keep paired-prompt generation seed and the fixed dataset
unchanged. Each seed has a separate 20-step GPU smoke and independent full run.
The smoke checkpoint is not used to initialize the full run.

Use the existing final-checkpoint protocol: checkpoint29999, evaluation seed7,
Goal100, Para100, Plus Goal-language410/init0. Evaluation seed7 is NOT the
training seed. Do not select a checkpoint or a seed using evaluation results.
Report individual training seeds and unweighted mean ± sample standard deviation
across completed seeds; partial runs are missing, never zero. Seed42 was resumed
once with a recreated data iterator; retain that disclosure.

Storage: `/data/openpi_checkpoints/pi0_libero_goal_verified_r3/`, namespaced by
run. Keep existing checkpoint retention (every1000, retained5000 and final).
Record code/data/protocol hashes and `TRAINING_SEED.txt`. Before each run require
the /data mount, at least180GiB free and both GPUs idle. Do not delete checkpoints
automatically. The queue waits for both the existing IJCNN core queue and its
additive base-reference evaluation to finish, and respects the shared OpenPI
runner lock. Missing/failed dependencies or modified frozen inputs cannot launch
training. A queue failure requires inspection rather than blind retry.

This experiment tests R3's reproducibility across training seeds. It does not by
itself establish a seed-independent improvement over a baseline: a matched
multi-seed baseline and paired comparisons are still required. No architecture
change, new data, or hyperparameter search is included. Source code may be pushed;
results, checkpoints and local research reports must not be pushed.
