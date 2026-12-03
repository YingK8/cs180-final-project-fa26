# Where each older model came from

Each row links a weight file to the Kaggle run that made it and to a commit with the same code.

- **Weights:** every file has the same SHA-256 fingerprint as the file saved by that Kaggle run.
- **Code:** the code cells in the commit are the same as in the Kaggle run.
- These commits were made after training. They show which code was used, not when it ran.
- The newer table models (v1 to v8) are in [`04_object_ar/runs/RUNS.md`](04_object_ar/runs/RUNS.md).

| Weights | Fingerprint (first 12) | Kaggle run | Commit | Branch | Notebook in that commit |
|---|---|---|---|---|---|
| `object_ar/results/objar_ema.pt` | `39ce877ff91d` | `table-object-ar/1` | `8a9677d` | `kevin-stacking` | `object_ar/runs/older/table-object-ar_v1.ipynb` |
| `object_ar/results/v2E_ema.pt` | `bae60b122a84` | `table-object-ar-v2-full/1` | `8a9677d` | `kevin-stacking` | `object_ar/runs/older/table-object-ar-v2-full_v1.ipynb` |
| `object_ar/results/v2G_ema.pt` | `af7d42ef7178` | `table-object-ar-v2-fixed-size/1` | `8a9677d` | `kevin-stacking` | `object_ar/runs/older/table-object-ar-v2-fixed-size_v1.ipynb` |
| `object_ar/results/v2H_ema.pt` | `a101ce8f9d91` | `table-object-ar-v2-local/1` | `751083a` | `procedural-demo`, `mt_dev` | `object_ar/object_ar_v2.ipynb` |
| `stack_ar/results/stack_ema.pt` | `6d9a5f52a3aa` | `stack-ar/2` | `751083a` | `procedural-demo`, `mt_dev` | `stack_ar/stack_ar.ipynb` |
| `table_fill/results/cond_ema.pt` | `f9d72267fca4` | `my-awesome-kernel/5` | `8a9677d` | `kevin-stacking` | `table_fill/runs/my-awesome-kernel_v5.ipynb` |
| `table_fill/results/clean_ema.pt` | `9763554e18e2` | `my-awesome-kernel/8` | `8a9677d` | `kevin-stacking` | `table_fill/runs/my-awesome-kernel_v8.ipynb` |
| `table_fill/results/clean_sinkhorn_ema.pt` | `f29ffdc14731` | `my-awesome-kernel/9` | `8a9677d` | `kevin-stacking` | `table_fill/runs/my-awesome-kernel_v9.ipynb` |
| `block_grid/results/block_grid_unet.pt` | `ccda42d7a46e` | `block-grid-gnn/1` | `8a9677d` | `kevin-stacking` | `block_grid/runs/block-grid-gnn_v1.ipynb` |
| `block_stack/results/block_unet.pt` | `898ae9a5fa86` | `block-stack-gnn/2` | `6919e46` | `procedural-demo`, `mt_dev` | `block_stack/block_stack_gnn.ipynb` |
| `block_stack/results/run1/block_unet.pt` | `7928f5e798ef` | `block-stack-gnn/1` | `8a9677d` | `kevin-stacking` | `block_stack/runs/block-stack-gnn_v1.ipynb` |

`stack_ar/results/stack_stats.pt` goes with `stack_ema.pt` and comes from the same Kaggle run.

## Not matched, not in git

- `table_fill/results/outline_ema_e136.pt`: no Kaggle run that I could download has this file. It has the same layout as `outline_ema_e153.pt` on Kaggle and its numbers differ by about 2%, so it is probably an earlier save of the same training.
