# v5's own (untidied) scenes, used to teach "remember" and to measure forgetting
from base import *
torch.set_num_threads(1)
part = int(sys.argv[1]); out = []
for k in range(12):
    outline = held_out_table_outlines[[0, 1, 3, 4, 5, 6, 7][k % 7]]
    out.append((outline, build_scene(outline, arm_settings(nudge=1.0, flat_bonus=0.0, variety=0.25), 10, 1000 * part + k)['boxes']))
torch.save(out, f'kevin_experiments/cleaning/results/v5_scenes_{part}.pt')
