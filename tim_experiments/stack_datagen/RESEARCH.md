# Stacking data generation: research briefing

Written 2026-12-03 for `stackgen` ([SPEC.md](SPEC.md), [NOTES.md](NOTES.md)). Every paper below was looked up tonight; where I only read
an abstract, or am unsure of a detail, the entry says so.

**Short version.**
- No published dataset says, for general 3D shapes, whether object A can rest on object B and how stably. Ours would be new.
- The closest work generates *block* structures: StackGen and StackGen3D (diffusion / flow matching conditioned on silhouettes) and BrickGPT
  (autoregressive, with physics-aware rollback). Their lesson: train on settled, stable outcomes and put a fast stability check inside sampling.
- The right analytic label is a small linear program (LP, section 2). It gives the critical tilt per azimuth in about 20 ms with scipy and was
  tested tonight. For single-strand towers (one object per level) it reduces to "the centre of mass of everything above each contact stays
  over that contact".

## 1. Prior datasets and methods

**Stacks and stable placement**
- **ShapeStacks** (Groth et al., ECCV 2018) [arXiv](https://arxiv.org/abs/1804.08018), [site](https://shapestacks.robots.ox.ac.uk/), MuJoCo.
  20k single-strand stacks, 2–6 high, of cuboids, cylinders and spheres, exactly 50/50 stable/unstable. Each unstable stack has one injected
  violation: an off-centre centre of mass, or a curved contact. Labels come from the "CoM lemma" (each sub-stack's centre of mass must project
  inside its contact surface), and the violation site and first object to fall are marked. Runs where the simulator was imprecise were
  discarded. Lerer et al. ([ICML 2016](https://arxiv.org/abs/1603.01312), Unreal Engine 4) did the same with binary falls/stays labels.
  *Usable:* the labelling rule and the balanced design.
- **RGB-Stacking** (Lee et al., CoRL 2021) [arXiv](https://arxiv.org/abs/2110.06192), MuJoCo. A parametric shape family designed to be hard to
  stack, used for RL. *Usable:* held-out regions of shape parameters as a clean generalisation test.
- **UOP-Sim** (Noh et al., RA-L 2024) [arXiv](https://arxiv.org/abs/2303.08387), CoppeliaSim/Bullet. 17.4k objects (3DNet, ShapeNet, YCB),
  69k labelled stable planes. Each object is dropped in 512 orientations onto 64 tables; "stable" means windowed pose change below ε. Rest
  poses are clustered (DBSCAN), and planes failing a **10° tilt test** are removed, which kills cylinder sides and spheres the simulator
  calls stable. *Usable:* almost exactly our `stable_poses` plus tilt test.
- **6-DoFusion** (Yoneda et al., 2023) [arXiv](https://arxiv.org/abs/2310.17649), MuJoCo. Seven block shapes dropped one by one, giving
  300k/200k/100k settled 3/2/1-block scenes. A diffusion model generates the next block's pose (position and orientation), conditioned on point
  clouds and signed distance fields. Scored by largest displacement after settling, divided by block size. Shows that training on settled
  positives alone works.
- **Paxton et al. 2021** [arXiv](https://arxiv.org/abs/2108.12062), PyBullet. 3–7 ShapeNet objects per scene, dropped or placed, then settled.
  Labels are pairwise relations (above, touching), not stability. A learned discriminator filters placements; its negatives come from
  shifting the object 2–15 cm. Without it, only 3% of plans were feasible.
- **"What goes on what":** NYU Depth v2 hand-labels support on 1,449 real RGB-D images
  ([Silberman et al. 2012](https://cs.nyu.edu/~fergus/datasets/indoor_seg_support.pdf)). Mojtahedzadeh et al.
  ([RAS 2015](https://portal.fis.tum.de/en/publications/support-relation-analysis-and-decision-making-for-safe-robotic-ma/)) and
  [Kartmann & Paus 2018](https://h2t.iar.kit.edu/pdf/KartmannPaus2018.pdf) infer support from geometry plus static equilibrium. Category
  priors only.

**Irregular stones (dry stacking)**
- **Furrer, Wermelinger et al.** (ICRA 2017) [record](https://www.research-collection.ethz.ch/entities/publication/a9f1e93a-057b-403f-86da-62195f3e5d73),
  [IJCAI 2018](https://www.ijcai.org/proceedings/2018/760). Gradient-descent pose search from random orientations, each candidate scored in a
  physics engine. Real towers reached about 4 stones.
- **Liu, Choi & Napp** (~2019) [pdf](https://par.nsf.gov/servlets/purl/10150586), PyBullet. Grid positions × random orientations are dropped
  and settled into a small set of feasible poses, then filtered by masonry heuristics (support-polygon area, normal against the line of
  thrust, interlocking, top slope). **Trick:** collect contacts over 10 steps, reduce to 2D with PCA, take the hull; single-step contacts are
  too sparse. Real failures: pose detection, the gripper disturbing placed stones, mesh/real mismatch, simulated contact error.
- **Johns et al.** (Science Robotics 2023) [record](https://www.research-collection.ethz.ch/entities/publication/e7e20c3f-edd4-4084-bca7-7e9f8a7ab7bd):
  an excavator built dry-stone walls to a planned geometry. I did not read the objective.

**Packing and scenes with stability checks**
- **Wang & Hauser** (2019) [arXiv](https://arxiv.org/abs/1812.04093) solve **the LP of section 2**: Coulomb point contacts, pyramidal
  friction cones, CVXPY. Contacts come from slightly scaling the geometry and clustering on a 1 cm grid. 80% (768/971) of plans executed in
  simulation, against 17% with only a no-overlap check. Failures: the LP was too optimistic for balls, and drop impacts shifted supports.
- **IR-BPP** (Zhao et al., TOG 2023) [arXiv](https://arxiv.org/abs/2212.02094), [code](https://github.com/alexfrom0815/IR-BPP): RL packing
  of irregular shapes, with convex-decomposed shape sets released. Engine not confirmed.
- **ClutterGen** (Jia & Chen, CoRL 2024) [arXiv](https://arxiv.org/abs/2407.05425), PyBullet. RL places PartNet-Mobility, Objaverse and YCB
  objects. "Stable" means speed < 5 mm/s (plus angle bounds) for 20 consecutive steps within 240. The authors note strict thresholds reject
  stable poses and loose ones accept unstable ones.
- **Steerable Scene Generation** (Pfaff et al., CoRL 2025) [arXiv](https://arxiv.org/abs/2505.04831), Drake. 44M scenes. Samples are
  projected to remove interpenetration (deep penetration explodes), then settled. Monte Carlo tree search (MCTS) regenerates objects that
  move during a 0.1 s simulation, raising feasible objects per scene from 21 to 34; RL post-training (DDPO) as well.
  [PhyScene](https://arxiv.org/abs/2404.09465) (CVPR 2024) adds collision guidance during sampling instead; Steerable notes guidance alone
  still leaks invalid samples.

**Generators of stable structures (closest to our goal)**
- **StackGen** (Sun et al., 2024) [arXiv](https://arxiv.org/abs/2409.18098). Four block types. Data by **construction by deconstruction**:
  build a dense stable stack, remove random blocks while it stays stable, save every stable state (about 191k; garbled text, approximate).
  Unstable if any block ends below its starting layer. A transformer diffusion model conditioned on the silhouette reached 85% stability.
- **StackGen3D** (Zhang, Sun, Xu, Walter, Oct 2026) [arXiv](https://arxiv.org/abs/2610.31803). **Conditional flow matching** from three
  orthographic silhouettes. A physics-informed graph network predicting stability curates the data. Best-of-10 sampling raised stability from
  45.3% to 72.4% at silhouette IoU (intersection over union) 0.970. Abstract only.
- **Stack It Up!** (Xu et al., 2025) [arXiv](https://arxiv.org/abs/2508.02093). A sketch becomes a graph of block relations, made 3D by
  combining diffusion models. Sub-structures that fail in simulation get hidden supports from 10 patterns. Stability 94.5–98.8%.
- **BrickGPT** (Pun et al., ICCV 2025) [arXiv](https://arxiv.org/abs/2505.05469). An autoregressive language model trained on 47k brick
  structures. Per-brick score `s_i = (F_T − D_max)/F_T` (friction capacity vs largest needed friction force), via Gurobi in about 0.35 s.
  Rejection plus **rollback** (truncate before the first unstable brick, resume) took stability from 24.0% to 98.8%.
- **StableLego** (Liu et al., 2024) [arXiv](https://arxiv.org/abs/2402.10711). 50k+ Lego layouts with stability from rigid-block equilibrium
  (penalty form), under 1 s for fewer than 300 bricks. [Rollback-Free](https://arxiv.org/abs/2605.06947) (2026) moves this into RL training
  rewards; abstract only.
- **Blox-Net** (ICRA 2025) [arXiv](https://arxiv.org/abs/2409.17126): GPT-4o designs, refined by simulated perturbation, built by a robot.

**Shape-assembly benchmarks** (pose regression, no gravity): [PartNet assembly](https://arxiv.org/abs/2006.07793),
[Breaking Bad](https://arxiv.org/abs/2210.11463), [Assemble Them All](https://arxiv.org/abs/2211.03977) (assembly planned by simulated
*dis*assembly, like StackGen).

## 2. Analytic stability (labels without, or before, simulation)

**Single object on a plane.** Stable poses are convex-hull faces containing the centre-of-mass projection; probabilities come from the
quasi-static estimators of [Goldberg et al. 1999](https://doi.org/10.1109/70.795790). `trimesh.poses.compute_stable_poses`
([docs](https://trimesh.org/trimesh.poses.html)) returns poses with drop probabilities and can jitter the centre of mass (`sigma`).
- Tilt limit toward azimuth φ: `tanθ = min(r(φ)/h, μ)`. Here `r(φ)` is the distance from the centre-of-mass projection to the
  support-polygon edge in direction φ, `h` the centre-of-mass height, μ the friction coefficient.
- Related robotics margins: the force-angle measure (Papadopoulos & Rey 1996) and energy stability margin
  ([review](https://www.cambridge.org/core/journals/robotica/article/comparative-study-of-stability-margins-for-walking-machines/E26DE218343ABE777B49FC8DCE86415C)).
  The energy margin depends on scale; the tilt angle does not.

**Single-strand towers.**
- At every interface, the combined centre of mass of everything above it, projected along tilted gravity, must lie inside the convex hull of
  that interface's contact patch. Its angle to the interface normal must stay within `atan μ`, or it slides.
- Critical tilt per azimuth is the minimum over interfaces: ShapeStacks' rule, Heyman's "line of thrust inside the masonry". Exact in the
  rigid model for planar interfaces. Shrinking patches (masonry's "kern") gives a conservative label.
- It breaks for branching stacks (one object on two supports, or two on one).

**General stacks: rigid-block equilibrium as an LP. This is the right tool.**
- Origin: rigid-block equilibrium (RBE), [Whiting et al. 2009](https://people.csail.mit.edu/ewhiting/projects/siggasia09.html). Used by
  StableLego, BrickGPT and Wang & Hauser; masonry tilting-table analyses solve LPs at increasing tilt
  ([example](https://re.public.polimi.it/handle/11311/1300648)).
- Each contact force is a non-negative mix of 8 friction-pyramid edges `n_k + μ(cos α t1 + sin α t2)`. Each free body is in force and moment
  balance under load `m g (λ e_φ − e_z)`. Maximise λ; critical tilt is `atan λ*`.
- One LP per azimuth is exact: tilting gravity by θ gives `m g (sinθ e_φ − cosθ e_z)`, and friction cones are cones, so divide by cosθ. Both
  sliding and tipping are captured. First check it stands upright (λ fixed at 0).
- **Our own derivation (not from a paper):** for a fixed contact set, the resistible gravity vectors form a convex cone. Stored as tilt
  vectors `tanθ·(cosφ, sinφ)`, the 8 limits bound an inner polygon of a convex region. That polygon is a valid lower bound between sampled
  directions (rigid model), and its area or inradius is a good single "stable in every direction" score.
- **Practical?** Yes. Tested on a box and a two-box stack (matches the closed form). About 18 ms per LP for 10 bodies and 200 contacts with
  SciPy's HiGHS. cvxpy also works for exact circular cones (Wang & Hauser used it).

```python
import numpy as np
from scipy.optimize import linprog
def tangent_basis(n):
    h = np.where(np.abs(n[:, [2]]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    t1 = np.cross(n, h); t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return t1, np.cross(n, t1)
def max_tilt_tan(p, n, a, b, m, c, mu, phi, E=8, g=9.81, lam_bounds=(None, 1.0)):
    """p,n (K,3) world contact points / unit normals pointing from body a[k] into b[k] (-1 = floor/fixed);
    m (N,), c (N,3) masses and world COMs of free bodies. Returns tan(critical tilt toward phi) or None."""
    K, N = len(p), len(m); t1, t2 = tangent_basis(n); ang = 2 * np.pi * np.arange(E) / E
    d = n[:, None] + mu * (np.cos(ang)[None, :, None] * t1[:, None] + np.sin(ang)[None, :, None] * t2[:, None])
    A = np.zeros((6 * N, K * E + 1)); rhs = np.zeros(6 * N)
    for k in range(K):
        for body, s in ((b[k], 1.0), (a[k], -1.0)):
            if body < 0: continue
            cols = slice(k * E, (k + 1) * E)
            A[6*body:6*body+3, cols] += s * d[k].T
            A[6*body+3:6*body+6, cols] += s * np.cross(p[k] - c[body], d[k]).T
    e = np.array([np.cos(phi), np.sin(phi), 0.0])
    for i in range(N):
        A[6*i:6*i+3, -1] = m[i] * g * e; rhs[6*i+2] = m[i] * g
    cost = np.zeros(K * E + 1); cost[-1] = -1.0
    res = linprog(cost, A_eq=A, b_eq=rhs, bounds=[(0, None)] * (K * E) + [lam_bounds], method="highs")
    return res.x[-1] if res.status == 0 else None
```

**Caveats** (they matter more than the solver):
- **Contact points.** MuJoCo gives a few points per piece pair. Too few shrink the support polygon (tilt underestimated); penetration
  artefacts inflate it. Rebuild patches geometrically: hull vertices within about 1–2 mm of the contact plane, projected and 2D-intersected.
  Or pool contacts over several steps (Liu & Napp), or scale and cluster (Wang & Hauser).
- **Existence of forces is optimistic.** With friction, forces are not uniquely determined, so the LP can pass a stack that slides or rocks.
  CRA ([Kao et al. 2022](https://doi.org/10.1016/j.cad.2022.103216), [compas_cra](https://github.com/BlockResearchGroup/compas_cra)) adds
  kinematics as an IPOPT nonlinear program, but ships wheels only for CPython 3.9–3.13 (our venv is 3.14) and assumes planar interfaces.
- **Not modelled:** rolling, drop impacts, soft contact. Use the simulator's μ; MuJoCo combines two geoms' friction with `max` by default.
- **Simulator tilts are noisy.** [Nadeau & Kelly](https://arxiv.org/abs/2411.09810) compute directional force robustness (QP plus min-cut).
  On three hand-solved scenes a PyBullet binary search was off by 22–67%; their method was within 1.2%.

## 3. Stability as a training or steering signal

- **Positives only:** StackGen, BrickGPT's data and 6-DoFusion train on settled, stable outcomes and reach about 85% stability unaided.
- **Fast verifier during sampling (the biggest lever):** BrickGPT rollback (24% → 98.8%), StackGen3D best-of-N (45% → 72%), Steerable's
  MCTS, and [Bapst et al. 2019](https://arxiv.org/abs/1904.03177) (MCTS beat model-free agents on hard construction). Our LP can check every
  placement.
- **Condition on a score:** BrickGPT's minimum per-brick score is the closest published scalar. For flow matching, condition on binned
  minimum tilt or tilt-region area with classifier-free guidance ([Guided Flows](https://arxiv.org/abs/2311.13443)).
- **Learned classifier or discriminator:** Paxton's shifted negatives, PhyScene-style guidance,
  [classifier guidance](https://arxiv.org/abs/2105.05233). Keep a hard check afterwards.
- **RL with a simulator reward:** [DDPO](https://arxiv.org/abs/2305.13301), or [Flow-GRPO](https://arxiv.org/abs/2505.05470) for flow
  matching. ClutterGen rewards a stable bonus minus accumulated velocity. Steerable saw over-optimisation, so stop early.
- **Differentiable surrogates:** [Make It Stand](https://doi.org/10.1145/2461912.2461957) (projected centre of mass to a shrunken support
  polygon); [Atlas3D](https://arxiv.org/abs/2405.18515) (differentiable simulation). Our margin `r(φ)/h` is differentiable almost everywhere;
  differentiating through the LP is possible but untested.
- **Multi-direction:** generative papers use binary or minimum scores; masonry uses a load multiplier per direction, Nadeau & Kelly a force
  per direction, UOP-Sim a single 10° tilt. Store the 8-vector plus minimum, mean and area.

## 4. Target-shape and silhouette-conditioned assembly

- **StackGen** conditions on the front silhouette. It is scored by IoU of the *settled* structure averaged over front, side and top views,
  with a collapse scoring 0. Brute-force search matched as well but took more than 6 hours per target.
- **StackGen3D:** three silhouettes, flow matching, best-of-10, a penetration-reducing step (IoU 0.970). **Stack It Up!** scores the
  fraction of sketch relations that hold.
- **Bapst et al. "Silhouette" task** (2D, Unity with Box2D): reward for covering target blocks while avoiding obstacles.
- **O2P2** ([Janner et al. 2019](https://arxiv.org/abs/1812.10972), MuJoCo): match a goal image with the cross-entropy method (5 × 1000
  samples), cost = L2 between predicted and goal object embeddings.
- **Bricks:** [Legolization](https://history.siggraph.org/?p=210389) trades shape fit against force-based stability and strengthens the
  weakest part. Blox-Net scores designs by how recognisable a vision-language model finds them.
- **Shadow art:** [Shadow Art](https://graphics.stanford.edu/~niloy/research/shadowArt/shadowArt_sigA_09.html) (Mitra & Pauly 2009) builds
  a shape consistent with several shadows, minimally deforming conflicting images. [Shadow Art Revisited](https://arxiv.org/abs/2107.14539)
  uses a differentiable-rendering silhouette loss. [Park 2016](http://igs2016.mi.fu-berlin.de/proceedings/fase2016/papers/2.pdf) picks and
  arranges real objects so their shadow matches a target outline: the closest to a "stick bug".
- **Found-object collage:** [3D collage](https://www.microsoft.com/en-us/research/?p=161569) (Gal et al. 2007) fits parts to a target
  surface; objective not read.
- **Overhangs** (bug legs): [Paterson & Zwick](https://www.cs.tau.ac.il/~zwick/papers/overhang-SODA.pdf) show counterweighted multi-block
  layers reach overhang ~n^(1/3), against log n for one block per layer; their balance check is section 2's.
- **Takeaway:** multi-view silhouette IoU *after settling*, collapse = 0, at least two views so the model cannot cheat in depth.

## 5. Pitfalls of simulated stacking data

- **Convex decomposition.** MuJoCo collides each mesh as its convex hull, so concave parts must be split.
  [CoACD](https://arxiv.org/abs/2205.02961) cuts with planes and penalises hulls that change collision behaviour;
  [V-HACD](https://github.com/kmammou/v-hacd) voxelises and is coarser. Artefacts: filled bowl/cup interiors (an invisible lid), bloated
  hulls closing gaps, too many pieces (slow). Check union volume and Hausdorff distance against the mesh.
- **Mass and centre of mass.** PartNet meshes are surfaces and many objects are hollow: solid density misplaces the centre of mass and
  inflates mass, and overlapping hulls double-count volume. MuJoCo warns mass ratios above 1000:1 degrade the solver.
- **Soft contacts and creep in MuJoCo** ([docs](https://mujoco.readthedocs.io/en/latest/modeling.html)). Slow slip inside the friction cone
  is expected. The 4.1.0 defaults (checked locally: Euler, pyramidal cone, impratio 1, solref 0.02, noslip 0) are "unfortunate defaults"
  per the docs. Recommended:

  | setting | value |
  |---|---|
  | integrator | `implicitfast` |
  | `cone`, `impratio` | `elliptic`, `10` |
  | `solref[0]` | 0.004–0.01, at least 2× timestep |
  | `solimp[0]` | 0.95 if needed (halves rest penetration and creep) |
  | `noslip_iterations` | 1–3 (about 2× cost) |

  `multiccd` (several contacts per flat face) is **on by default in 4.1.0**, which I checked. Spawn objects with a small gap. I have not
  verified that `sleep` wakes bodies when gravity rotates.
- **PhysX (Isaac):** TGS solver with at least 8 position iterations, contact offset greater than rest offset
  ([Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/how-to/solver_tuning_physx.html)). Small stacks jitter with few iterations.
- **Success definitions in use:** ClutterGen, speed below a threshold for N consecutive steps. UOP-Sim, windowed pose change then a 10° tilt.
  StackGen, no block below its starting layer. 6-DoFusion, largest displacement over object size. Wang & Hauser, 20 s settle after a 1 cm
  drop. Steerable, nothing moves in 0.1 s. ShapeStacks discards ambiguous runs. Normalise thresholds by size, because creep grows cumulative
  displacement over time.
- **Drops versus placements.** Impacts shift supports; placing with a gap of 1 cm or less is the norm. High random drops are mostly trivial
  or chaotic.

## What this means for our pipeline (ordered by value for effort)

1. **Simulator settings and success rule (a few lines in `sim.py`).** Elliptic cone, impratio 10, implicitfast, `solref` ≈ 0.005, keep
   multiccd, noslip 1–3 in tilt tests only, 2–5 mm spawn gap. "Rested" = speed below a size-normalised threshold for N consecutive steps.
   Judge tilt failure by displacement *rate* during a short hold at each step, so creep does not fail stacks early.
2. **Add the LP tilt label (`max_tilt_tan`) beside the simulator tilt test.** Feed it patches rebuilt from the convex pieces, not raw MuJoCo
   points. Store `tan_lp[8]`, `tan_sim[8]` and a disagreement flag. Use the LP value to start a bisection in the simulator tilt (fewer runs).
   For single-strand towers the closed form must agree: a free test of `analytic_stack_stability`.
3. **Richer stability labels at almost no cost.** Per azimuth: slide or tip, and which interface fails. Per stack: minimum, mean and area of
   the convex tilt region, and LP tilt at μ = 0.4/0.6/0.8. Per interface: patch polygon and the combined centre of mass above it.
4. **Bias sampling.** Use the analytic margin to put about half the trials near the stable/unstable boundary (ShapeStacks is 50/50). Keep
   10–20% random drops. Make hard negatives by perturbing successes (2–15 cm). Add construction by deconstruction for towers.
5. **Render silhouettes now.** Binary front/side/top masks, height, footprint and largest overhang per settled stack, so silhouette
   conditioning later needs no new data.
6. **Realistic mass and centre of mass.** Shell mass (area × thickness) for hollow categories; mass ratio at most about 1000:1 between
   touching objects; record hull vs mesh volume; jitter the centre of mass to label robustness.
7. **Build the generator around a verifier.** Train on settled positives conditioned on binned minimum tilt (classifier-free guidance). Add
   LP-checked rollback or best-of-N at sampling time. Try Flow-GRPO only if time remains.
8. **Avoid:** raw single-point contacts as support polygons, absolute-displacement thresholds, solid-density masses, and treating one
   simulator tilt angle as ground truth.
