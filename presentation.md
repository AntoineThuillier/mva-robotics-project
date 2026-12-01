---
tags: [robotics, mva, AMP, presentation]
paper: "AMP: Adversarial Motion Priors for Stylized Physics-Based Character Control (Peng, Ma, Abbeel, Levine, Kanazawa, SIGGRAPH 2021)"
duration: 10 min
speakers: Roman Lendormy, Antoine Thuillier
---

# AMP Presentation (10 min)

> [!abstract] The message in one sentence
> The **task** says *what* to do (a simple reward), an **unstructured mocap dataset** says *how* to do it. A learned **discriminator** replaces the hand-written style reward. We reimplemented it (MimicKit/Newton, 4096 humanoids in parallel on one GPU): it works, but **AMP is very sensitive to how clean the mocap is and to how strict D is**.

## Outline and timing

| #   | Part                     | Duration | Cumulative | Who (proposal)                             | Support                                                   |
| --- | ------------------------ | -------- | ---------- | ------------------------------------------ | --------------------------------------------------------- |
| 1   | Problem and context      | 1:30     | 1:30       | Roman                                      | *Context* block                                           |
| 2   | The AMP method           | 2:30     | 4:00       | Roman                                      | Architecture diagram, *Φ(s)* and *Two ingredients* blocks |
| 3   | Our setup                | 2:45     | 6:45       | Antoine                                    | *Setup*, *Training data*, *Tasks* blocks                  |
| 4   | Our results              | 2:00     | 8:45       | Antoine (target heading)- Roman imitation  | PPO vs AMP filmstrip, heading figure, strobe, videos (QR) |
| 5   | Difficulties and lessons | 1:00     | 9:45       | Antoine + Roman( speed on target location) | *Difficulties & limits* block                             |
| 6   | Conclusion               | 0:15     | 10:00      | Antoine                                    | Closing sentence                                          |

> [!tip] Timing rule
> The method must be done by **4:00**, and we must start our results by **6:45**. If we run late, cut first: the details of Φ(s) (part 2), the validation scripts (3.4) and single-clip imitation (4.3).

> [!note] Where the paper's results went
> No separate "paper results" part: we quote the paper's numbers **next to ours** in part 4 (Table 1, Fig. 4, Fig. 5) and its ablations in part 2 (gradient penalty, velocity features).

---

## 1. Problem and context (1:30)

**Goal**: explain why a new way to specify *style* is needed.

- **The problem**: a physically simulated character (torques through PD controllers) must perform a **task** *and* move **naturally**.
- **Hand-written rewards** (symmetry, energy, etc.): the task is solved, but the motion is not natural. Example: our PPO-only policy on Target Location, with a hunched posture (filmstrip a).
- **Tracking / DeepMimic**: excellent quality, but it needs
  - a hand-tuned pose error metric;
  - **synchronization** (phase variable) with *one* clip;
  - a **motion planner** to choose which clip to track when there are many. It scales poorly to large clip datasets.
- **Latent space models**: costly pre-training (300 M samples for the low-level controller), and the style is only enforced **indirectly**: the high-level controller can pick latent codes that produce unnatural motions.
- **The AMP idea**: replace the hand-written style metric with a **learned discriminator** (adversarial imitation, GAIL-style).

> [!quote] Key sentence
> "The goal is not to *replay* a clip, but to adopt the general characteristics of a dataset: its *style*."

---

## 2. The AMP method (2:30)

**Goal**: the audience understands the loop (diagram) and the 3 technical choices that make it stable.

### 2.1 Reward decomposition (30 s)
- $r_t = w^G\, r^G(s_t, a_t, s_{t+1}, g) + w^S\, r^S(s_t, s_{t+1})$, with $w^G = w^S = 0.5$.
- $r^G$ = **what** (simple, task-specific); $r^S$ = **how** (learned, **task-agnostic**).
- Policy $\pi(a \mid s, g)$ trained with **PPO**; actions = **PD targets** at 30 Hz.

### 2.2 The discriminator as a motion prior (1 min)
- Starting point: **GAIL**, but the mocap has **no actions** → *imitation from observations*: D judges **transitions** $(s, s')$, not $(s, a)$ pairs.
- D is trained **jointly** with π, like a GAN: mocap = "real", agent = "fake".
- **No synchronization, no phase, no planner**: D scores similarity to the *whole* dataset. In the paper, skill composition **emerges** (walk then punch, run then roll, gait changes with the target speed).
- **D's observations, $\Phi(s)$**: root linear and angular velocities, local joint rotations and velocities, 3D positions of hands and feet, all in the character's **heading frame**. No task features, so the same prior can serve several tasks. The paper shows that **without velocity features**, a roll turns into a static pose on the ground.

### 2.3 The stability ingredients (1 min)
- **LSGAN** (least squares) instead of cross-entropy: D regresses +1 on mocap, −1 on the agent. No saturated sigmoid, so no vanishing gradient.
  $$\min_D \ \mathbb{E}_{\mathcal{M}}\big[(D-1)^2\big] + \mathbb{E}_{\pi}\big[(D+1)^2\big] + \tfrac{w^{gp}}{2}\, \mathbb{E}_{\mathcal{M}}\big[\lVert \nabla_\phi D(\phi) \rVert^2\big]$$
- **Bounded reward**: $r^S = \max\big[0,\ 1 - \tfrac14 (D-1)^2\big] \in [0, 1]$.
- **Gradient penalty** ($w^{gp} = 10$) on mocap samples: D stays smooth around the data, which keeps the policy from overshooting the data manifold and oscillating. **The most important ingredient** according to the paper's ablations.
- Training: a **replay buffer** of agent transitions (D does not overfit the latest batch), **Reference State Initialization** (episodes start from mocap states) and **early termination** on falls.

> [!quote] Key sentence
> "D does not compare to *one* clip, it learns a distribution of transitions: that is why AMP scales to unstructured datasets."

---

## 3. Our setup (2:45)

**Goal**: show what we **built ourselves**, how each task is defined, and where our setup differs from the paper. This is where the audience sees the real work.

### 3.1 Simulator and character (40 s), Roman
- **MimicKit on Newton** (GPU physics), MuJoCo solver (MuJoCo Warp). MimicKit is the framework released by AMP's first author: we take its **character and mocap clips**, not its AMP.
- **Humanoid**: 15 bodies, 28 actuated DoF (34 values per pose with the root). Actions = PD targets at **30 Hz**, physics at **240 Hz** (paper: Bullet at 1.2 kHz).
- **Massive parallelism**: **4096 humanoids simulated at once on one GPU**, ~22,000 samples/s. 300 M samples ≈ **4 h** per run, where the paper reports 30 to 140 h on 16 CPU cores. This is what made ~25 full runs possible.

### 3.2 Data (40 s), Roman
| Dataset | Clips | Duration | Speed |
|---|---|---|---|
| Walk | 9 | 230 s | 0.6 – 1.5 m/s |
| Run | 47 | 204 s | 1.5 – 4.9 m/s |
| Locomotion | 56 | 434 s | Walk + Run |

- The same datasets as the paper's Table 2.
- The mocap is used for **only two things**: "real" transitions for D, and initial states (RSI: random clip, random time). **No tracking, no labels, no clip selection.**
- We **checked the clips by hand** (played them in Newton): this is how we found the defects of part 5 (frozen neck, feet below the ground).

> Transition: "Roman: … now Antoine will show how we turned this into tasks."

### 3.3 The two task environments (1 min), Antoine
Common to both: 20 s episodes, **early termination** when anything other than the feet touches the ground, RSI, policy observation = character state in its heading frame + goal $g$.

**Target Heading**: run in direction $d^*$ at speed $v^*$.
- Goal $g$ = ($d^*$ in the character's frame, $v^*$), with $v^* \sim \mathcal{U}(1, 5)$ m/s.
- The goal **changes during the episode**: the direction drifts slightly every 0.2–0.5 s, with rare sharp turns and speed changes. The policy must turn and change speed, not just go straight.
- $r^G = \exp\big(-0.25\,(v^* - d^* \cdot v_{\text{com}})^2\big)$, and $0$ when moving backwards.

**Target Location**: reach a point $x^*$ on the ground.
- Goal $g$ = (direction to $x^*$, distance). A new target every 5–10 s, at 0–10 m. The episode fails if the character gets more than 15 m away.
- $r^G = 0.6\,\exp\big(-0.5\,\lVert x^* - x_{\text{root}}\rVert^2\big) + 0.4\, r_{\text{vel}}$, where $r_{\text{vel}}$ rewards a speed of at least $v^*$ towards the target ($r_{\text{vel}} = 1$ within 0.5 m).
- We took the weights from DeepMimic's code (the code that produced the paper's numbers), which differs from the paper's eq. 12 (0.7 / 0.3).

### 3.4 Training and evaluation (25 s), Antoine
- **Reimplemented ourselves** (`rl/`, `amp/`): PPO, discriminator (LSGAN + gradient penalty), replay buffer, $\Phi(s)$, both environments, evaluation.
- π, V and D: MLPs 1024–512 ReLU. One iteration = 4096 envs × 32 steps = **131k samples** (paper: 4096). Budget: 300 M samples (Heading), 200 M (Location).
- **Evaluation** with the paper's protocol: 32 episodes of 20 s, normalized task return (Table 1); speed reached vs target speed (Fig. 4); DTW pose error for imitation (Table 3).
- **Validation brick by brick**: one script per component (Φ features, environment with dummy policies, our PPO vs MimicKit's), before any long run.

---

## 4. Our results (2:00)

**Goal**: we reproduce the paper's qualitative trends, and we can explain the quantitative gaps. Quote the paper's numbers next to ours.

### 4.1 PPO only vs AMP (30 s), Target Location filmstrip
- **PPO only**: best task return (0.72) but hunched, unnatural posture.
- **AMP Locomotion**: slightly lower return (0.54; paper 0.63, our curve is still rising at 200 M) but **upright, mocap-like gait**.
- → Same message as the paper's Fig. 5: **same task, very different motion quality**.

### 4.2 Style depends on the dataset (1 min), Target Heading (paper Fig. 4)
| Normalized task return | Paper (Table 1) | Ours (series 6) |
|---|---|---|
| Walk | 0.46 | 0.45 |
| Run | 0.63 | 0.86 |
| Locomotion | 0.90 | 0.86 |
| PPO only | – | 0.93 |

- **Walk plateaus at ~1.1 m/s** whatever the target speed: style wins over the task. Same conclusion as the paper.
- **Run and Locomotion follow** $v^*$ from 1 to 5 m/s.
- **Gap on Run** (0.86 vs 0.63): in the paper, Run **refuses to go slowly** (speed floor ≈ 2.8 m/s). In ours, the floor is absent (series 6) or low (≈ 1.5 m/s with a more trained D, series 7). Our explanation: **our D is less strict** than the paper's, because we multiplied the policy step size by 12.5 to compensate for 32× larger iterations, but not D's. A lenient D accepts "shuffling" at the right speed.
- Strobe figure: at $v^* = 4$ m/s, a different gait for each dataset (forced walk vs real run).

> [!warning] Methodology point to mention
> The task return **barely sees style concessions** ($r^G$ is flat near the target): look at the **speed reached** and the **gait** (videos), not only the number.

### 4.3 Single-clip imitation (30 s, cut if late)
- Reward = $r^S$ only, no tracking term.
- DTW pose error (32 episodes): back-flip **0.145 m** (paper 0.150) but **8 falls out of 32**; cartwheel 0.236 m (paper 0.067). MimicKit's AMP gets 0.073 m on the back-flip: our version still falls short on acrobatic motions.
- **Preliminary** results (one config, few seeds): present them as such, with the videos.

---

## 5. Difficulties and lessons (1:00)

**Goal**: show that we understand *why* AMP breaks, not only *that* it breaks.

1. **D takes a shortcut on a data artifact** (the most important one): in the 47 Run clips, **the neck is exactly 0**. D's input was normalized on mocap only → standard deviation at its floor → 1–2° of neck motion in the agent gives ±10 at D's input. D has a perfect cue that the agent cannot erase: **$r^S$ collapses** (≈ 0.05).
   *Fix*: normalize D's input on agent + mocap (as MimicKit does, **not described in the paper**) → stable $r^S$ (0.36–0.48).
2. **Mocap below the ground**: the Run clips' feet are 2 to 3 cm under the floor → the character jumps at the start of each episode. *Fix*: shift each clip vertically to the contact height.
3. **The paper's hyperparameters do not transfer**: with the paper's policy step size (4e-6) and our large batches, **no task is learned in 300 M** samples → we use MimicKit's (5e-5). Side effect: a relatively less strict D (see 4.2).
4. **Target Location**: with a fixed $v^* = 1$ m/s, the character never runs (running earns nothing). *Fix*: $v^*(d) = \mathrm{clip}(0.5\,d,\ 1,\ 3)$ m/s → somewhat faster (+0.25 to +0.3 m/s), but style still holds it back.

> [!quote] Lessons to remember
> - AMP **depends on clean mocap**: D exploits the smallest defect, so you must check your data by hand.
> - The task/style trade-off is set by $w^G$, $w^S$ **and by how strict D is**, which is not tuned directly.
> - The mocap must **cover every gait** the task asks for.

---

## 6. Conclusion (0:15)

- AMP decouples **what** (task) from **how** (style), with no planner and no tracking.
- Our reimplementation reproduces the trends (style comes from the data, AMP vs PPO), on GPU in a few hours.
- It also shows its weak points: **mocap quality** and **the balance between D and the policy**.
- "The videos are behind the QR code. Thank you!"

---

## Numbers to know by heart

| | Value |
|---|---|
| Reward weights | $w^G = w^S = 0.5$ |
| Gradient penalty | $w^{gp} = 10$ |
| Control / physics | 30 Hz / 240 Hz (paper: 1.2 kHz Bullet) |
| Parallel envs | 4096, ~22,000 samples/s |
| Iteration | 4096 envs × 32 steps = 131k samples (paper: 4096) |
| Budget | 300 M samples (Heading), 200 M (Location), ≈ 4 h per run |
| Datasets | Walk 9 clips / 230 s, Run 47 / 204 s, Locomotion 56 / 434 s |
| Heading goal | $v^* \sim \mathcal{U}(1, 5)$ m/s, direction drifting during the episode |
| Location goal | new target every 5–10 s, at 0–10 m, failure beyond 15 m |
| Heading (ours, series 6) | Walk 0.45, Run 0.86, Loco 0.86, PPO 0.93 |
| Location | AMP Loco 0.54 (paper 0.63), PPO 0.72 |

## Likely questions and answers

- **Why transitions $(s, s')$ and not states?** A single state says nothing about dynamics (velocity, rhythm); and the mocap has no actions, so no $(s, a)$.
- **Why LSGAN?** The cross-entropy sigmoid saturates when D wins, and the reward gradient vanishes. LSGAN keeps a signal and minimizes a Pearson χ² divergence.
- **Difference with GAIL?** GAIL = pure imitation from $(s, a)$. AMP = states only + a task reward + stabilization choices (LSGAN, GP, Φ, bounded reward), and a **task-agnostic** prior.
- **What did you reuse from MimicKit and what did you write?** From MimicKit: the simulator wrapper, the character and the clips. Written by us: PPO, D, the replay buffer, Φ, both task environments and the evaluation. We compared our PPO to MimicKit's brick by brick.
- **Why does PPO alone get a better task return?** It optimizes $r^G$ only; AMP gives up part of the task for style. The return alone does not measure motion quality.
- **Why does your Run differ from the paper?** How strict D is (D's step size not scaled up, fewer gradient steps per sample, agent + mocap normalization). Hypothesis tested by series 8 (D step size × 12.5); one seed per series, to be confirmed.
- **Why is your simulation different from the paper's?** Newton at 240 Hz vs Bullet at 1.2 kHz, and MimicKit's character: numbers are comparable in trend, not exactly.
- **Mode collapse?** Yes, a known limit: on a large dataset, the policy may imitate only part of the clips (e.g. Walk ignoring the target speeds).
- **How do you measure style?** No simple numerical metric: $r^S$ depends on D and cannot be compared across runs. The paper uses the DTW pose error in single-clip imitation, otherwise videos.

## Split and transitions

- **Roman** (parts 1, 2, 3.1–3.2, ≈ 5:20): end with "… now Antoine will show how we turned this into tasks."
- **Antoine** (parts 3.3–6, ≈ 4:40): open with "We built two task environments…".
- Rehearse with a timer: aim for 9:30 to keep a margin.
