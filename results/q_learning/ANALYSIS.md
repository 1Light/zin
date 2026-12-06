# Value-based agents on Atari Assault: SARSA (M1), DQN (M2) and Double DQN

This document covers the value-based part of the project proposal: the classical baseline **M1** (linear SARSA on RAM),
the deep model **M2** (DQN with the Nature CNN), the **Double DQN** extension, their tuning, ablations and error analysis,
and the comparison with the PPO agent (M3). All numbers are produced by `python -m src.analysis` from the files in
`results/` (`summary.json`, `runs.csv`); how to reproduce each run is in the [README](../../README.md).

## 1. Protocol

Everything follows the proposal; deviations are listed in Section 8.

| | |
|---|---|
| Environment | `ALE/Assault-v5`, 7 actions, frame skip 4, sticky actions 0.25, 108k-frame cap |
| Budget | 2M agent steps (8M frames) per run, same as PPO |
| Seeds | training 0–4 (5 seeds per configuration, 3 per ablation) |
| Validation | env seeds 1000–1009, 10 episodes every 100k steps, ε = 0.01 |
| Test | env seeds 9000–9029, 30 episodes per agent, ε = 0.01, run once after all choices were frozen |
| Primary metric | mean test score of the **final** agent (end of budget) |
| Secondary | validation AUC (area under the validation curve divided by the step range, in score units), human-normalized score (random 222.4, human 1,496, Mnih et al. 2015) |
| Statistics | mean of per-seed means; 95% hierarchical bootstrap CI (resample seeds, then episodes within each seed; same as the PPO section of the report); sample std across seeds; IQM over all 150 test episodes; paired per-seed differences for A/B comparisons |
| Tuning | 25% budget (500k steps), 2 seeds (0, 1), 8 configurations per model (same as PPO), selection on the mean of the last 3 validation points |

**Pixel pipeline (DQN):** grayscale, 84×84, max over the last 2 frames, up to 30 no-op starts, stack of 4 frames,
sign-clipped rewards for training, game over (not life loss) as terminal.
**RAM pipeline (SARSA):** 128 RAM bytes after each 4-frame step, sign-clipped rewards, game over as terminal.

## 2. Models

**M1 – linear SARSA** (`src/sarsa/main.py`). Q(s, a) = wₐ·φ(s) with a bias, online semi-gradient SARSA (no replay,
no target): the target is r + γ Q(s′, a′) with a′ the ε-greedy action the agent actually takes next, so SARSA learns
the value of its own exploring policy (on-policy). The step is normalised by ‖φ‖² (NLMS), which keeps the update stable
across feature sets of very different scale. Feature sets from the proposal: `bytes` (RAM / 255), `bits`
(1,024 binary features), `deltas` (bytes + one-step byte differences). ε decays linearly from 1 to 0.01.

**M2 – DQN** (`src/dqn/main.py`). Nature CNN (3 conv + 512 FC), replay buffer 100k, Adam lr 1e-4, batch 32,
one update every 4 steps after 50k warm-up steps, Huber loss, gradient clipping at 10, hard target update every 10k steps,
ε 1 → 0.01 over 250k steps.

**Double DQN** (`--double`). The only change is the target: the online network selects the next action and the target
network evaluates it, y = r + γ Q_target(s′, argmaxₐ Q_online(s′, a)). Everything else, including the tuned
hyperparameters, is shared with DQN, so the comparison changes exactly one factor.

## 3. Tuning

**M1** (the four hyperparameters named in the proposal: learning rate α, ε decay length, discount γ, feature set;
8 configs × 2 seeds × 500k steps). The 8 configurations form an L8 orthogonal array: every level of every factor is
paired equally often with every level of the others, so each main effect is estimated from all 8 runs. Feature set has
three levels, so `bytes` fills the fourth slot of the 4-level column and appears in 4 configurations.

| features | α | ε decay | γ | validation | seed 0 | seed 1 |
|---|---:|---:|---:|---:|---:|---:|
| **bytes** | **0.01** | **100k** | **0.95** | **412.3** | 398.3 | 426.3 |
| deltas | 0.01 | 250k | 0.95 | 403.2 | 388.5 | 417.9 |
| bits | 0.01 | 100k | 0.99 | 397.6 | 391.3 | 403.9 |
| deltas | 0.1 | 100k | 0.99 | 396.9 | 392.7 | 401.1 |
| bits | 0.1 | 250k | 0.95 | 299.6 | 275.8 | 323.4 |
| bytes | 0.1 | 100k | 0.95 | 293.0 | 307.3 | 278.6 |
| bytes | 0.1 | 250k | 0.99 | 282.8 | 273.0 | 292.6 |
| bytes | 0.01 | 250k | 0.99 | 243.2 | 270.9 | 215.6 |

Main effects (mean of the configurations at each level): ε decay 100k vs 250k **+68**, α 0.01 vs 0.1 **+46**,
γ 0.95 vs 0.99 +22; feature set: deltas 400, bits 349, bytes 308. The top four configurations are within 16 points of each
other, about the seed-to-seed spread, so the choice among them is within noise. The selection rule (best configuration)
picked `bytes` even though `deltas` has the best average; the feature average for `bytes` is pulled down by its two
worst configurations, both with the long ε decay. A short exploration phase and a small step size matter more than
the feature set.

**M2** (2^(4−1) fractional factorial over the four hyperparameters named in the proposal, 8 configs × 2 seeds, 500k steps):

| lr | ε decay | target period | replay | validation | seed 0 | seed 1 |
|---|---:|---:|---:|---:|---:|---:|
| **1e-4** | **250k** | **10k** | **100k** | **781.0** | 768.1 | 793.9 |
| 1e-4 | 100k | 10k | 50k | 719.1 | 702.7 | 735.6 |
| 2.5e-4 | 250k | 2k | 100k | 710.0 | 734.4 | 685.6 |
| 1e-4 | 100k | 2k | 100k | 700.2 | 638.3 | 762.1 |
| 2.5e-4 | 100k | 10k | 100k | 671.6 | 669.8 | 673.3 |
| 2.5e-4 | 250k | 10k | 50k | 654.2 | 691.4 | 617.0 |
| 1e-4 | 250k | 2k | 50k | 652.5 | 653.7 | 651.3 |
| 2.5e-4 | 100k | 2k | 50k | 608.6 | 620.5 | 596.6 |

The configuration with the smaller learning rate, longer exploration, slower target updates and larger buffer won on both
seeds (the levels closest to the Nature-DQN settings of Mnih et al. 2015, which use RMSProp 2.5e-4, a 1M buffer, target
updates every 10k parameter updates and ε → 0.1 over 1M frames). Main effects (mean validation of the four configs at each level):
replay 100k vs 50k +57, lr 1e-4 vs 2.5e-4 +52, target period 10k vs 2k +39, ε decay 250k vs 100k +25 –
DQN is sensitive to the target period, as the proposal expected, but replay size and learning rate matter at least as much.
The final 5-seed runs use this configuration (they were already trained with it, so no retraining was needed).

## 4. Main results (test seeds 9000–9029, 5 seeds × 30 episodes)

| agent | mean [95% CI] | IQM | median | std over seeds | human-norm. | val. AUC | train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| random | 238.0 [218, 258] | 233.6 | 231 | – | 0.01 | – | – |
| M1 SARSA (final) | 417.9 [388, 447] | 418.3 | 420 | 33.0 | 0.15 | 394.0 | 12 min (CPU) |
| M2 DQN (final) | **927.4** [865, 1013] | 889.5 | 881 | 88.4 | 0.55 | 774.0 | 154 min |
| Double DQN (final) | 887.6 [828, 943] | 863.7 | 865 | 63.1 | 0.52 | 772.0 | 171 min |
| DQN, life loss as terminal (final)² | **1346.5** [1190, 1502] | 1307.4 | 1290 | 185.3 | 0.88 | 1015.9 | 224 min |
| M1 SARSA (best val. ckpt) | 430.9 [410, 453] | 422.8 | 420 | 20.1 | 0.16 | – | – |
| M2 DQN (best val. ckpt) | 977.0 [870, 1078] | 918.5 | 912 | 123.7 | 0.59 | – | – |
| Double DQN (best val. ckpt) | 976.4 [891, 1058] | 920.0 | 891 | 96.6 | 0.59 | – | – |
| DQN, life loss as terminal (best val. ckpt)² | 1713.4 [1438, 1990] | 1638.9 | 1626 | 339.3 | 1.17 | – | – |
| M3 PPO (best val. ckpt, greedy)¹ | 1397.7 [1162, 1627] | 1256.2 | 1190 | 280.3 | 0.92 | 917.2 | – |

¹ From `results/ppo/testing/ppo_test_results.json`; see Section 8 for the differences in its evaluation.
² Uses the game's life counter during learning (Section 5); seeds 0–2 were first trained as an ablation, seeds 3–4 added
afterwards with the same code and settings.
DQN/DDQN train time is wall-clock on one shared A100 (5 runs per GPU). The random policy is one set of 30 episodes, so its
CI is over episodes.

![test scores](test_scores.png)
![learning curves](learning_curves.png)

*Learning curves: mean validation score across seeds, band = min–max over seeds.*

**Paired comparisons** (same seeds, per-seed difference, 95% bootstrap CI):

| comparison | mean difference | 95% CI | per seed (0…4) |
|---|---:|---:|---|
| DDQN − DQN, final | −39.9 | [−144, 47] | −126, +52, −213, +46, +41 |
| DDQN − DQN, best ckpt | −0.6 | [−108, 107] | −173, +128, −11, −92, +145 |
| DDQN − DQN, validation AUC | −2.0 | [−25, 21] | −40, −21, −3, +33, +22 |
| life-loss DQN − DQN, final | **+419.1** | [210, 601] | +603, +673, +21, +414, +385 |
| life-loss DQN − DQN, best ckpt | +736.5 | [425, 1084] | +508, +1350, +861, +198, +765 |
| life-loss DQN − DQN, validation AUC | +241.9 | [189, 292] | +211, +280, +323, +245, +151 |

Findings:

1. **Ranking: PPO ≈ life-loss DQN > DQN ≈ Double DQN ≫ SARSA > random.** DQN reaches 0.55 human-normalized at 4% of the Nature-DQN budget
   (Mnih et al. report 3,359 after 50M steps). SARSA is 180 points above random and very consistent across seeds
   (std 33), but its curve is flat from the first validation point on: it finds one simple policy within 100k steps
   and never improves on it (Section 6.1).
2. **Double DQN does not change the score.** All three paired CIs contain 0; the per-seed differences flip sign.
   We cannot detect an effect of Double DQN on score with 5 seeds.
3. **Double DQN does fix what it is designed to fix** – Q-value overestimation (Section 6.2).
4. **Checkpoint selection on validation adds ~10–90 points**, but the gain is noisy (10 validation episodes per
   checkpoint), so the primary metric stays the final agent, as defined in the proposal.
5. **Against the proposal's expectations:** PPO was expected to be less sample-efficient than DQN (no replay), but at
   2M steps it is better than game-over-only DQN on both the final score and the area under the validation curve
   (917 vs 774). With life loss as terminal, DQN closes the gap (1,346.5 final, AUC 1,016).
6. **Life loss as terminal is the best value-based agent.** The proposal lists the episode boundary as a design choice
   evaluated on validation; on validation it beats game-over-only DQN on all five seeds (+242 AUC), and on test by
   +419 (every seed positive). It is reported as its own agent next to the game-over-only DQN, which remains the
   baseline that does not use the game's life counter (Section 5).

## 5. Ablations (DQN, 3 seeds × 2M steps, one factor at a time)

Each ablation changes one setting of the tuned DQN and is trained on seeds 0–2 with everything else fixed. The
reference is the main DQN on the same seeds (final 955.5, best ckpt 962.0, validation AUC 784.2). Differences are paired by
seed. With 3 seeds the bootstrap CI only has 3 points to resample, so the per-seed values matter more than the interval.
Life loss as terminal was later extended to five seeds (it is also reported as its own agent in Section 4); its row uses
all five seeds and is compared with DQN on the same five.

| ablation | final mean [95% CI] | best ckpt | val. AUC | Δ final vs DQN (per seed 0,1,2) | Δ AUC vs DQN (per seed) | overheat deaths | episode length |
|---|---:|---:|---:|---|---|---:|---:|
| DQN (reference, seeds 0–2) | 955.5 | 962.0 | 784.2 | – | – | 83% | 935 |
| no target network (`--target_update_every 1`) | 189.9 [5, 348] | 255.7 | 108.9 | **−765.6** (−911, −658, −728) | −675 (−794, −542, −689) | 76% | 561 |
| life loss = terminal (`--life_loss_terminal`), 5 seeds | **1346.5** [1190, 1502] | **1713.4** | **1015.9** | **+419.1** (+603, +673, +21, +414, +385) | +242 (+211, +280, +323, +245, +151) | 83% | 1456 |
| RAM input, MLP (`--ram`) | 375.6 [315, 452] | 403.6 | 339.1 | **−579.9** (−459, −551, −730) | −445 (−440, −447, −448) | 74% | 834 |

![ablation curves](ablation_curves.png)

*Validation curves of the ablations; the `dqn` line is the 5-seed main run, the ablations are 3 seeds; band = min–max.*

1. **The target network is essential.** Without it (the target is the online network, synchronised every update) Q-learning
   with bootstrapping and a deep network diverges, the "deadly triad". On seed 0 the mean Q-value grows to 2·10¹⁶
   (true discounted returns are ≈ 4) and the policy collapses to one action (LEFTFIRE in 9,637 of 9,714 test steps, score 4).
   Seed 1 also diverges (Q ≈ 10¹⁵) but keeps a mixed policy (score 214). Seed 2 spikes to 3·10¹⁰ at 280k steps and
   recovers to Q ≈ 10, but its validation curve swings between 0 and 330 for the whole run. All three seeds are worse
   than DQN on every metric. This is the largest effect in the project.
2. **Treating a life loss as terminal helps a lot: +419 on the final agent and +242 on the AUC, better on every one of
   five seeds for both.** Final scores: 1518, 1545, 1100, 1274, 1295. Best checkpoints: 1518, 2146, 1941, 1286, 1676. The
   curves split from DQN after ~0.6M steps and keep rising while DQN flattens (validation at 0.5/1/1.5/2M: 708, 1053,
   1246, 1316 vs 765, 798, 806, 990). The effect is not "fewer overheats": the share of overheat deaths is about the same
   (83% vs 86%). Instead the agent survives longer per life (median first life 448 vs 210 steps; episodes 1,456 vs 914;
   mean wave 5.2 vs 4.3) and uses fewer side shots (7.7% vs 15.8%). A zero bootstrap at life loss gives a direct,
   dense penalty for dying, which game-over-only termination spreads over ~4 lives and discounts away: its predicted Q
   falls by 40% in the last ~30 steps before a non-final death, against 7% for DQN.
   This is the standard DQN trick (Mnih et al. 2015). Machado et al. (2018) recommend against it because it uses
   game-specific information; our proposal instead lists the episode boundary as a design choice to be evaluated on
   validation (and its ablation table reads "life-loss terminal on → off"). We therefore report it as its own agent
   next to game-over-only DQN. With it, DQN's score (1,346.5 final, 1,713.4 best) is level with or above PPO's
   (1,397.7 best ckpt), and PPO runs without life-loss termination (`terminal_on_life_loss=False` in
   `src/common/environment.py`), so the PPO > DQN ranking depends on this choice.
3. **Pixels beat RAM for the deep agent: −580.** The same DQN with an MLP (one hidden layer of 512) on the 128 RAM bytes
   (×4 stacked) is stuck around 300–450 from the first 100k steps (curve is flat). The RAM holds all the game state, so this
   is not missing information. More likely the raw bytes (positions, counters, flags packed into the same integers) are
   much harder to learn from than the CNN's spatially structured input.
4. **Capacity does not help on RAM.** This is the control the proposal asks for: the MLP-RAM DQN against M1 (linear SARSA)
   on the same input. The MLP is *not* better: −44 on the final score (+82, −115, −99 on seeds 0–2) and −55 on the
   validation AUC (lower on all three seeds). With RAM input, a nonlinear network gains nothing over a linear model,
   while switching the input to pixels (MLP-RAM → CNN-pixels) gains +580. In our setting the input representation,
   not model capacity, separates the classical baseline from DQN. (The two RAM agents also differ in algorithm: SARSA
   learns online and on-policy, DQN from replay; this comparison cannot separate that from capacity.)

Sticky-action ablation (no retraining; final agents evaluated with `repeat_action_probability = 0`):

| agent | sticky 0.25 | sticky 0 | paired diff [95% CI] |
|---|---:|---:|---:|
| SARSA | 417.9 | 428.3 | +10.4 [−2, 23] |
| DQN | 927.4 | 934.9 | +7.5 [−34, 49] |
| Double DQN | 887.6 | 899.6 | +12.0 [−55, 79] |
| DQN, life loss as terminal | 1346.5 | 1287.9 | −58.6 [−135, 18] |

Removing sticky actions changes nothing within noise: the policies do not exploit determinism, and they do not
depend on the extra stochasticity either.

## 6. Error analysis

### 6.1 SARSA: one fixed policy, fire upward

Every final SARSA agent plays the same simple policy, firing upward (`UP`) almost all the time
(from the per-episode `action_counts`):

| seed | UP share | other actions used | test score |
|---|---:|---|---:|
| 0 | 75% | RIGHTFIRE 11%, FIRE 10% | 373.8 |
| 1 | 88% | NOOP 11% | 436.1 |
| 2 | 94% | NOOP 5% | 449.4 |
| 3 | 91% | small amounts of all | 392.0 |
| 4 | 98% | LEFTFIRE 2% | 438.2 |

The validation curve is flat from the first point (≈ 400 at 100k steps), so SARSA finds this policy during the
exploration phase and never leaves it. Standing still and firing upward hits drones that pass overhead, which is why
it beats random (+180), but it overheats the cannon quickly: 82% of lives are lost to overheating (Section 6.3), the
first after a median of 149 steps, and episodes end in wave 2–3.

The learned weights are almost identical across seeds: `python -m src.sarsa.main inspect` ranks the same five RAM bytes
first for all five seeds (`ram[66]`, `ram[55]`, `ram[56]`, `ram[54]`, `ram[67]`, with weights within 2% of each other), and
all but `ram[67]` favour UP. The seeds only change exploration and the environment, so a linear model on scaled bytes
converges to the same solution every time; this is why SARSA has the smallest seed spread of all agents (std 33).
Q(s, a) = wₐ·φ(s) can only make the greedy action depend on the state through linear functions of the raw bytes,
and the information needed to play well (positions of enemies relative to the cannon, heat close to the limit) is not
linear in those bytes. This is the limitation the proposal predicted for M1.

![SARSA: fire-up policy](media/sarsa_final_up_spam.gif)

*SARSA seed 2, test seed 9000: 609 points, UP in 623 of 694 steps; all four lives are lost to overheating.*

### 6.2 Q-value overestimation (DQN vs Double DQN)

For every test step we store the predicted Q(s, a) of the action taken and the realized discounted return of the
clipped rewards that followed (γ = 0.99, to the end of the episode), i.e. the quantity Q is trained to predict.

| agent | predicted Q | realized return | overestimation |
|---|---:|---:|---:|
| DQN | 6.41 | 4.25 | **+2.16 (+51%)** |
| Double DQN | 5.30 | 4.30 | **+1.00 (+23%)** |

![overestimation](overestimation.png)

DQN overestimates on all 150 of its test episodes, Double DQN on 147; Double DQN halves the bias, and the gap opens early
in training and keeps growing (left panel). The score is unchanged (Section 4). A likely explanation is that the bias is
similar across actions, so it shifts all Q-values without changing which action is greedy; we did not test this directly.

### 6.3 Why do the agents lose lives?

A life loss is labelled **overheat** if the heat bar on screen (row 196, 8–64 px wide) was full (≥ 60 px) at some
point in the 40 steps before the life counter drops (restricted to the current life), otherwise **enemy**.
The rule was checked on recorded frames: overheats show the bar filling red, the cannon exploding, and the bar resetting.

| agent | lives lost | to overheating | to enemies |
|---|---:|---:|---:|
| SARSA | 600 | **489 (82%)** | 111 |
| DQN | 600 | **518 (86%)** | 82 |
| Double DQN | 600 | **498 (83%)** | 102 |
| DQN, life loss as terminal | 600 | **499 (83%)** | 101 |

Share of overheating by life: SARSA 87% / 85% / 81% / 74%, DQN 97% / 93% / 80% / 75%, DDQN 95% / 91% / 81% / 65%, life-loss DQN
87% / 83% / 78% / 84% for lives 1–4. The first life is lost after a median of ~150 steps for SARSA and ~210 for DQN, almost always to overheating.

![error analysis](error_analysis.png)

![overheat death](media/fail_overheat_death.gif) ![enemy death](media/fail_enemy_death.gif)

*Left: overheat death (heat bar fills red, cannon explodes). Right: enemy hit.
The full-screen pink/blue frames in the GIFs are the game's own death flash.*

**The dominant failure mode is not enemies but the heat mechanic, for every value-based agent.** Score is almost a
linear function of survival (correlation between episode length and score 0.93 for DQN, 0.89 for DDQN, 0.71 for
SARSA), so learning to stop firing before the bar fills is the main lever for a better agent. The overheat penalty
arrives only as a lost life tens of steps after the shots that caused it, and with game over as the only terminal
signal the agent never receives an explicit penalty for it – which motivates the life-loss-terminal ablation in Section 5.

### 6.4 Score by wave reached

`ram[104]` increments every 10 kills (~210 points), exactly when the enemy colours change, so wave = `ram[104] + 1`.

| wave | DQN episodes | DQN mean score | DDQN episodes | DDQN mean score |
|---:|---:|---:|---:|---:|
| 2 | 1 | 231 | 1 | 420 |
| 3 | 7 | 609 | 17 | 616 |
| 4 | 89 | 832 | 84 | 822 |
| 5 | 49 | 1101 | 47 | 1098 |
| 6 | 4 | 1654 | 1 | 1605 |

![score by wave](score_by_wave.png)

Deep agents typically die in wave 4–5. SARSA episodes end in wave 1 (5), 2 (69), 3 (75) or 4 (1); mean wave 2.5.

### 6.5 Actions

![action distribution](action_distribution.png)

DQN and DDQN use all seven actions; movement (RIGHT/LEFT ≈ 19% each) and upward fire (UP ≈ 20%) dominate, and the
side shots (RIGHTFIRE/LEFTFIRE), which heat the cannon fastest, are used least (7–9%).
SARSA uses UP in 89% of its steps (Section 6.1) and almost never moves.

### 6.6 Example episodes

| | |
|---|---|
| ![DQN best](media/dqn_best_episode_1678.gif) | ![DQN worst](media/dqn_worst_episode_735.gif) |
| DQN seed 2, env 9019: 1,678 points, wave 6 (first 1,200 steps) | DQN seed 2, env 9003: 735 points, four overheat deaths |

Double DQN's best episode: [`media/ddqn_best_episode_1605.gif`](media/ddqn_best_episode_1605.gif).
Any episode can be replayed with `python -m src.dqn.main watch <checkpoint> --seed <env seed> --video out.gif`
(`src.sarsa.main watch` for SARSA).

## 7. Variance across seeds

Across training seeds the final DQN agents span 860–1080 (std 88), Double DQN 789–952 (std 63) and SARSA 374–449
(std 33); per-seed values are in `summary.json` and `runs.csv`. Within one agent, the 30 test episodes have a std of
70–290, so the 5-seed mean is the right unit of comparison and the CIs above resample seeds first.

## 8. Deviations and limitations

* **M1 is SARSA, not Q-learning.** The proposal's model table lists M1 as "linear Q-learning, ε-greedy". The team
  replaced it with linear SARSA (on-policy) for the report; everything else in the M1 protocol (RAM features, the four
  tuned hyperparameters, tuning budget, 5 seeds, test protocol) follows the proposal.
* **Episode boundary.** An earlier version of this report said the proposal excludes life loss as terminal; it does
  not. The proposal lists it as a design choice evaluated on validation. Life-loss DQN was first run as an ablation
  (seeds 0–2), and its test scores were seen before it was extended to five seeds and reported as its own agent.
  Its selection rests on validation alone (higher on every seed), but this order of events should be stated.
  Seeds 3–4 ran two per GPU, so their wall-clock time (82 min) is not comparable with the other runs.
* **PPO is not evaluated exactly like M1/M2.** The PPO numbers come from the best-validation checkpoint with greedy
  (argmax) actions, while the proposal specifies sampling from π; and the shared PPO environment
  (`src/common/environment.py`) uses ALE frame skipping without the max over the last two frames and without no-op
  starts, while the proposal and the DQN pipeline use both. Part of the PPO–DQN gap may therefore come from evaluation
  and preprocessing rather than the algorithm. **Action for the PPO owner:** either re-evaluate PPO with sampling and the
  proposal preprocessing, or state these differences in the report. We compare DQN best-checkpoint (977) with
  PPO best-checkpoint (1,398) for the closest like-for-like.
* **Human-normalized score.** We use the Mnih et al. (2015) references named in the proposal (random 222.4, human 1,496).
  The PPO section of the report draft uses a human score of 742.0, which gives a different scale.
* **Tuning budget** is equal: 8 configurations × 2 seeds × 500k steps for M1, M2 and PPO. Each design tests two levels per
  numeric hyperparameter. Replay size was only tested at 50k/100k because of memory.
* **Death-cause labels are heuristic** (screen heat bar), validated on a handful of recorded deaths, not on every one.
  The wave counter `ram[104]` was identified empirically.
* **Non-determinism.** Seeds fix the network initialisation, ε-greedy draws and environment, but cuDNN kernels on GPU are
  not bit-for-bit deterministic, so re-running a DQN seed reproduces the curve only approximately. SARSA (CPU) runs are
  deterministic: re-evaluating the SARSA checkpoints reproduced every test score exactly.
* **Commit hashes.** The 5-seed DQN/DDQN runs were trained before the code was first committed, with the same
  algorithm; their rows in `runs.csv` say so. The branch history was later rewritten (commit messages only), so the
  hashes recorded in the run configs map to the current history as follows (`-dirty` means uncommitted edits at training
  time; for the SARSA runs, the training code is the same as in `85c6dde`, which also adds the death-cause labels used at
  evaluation):

  | recorded in `config.json` | runs | current commit |
  |---|---|---|
  | `dadf1fe` | DQN tuning | `be847c9` |
  | `9790592-dirty` | DQN ablations: no target network, life-loss terminal | `5ee79b6` |
  | `7afdd55` | DQN ablation: RAM input | `cd03a13` |
  | `7e9a467-dirty` | SARSA tuning and final runs | `85c6dde` |
* **Checkpoints** are git-ignored (`checkpoints/`), as for the PPO runs; they are kept on the cluster.

## 9. Files

| file | content |
|---|---|
| `results/q_learning/summary.json` | all tables above: per-agent stats, paired comparisons, death causes, waves, Q bias |
| `results/q_learning/runs.csv` | experiment log: one row per run (tuning, final, ablation) with config, commit, validation and test scores |
| `results/{sarsa,dqn}/<run>/config.json` | full config of each run |
| `results/{sarsa,dqn}/<run>/train.json` | episode returns, TD error / loss, mean Q, ε, validation curve |
| `results/{sarsa,dqn}/<run>/test_*.json` | 30 test episodes: score, length, wave, actions, life losses + causes (DQN also Q vs return traces) |
| `results/{sarsa,dqn}/best_config.json` | tuning tables and selected configuration |
| `results/q_learning/random_test.json` | random policy on the test seeds |
| `results/q_learning/*.png`, `media/*.gif` | figures and recorded episodes |
| `results/q_learning/report_figures/` | the figures used in the LaTeX report |
