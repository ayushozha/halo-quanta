# QUANTA — Learning the Laws of Reality

Team lead: @ayushozha

White Circle Halo Competition · Hugging Face post-training · ft-hf

## A perfect score that vanished

How much physics did a model learn if it changes its answer when someone rearranges a table?

Our development adapter got 256 of 256 questions right in the familiar layout. We paired each count with its label and tested every order. In half of the 24 layouts, the model missed every question. A rule that reads just the first count and checks whether it is below 32 reproduced all 6,144 decisions. That agreement exposes a shortcut sufficient to explain the behavior. It cannot tell us exactly what the network computes.

## What the instrument measured

Storz and colleagues recorded outcomes from two superconducting qubits. We independently calculated the CHSH statistic on their 1,048,576 trials using S = E00 − E01 + E10 + E11. We obtained 2.074724, above the classical local bound of 2. In a separate analysis, the archived readout-corrected state estimate gave 80.44% overlap with its Bell target. Both calculations used recorded data. Neither number measures model performance.

Our question gives the model both stations' joint counts with Alice's setting fixed at 0. It hides Bob's recorded setting and tells the model that matching signs favor 0 while opposite signs favor 1. The answer is a single digit. This is retrospective inference. The model has no ability to signal between the stations or foresee a future measurement.

## A controlled training change

We trained two independent LoRA adapters from the same unmodified base, each on 106,496 real trials. We divided the archive into 4,096-event blocks. Training uses blocks 0–127 and evaluation uses 160–255. Within each block we preserved event order after grouping by setting. The evaluation skips the first 512 events per setting to avoid earlier tasks. We selected the final checkpoint for both arms before scoring.

Each adapter saw 1,536 examples and 98,557 prompt tokens. One used a fixed order. The other saw one of 16 arrangements per example, assigned independently of Bob's setting. We reserved eight orders. Each run used rank 32, alpha 64, learning rate 0.0001, effective batch 16, three epochs, 288 updates and seed 107. No simulation, fitted curve or generated target entered either run.

The evaluator compares the logits for digits 0 and 1 using identical prompts for all models. There is no sorting, arithmetic helper, retry or output repair. We preserved the original predictions before scoring.

## The original test and its limits

At 128 events, fixed-order training passed 7 of 192 groups in every layout. Varied training passed 96. The paired difference was 46.35 percentage points with a 95% percentile interval of 43.75 to 48.44 across 10,000 resamples of the 96 blocks. This interval describes uncertainty over blocks within one archive. It does not quantify training-seed variation.

The base also passed 96 by always picking 1. The varied model passed every setting-0 group and no setting-1 group under the all-orders criterion. On the eight unseen layouts, individual accuracy rose from 58.2% with fixed training to 87.5% with varied training. The sign rule passed all 192 groups.

Although no raw event crossed the split, repeated histograms created 18 exact training-prompt matches for fixed training and 20 for varied training among the 4,608 presentations. We keep this original result visible.

## A separate view of the same study

After seeing the original results we selected the entire 256-event budget for the competition evaluation. Training groups have 16, 64 or 128 events. Each evaluation histogram therefore differs from any training histogram by at least 128 counts in absolute distance summed over bins. All tasks share a prompt template and experimental conditions. A fresh laboratory would be a stronger test.

| Method | Correct presentations | Correct in all orders |
| --- | ---: | ---: |
| Base | 2,303 / 4,608 | 95 / 192 |
| Fixed | 2,210 / 4,608 | 24 / 192 |
| Varied | 3,991 / 4,608 | 90 / 192 |
| Sign rule | 4,608 / 4,608 | 192 / 192 |

The varied adapter answered 99.44% of setting-0 presentations correctly and 73.78% of setting-1 presentations correctly. A shortcut using the first count and its sign label also solved this budget. The evidence supports an improvement in average accuracy, with persistent sensitivity to order. Repeated views and nested budgets are dependent.

**Dedicated evaluation.** Three paired inference runs with batches containing only 256-event examples each produced 2,301 correct base answers and 3,989 correct adapter answers out of 4,608. The base passed 94 groups in every layout and the adapter passed 90. Each arm scored two fewer correct answers than in the original mixed-budget batches. The model weights were unchanged. These are repeated evaluations of one training seed.

## Reproduction and resources

Inside the Halo 1.3.0 image, run `python quanta/experiment.py eval` using the populated competition manifest or supply local `--dataset` and `--checkpoint` directories. Rebuild the data with `python quanta/experiment.py build --archive /data/eth.zip --output /tmp/quanta-data`. Train with `python quanta/experiment.py train --dataset /tmp/quanta-data --arm varied` and repeat with `--arm fixed`. The runner checks hashes and writes outside the checkout.

- [Halo](https://github.com/whitecircle/halo/commit/d18283633f241412d888c2d9a3c3858698be38bd) and [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) supply the trainer and base weights.
- [Storz et al., Nature 2023](https://doi.org/10.1038/s41586-023-05885-0), [ETH archive](https://doi.org/10.3929/ethz-b-000624026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our transformations group events, mask settings, reorder counts and reconstruct aggregate statistics.
- The wider laboratory also uses [Roy et al., Dryad version 433271](https://doi.org/10.5061/dryad.4tmpg4frb), a 141-point excerpt under CC0, and [Metamath ql.mm](https://github.com/metamath/set.mm/blob/4117c0ced28d4395f52d6f28021dbd4e7ee37e20/ql.mm) with [mmverify.py](https://github.com/david-a-wheeler/mmverify.py/blob/63a2aa3815cd5bf67892dbfc7f2048cbb177524c/mmverify.py). On earlier tasks, interpolation beat the adapter and no whole proof passed among 28 attempts.

## Platforms used

One local NVIDIA RTX 5090 Laptop GPU ran the two matched Halo jobs in Docker. The trainer reported 315.7 seconds for fixed training and 326 seconds for varied training. Hugging Face supplied the pinned base. OpenAI Codex assisted with code, checks and documentation. No partner prize is claimed.

## Where the evidence ends

The laboratory simulates interference, teleportation and a hidden-string circuit. Branching worlds illustrate a possible interpretation. These scenes do not establish other universes. The next test should reserve a second apparatus and a new acquisition before model selection. A learned world model that predicts new interventions is a research goal.
