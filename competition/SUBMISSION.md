# QUANTA — Learning the Laws of Reality

**ft-hf** · Qwen/Qwen3-0.6B · Team lead: @ayushozha

Public fork branch `quanta-real` · No partner track

## What changed

We trained a LoRA adapter with Halo on measured ETH Bell records. The task is to recover a masked setting from labeled joint counts. Varying the order during training tests whether a model can read the same evidence in different arrangements.

## Result

In each of three paired inference runs at 256 events per group the base answered 2,301 of 4,608 views correctly and the varied adapter answered 3,989. Across all 24 orders, the base passed 94 of 192 groups and the adapter passed 90. A sign rule answered all 4,608 views correctly. The prompt supplies the sign convention.

We selected this budget retrospectively because smaller groups sometimes repeated training prompts. All groups come from one archive. This tests presentation robustness and does not establish discovery of physical laws.

## Reproduction

Run `python quanta/experiment.py eval` in the Halo image. See [local commands](../README.md#reproduce), [training recipe](../quanta/recipe.yaml), [methods and attribution](../quanta/WRITEUP.md) and [the manifest](submission.yaml). We used the original Halo SFT trainer, Qwen weights and Storz et al.'s archived measurements.

[Public write-up](https://huggingface.co/spaces/ayushozha/quanta-lab) · [X post](https://x.com/ojhaayush/status/2132385036548669917)

## Acknowledgment

- Rules read and accepted by: @ayushozha, 2026-12-13
