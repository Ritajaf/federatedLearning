# Federated Learning for Semantic Communication

A Python/PyTorch research workspace exploring **federated training of a DeepSC-based text communication model**. The code supports client data partitioning, alternative aggregation methods, and BLEU evaluation under simulated communication channels.

This project builds on published DeepSC research. The original communication model and inherited components should be distinguished from the federated experiments in this repository.

## Research focus

The repository provides components for studying how client data distribution and aggregation choices affect semantic text transmission. It contains training and evaluation code; performance improvements require documented experiments and are not asserted here.

## Implemented components

- Size-weighted model aggregation through `fedavg`.
- Loss-weighted aggregation through `fedlol`, as named in the implementation.
- IID, sentence-length, and Dirichlet-based client partitions.
- Configurable client sampling and local training settings.
- AWGN, Rayleigh, and Rician channel options.
- BLEU evaluation over configurable SNR values.
- Optional GAN-related training components.

These are code capabilities, not statements that every combination has been validated.

## Repository structure

| Path | Purpose |
| --- | --- |
| `fl_train.py` | Federated training orchestration and aggregation |
| `fl_partition.py` | Client data partitioning |
| `fl_data.py` | Dataset loading and batch preparation |
| `fl_eval.py` | Model loading and BLEU evaluation |
| `gan_modules.py` | Optional GAN-related components |
| `models/` | Model components used by the federated workflow |
| `utils.py` | Training and communication utilities |
| `data/europarl/` | Processed data and vocabulary files |
| `checkpoints_fed/` | Saved federated model checkpoints |
| `DeepSC-master/` | Included earlier/baseline DeepSC workspace |

## Environment and data

Use a Python/PyTorch environment validated against the code and checkpoint format. A verified version lockfile and hardware/runtime specification still need to be recorded.

The current `requirements.txt` includes the deprecated `sklearn` distribution name. Its dependency entry should use a tested `scikit-learn` version; Python imports remain `sklearn`. See the [package maintainer guidance](https://pypi.org/project/sklearn/).

Before running, prepare this structure:

```text
data/
  europarl/
    train_data.pkl
    test_data.pkl
    vocab.json
```

Training and evaluation must use compatible preprocessing, vocabulary, and architecture settings. The included files and checkpoint names alone do not document the exact split and configuration used to produce each model.

## Training interface

From the repository root, inspect the available arguments:

```powershell
python fl_train.py --help
```

An example configuration using implemented arguments:

```powershell
python fl_train.py --data_root data --vocab_file europarl/vocab.json --algorithm fedavg --partition iid --num_clients 20 --clients_per_round 10 --local_epochs 1 --channel Rayleigh --seed 0
```

**Current limitation:** the script overrides the `--rounds` argument and runs with a constant of 50 rounds. It therefore does not currently support a shortened run through that argument. Runtime and hardware requirements need measurement before this command is presented as a quick start.

For other supported partitions, use `--partition length_mild` or `--partition dirichlet`. Dirichlet settings include `--dirichlet_alpha`. Record the exact arguments for every reported experiment.

## Evaluation interface

Inspect arguments:

```powershell
python fl_eval.py --help
```

An evaluation invocation matching the existing argument names:

```powershell
python fl_eval.py --data_root data --vocab_file europarl/vocab.json --channel Rayleigh --checkpoint checkpoints_fed/fed_deepsc_Rayleigh_final.pth --snr_list 0,6,12,18
```

The model architecture arguments must match the checkpoint. The evaluation also supports `--eval_channel` and `--eval_noise_scale`; record these settings explicitly when comparing results. The current default noise scale is `3.0`.

These commands describe the current CLI. A complete clean-environment reproduction still needs to be recorded.

## Experimental evidence

Reproducible benchmark results have not yet been documented in this README. A useful results record should include:

- The question and baseline being compared.
- Dataset source, preprocessing, held-out split, and vocabulary.
- Aggregation algorithm, client partitions, client counts, local epochs, and rounds.
- Channel, SNR values, evaluation noise scale, and checkpoint.
- BLEU definition, scale, and aggregation over examples.
- Random seeds, observed variation, hardware, and runtime.

Publish a table and a BLEU-versus-SNR plot generated from the same recorded experiments. Keep completed results separate from planned experiments.

## Limitations

- Dependencies and execution environments need a tested, reproducible specification.
- Training currently fixes the number of rounds at 50.
- Large checkpoints are committed directly to the repository.
- The relationship between saved checkpoints and their full training configurations needs documentation.
- Federated training alone does not establish a privacy guarantee.

## Attribution

The underlying DeepSC research is described by Huiqiang Xie, Zhijin Qin, Geoffrey Ye Li, and Biing-Hwang Juang in [Deep Learning Enabled Semantic Communication Systems](https://arxiv.org/abs/2006.10685), published in IEEE Transactions on Signal Processing, 2021.

Retain the original notices and citations associated with included code. The exact upstream source repository and revision, and individual contributions to the federated extension, remain to be documented.



## Reference

```bibtex
@article{xie2021deep,
  author={H. {Xie} and Z. {Qin} and G. Y. {Li} and B. -H. {Juang}},
  journal={IEEE Transactions on Signal Processing}, 
  title={Deep Learning Enabled Semantic Communication Systems}, 
  year={2021},
  volume={Early Access}}
```
