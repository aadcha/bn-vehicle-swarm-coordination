# Pretrained Checkpoints

Versioned, release-grade pretrained weights (~1.2 MB total) tracked here so collaborators can run evaluation, visualization, and fine-tuning without retraining from scratch.

> **Git hygiene:** Only commit milestone release checkpoints here (never intermediate training runs — keep scratch runs inside gitignored `outputs/nextgen/models/`).

## `v2.2/` (Pure Emergent Neural DBN)

| File | Params | Size | SHA-256 |
|---|---:|---:|---|
| `v2.2/dbn_updater_v22.pt` | 155,057 | 632 KB | `15e85acb0f341badd8b04ab4a15f5fb2121808bb1418b1f0b84132391f275257` |
| `v2.2/dbn_updater_v22_meta.json` | — | 18 KB | Sidecar metadata & SHA-256 verification |
| `v2.2/weaving_policy_v22.pt` | 108,545 | 457 KB | `f420d1329a5a01a4074ab6fd48a3f1128839418982c3f9eec5d044cfe6ad3ceb` |
| `v2.2/weaving_policy_v22_meta.json` | — | 113 KB | Sidecar metadata & SHA-256 verification |

### Usage

Pass them directly to the CLIs:

```bash
python -m nextgen.eval.benchmark \
  --dbn-checkpoint checkpoints/v2.2/dbn_updater_v22.pt \
  --dbn-meta checkpoints/v2.2/dbn_updater_v22_meta.json \
  --policy-checkpoint checkpoints/v2.2/weaving_policy_v22.pt \
  --policy-meta checkpoints/v2.2/weaving_policy_v22_meta.json
```

Or copy them into the default local output directory so default CLI paths and optional checkpoint tests pick them up automatically:

```bash
mkdir -p outputs/nextgen/models
cp checkpoints/v2.2/* outputs/nextgen/models/
```
