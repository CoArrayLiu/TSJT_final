# TSJT-C5-v2 Architecture Audit

## Formal identity

- Package: `tsjt_c5_v2`
- Factory: `tsjt_c5_v2.models.c5:TSJTC5V2`
- Protocol: `c5-v2-horizon-conditioned-temporal-routing-v1`
- Forecast identity: native `6 -> 6`, five physical Temporal scales
- Formal Stage 3 schedule: at most 120 epochs with target-train early stopping
- Official test: one-shot, only after the selected checkpoint is frozen

## Component ownership

| Responsibility | Local implementation |
|---|---|
| Shared encoder, prompt gates, trunk and CPRR | `models/c5.py` |
| Horizon-conditioned Temporal Bank | `models/temporal_bank.py` |
| Unavoidable horizon-scale mixture Decoder | `models/decoder.py` |
| Fixed K/V node router and domain regularizers | `models/spatial_router.py` |
| Teacher, medoids, confidence Oracle and Stage 2 | `training/pretraining.py` |
| Stage 3 update ordering and diagnostics | `training/stage3.py` |
| NPM, target memory and Target-Safe scaling | `training/router_gradient.py` |
| Six-horizon memory and exact joint projection | `training/multi_horizon_tsb.py` |
| Checkpoint/one-shot evaluation state machine | `run.py` |
| Exact formal configuration identity | `protocol.py` |

The package has no runtime import from another TSJT candidate package and does not reuse
C4-v4/C5-v1 Stage 1 or C5 Stage 2 checkpoints.

## Stage 2 invariants

1. Source train/validation are the only accessible data.
2. Teacher Oracle and Student route keep shape `[B,N,6,5]`.
3. Router KL is evaluated only where Teacher relative gap and normalized entropy are confident.
4. Final baseline prediction is exactly the `alpha`-weighted sum of five scale candidates.
5. Temporal Value uses a separate smaller Adam learning rate and is frozen after selection.
6. Spatial balance, entropy and graph losses are absent, matching original C5.
7. Independent Spatial Value diversity, NPM, Target Gradient Memory and MH-TSB are absent.

## Stage 3 invariants

1. Temporal Value is excluded from the trainable tuple and audited after every epoch.
2. Source node weights compare every source node with the complete current target-node set.
3. Prompt Value geometry participates in similarity; target nodes are not averaged first.
4. Node weights are detached and source forecast uses one weighted backward-equivalent gradient.
5. Aggregate and six Horizon Gradient Memories update before source processing and are checkpoint durable.
6. Joint projection retains the aggregate current-target hard constraint and enforces all valid horizon-memory budgets.
7. Aggregate Target-Safe scaling is applied after MH-TSB and preserves horizon constraints.
8. Spatial Value diversity is recomputed and applied only after the task update.

## Formal dimensions and counts

- Hidden prompt dimension: 32
- Horizon Router: 6 queries, dimension 64, 4 attention heads
- Temporal Value: `5 x 32 x 8 x 128` = 163,840 parameters
- Temporal retrieval and horizon routing: 139,151 parameters
- Horizon-scale Decoder: 53,761 parameters
- Spatial Router: 48 experts, 64-dimensional Keys, 1024-dimensional Values
- Prompt fusion: two RMSNorm weights plus two bounded scalar gates, 66 parameters
- Total formal model: 1,034,184 parameters

## Required evidence

The V2 tests cover tensor identities, exact candidate mixture, forecast gradients entering the
Router and Decoder, shared/specific Teacher outputs, confidence-masked Oracle behavior, original
C5 Stage 2 Spatial semantics, per-horizon Stage 3 diagnostics, and all four formal configs. The
existing C5-v1 suite is rerun unchanged as a regression guard.
