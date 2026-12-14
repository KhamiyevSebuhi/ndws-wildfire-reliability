# Phase 5D loss screen preregistration

Run sequentially in this order: L1 unweighted BCE, L2 BCE with positive weight 3,
L3 focal (gamma 2) with positive weight 3, L4 native inverse-frequency BCE.
The archived seed-42 U-Net with unweighted focal (gamma 2) is the control.
Its best epoch must also be the first AP maximum through epoch 15.

All arms use the archived seed-42 U-Net configuration and dataset, with a fixed
15-epoch horizon and exactly 468 AdamW updates per epoch (7,020 total). Retain
the first maximum validation AP checkpoint. Match the reconstructed archived
train order and compare recorded sampler hashes between arms. The archive lacks
contemporaneous order hashes.

For logit z and binary label y, b = softplus(z) − y*z and
f = b*(1-exp(−b))². L1 uses b; L2 uses (1+2y)*b; L3 uses (1+2y)*f;
L4 uses (1+(r−1)y)*b, with r computed on valid training pixels only.
The archived control uses f. All sum valid pixels and divide by the number
of valid pixels in the batch. Invalid labels become zero before evaluating
the loss and contribute zero loss and gradient. All-invalid batches skip
optimizer updates. Keep negative weight 1 and positive weight 3 for L3,
which is four times the scalar of alpha 0.75/0.25; use the unchanged AdamW
settings. Positive weighting still changes the loss and gradient scale.

Use all valid validation pixels for overall AP and valid pixels whose
observed previous fire equals zero for new-fire AP. At descriptive 0.5%, 1%,
and 2% budgets use floor(fraction * valid_count) alerts. If ties occur at
the boundary, expect uniform allocation of remaining alerts within the
tie. Report expected fractional counts and corresponding tile burdens.
Use best-checkpoint float32 replay, independently matching scored metrics
and archived float16 exports. The fixed classification rule is score >= 0.5.

An arm qualifies only if overall AP improves by at least 0.020, recall at
the 1% budget improves by at least 0.050, and new-fire AP falls by at most
0.010 absolute (guardrail). Order arms by overall AP, with new-fire AP then
1% budget recall as tie breakers; disclose each gate separately. These are
screening criteria on reused validation data. Preserve the archive, keep
the test split sealed, and leave confirmation and deployment policy out
of this screen.
