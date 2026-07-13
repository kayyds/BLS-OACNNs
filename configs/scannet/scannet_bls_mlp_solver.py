"""Component ablation: replace the analytical solver with a trainable MLP."""

_base_ = ["scannet_bls_oacnns_r04.py"]

seed = 38134416
save_path = "exp/scannet/bls_mlp_solver"
model = dict(backbone=dict(solver_type="mlp"))
