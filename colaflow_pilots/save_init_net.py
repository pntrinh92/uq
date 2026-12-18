"""Save the E12 interpolated field at its ViT initialization (2026-12-11) = the teacher's own continuous-depth
completion F(x, t) = 12 (Block_{W(t)}(x) - x), W(t) piecewise-linear between the blocks; 12 Euler steps = the ViT.
Lets resolution_eval measure how curved the teacher's completion is (12 vs 24 steps) before any straightening.

Usage: LADDER=<ladder> python save_init_net.py <out .pt>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "imagenet_ladder"))
os.environ.update(COMPILE_FROM="0", COMPILE_EXPERTS="12", COMPILE_EXPERT_INTERP="1")
import torch  # noqa: E402

from compile_flow import load_models, new_net  # noqa: E402
from inl_common import pick_gpu  # noqa: E402

device = pick_gpu(3000)
net = new_net(load_models(device), device)
torch.save(net.state_dict(), sys.argv[1])
print("saved", sys.argv[1])
