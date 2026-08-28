# AverageJoe V2 standalone runtime

Reusable runtime template for exported AverageJoe V2 submission packages.
Place the exported policy at `averagejoe_model.safetensors`, then launch the
agent with `./run.sh`.

The runtime supports the factorized history transformer with derived features,
local convolution, and tactical verification. It expects the competition
environment's preinstalled NumPy, PyTorch, and safetensors packages. It does
not require JAX or network access during inference.
