# Opt-in fixed-geometry XR-1 inference engine

This candidate extracts the full-horizon, five-step CUDA graph path from the
validated reference experiments. It does not modify the model class, weights,
checkpoint loading, state/action normalization, original image resizing, or
training. It has no robot, ROS, server, or actuator dependency.

`FixedGraphEngine(model, processor, camera_order)` requires a private frozen
inference model, exactly one visible GPU, the verified model and transformer
source hashes, and the original mixed precision parameter inventory. The only
supported graph layout in this revision is the tested two-view geometry (ordered
external then wrist, grid `[[1,18,32],[1,20,28]]`, 362 tokens). Each engine owns
one prompt signature and one CUDA stream. Do not share a model or processor
with other code or mutate weights after engine construction.

Use `engine.run(original_predict, observation)` for explicit opt-in. The
original prediction function must use inference mode and BF16 CUDA autocast as
in the verified baseline. `engine.run_eager(original_predict, observation)`
allows paired testing without changing parameter objects. The engine installs
instance-local methods only for the duration of the call. Fixed geometry and
processor metadata are cached, not observations; dynamic inputs including
pixels, state, noise and KV tensors are copied for each graph replay. Every
output tensor is cloned before returning. Unexpected layout, prompt or source
raises; an invocation failure poisons the engine. Restart its process instead of
attempting eager fallback after a capture failure. A caller may select a
separate eager-only path *before* invoking the engine for unsupported tasks.

The original reference benchmarks established synthetic parity, not real-data
or task-success parity. This extraction is a new implementation candidate and
requires paired raw and denormalized output regression with the original model,
real held-out inputs, same random seeds, both GPUs, and sustained performance
measurement before it is enabled by default. The CPU unit tests exercise guards,
not CUDA correctness. No automatic server integration is performed here.
