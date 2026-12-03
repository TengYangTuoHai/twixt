# models

Model weights are not tracked by git. Put the two exported TorchScript files here:

- `real_esrgan_x2.pt` — exported by `bench/export_esrgan_weights.py`
- `rife_v4.26.pt` — exported by `bench/export_rife_weights.py`

`compose.yaml` mounts this directory read-only at `/models` with
`create_host_path: false`, which fails when the directory is missing. Keeping
this file in the repository means a fresh clone already has the directory that
`docker compose up` expects.

Everything else in this directory is ignored by git.
