# CLAUDE.md

## EIDF GPU cluster

Jobs run on the EIDF GPU service (Kubernetes + Kueue), namespace `eidf029ns`, queue
`eidf029ns-user-queue`. Login and basic commands are in `commands.txt`; job manifests are
in `eidf-jobs/`, `ucs-bench/k8s/` and `vsi-bench/k8s/`. Notes below were learned running UCS-Bench in
November 2026.

### Submitting jobs

- Manifests must use `metadata.generateName`, not a fixed `name`, and carry the label
  `kueue.x-k8s.io/queue-name: eidf029ns-user-queue`; admission policies reject anything else.
  Label jobs and pods with `eidf/user: s2992811-infk8s`.
- `kubectl run` and `kubectl patch` are disabled. `kubectl create`, `replace` and
  `create --dry-run=server` (use it to validate a manifest) work.
- `kubectl delete` is wrapped (`/opt/infk8s/bin/kubectl-erase`) and prompts; pass `-y` from
  scripts. `--all` is refused.
- To change a job, delete and recreate it; to rerun a failed one, recreate it from its
  manifest (`ucs-bench/k8s/scripts/run.sh` is resumable, so finished videos are skipped).

### GPUs and quotas

- Kueue flavours: `gpu-a100` (40 GB), `gpu-a100-80`, the `-eidf029` project variants of
  both, `gpu-h100`, `gpu-h200`. The A100 flavours are usually full; H100/H200 often free.
- Pinning `nvidia.com/gpu.product: NVIDIA-A100-SXM4-80GB` (as `eval.yaml` does) means waiting
  for an A100. H100/H200 nodes do not carry the `eidf029_node` label, so to allow any GPU
  drop both selectors and keep `nvidia.com/gpu.present: "true"` (see `eval-partial.yaml`).
- Besides Kueue, the shared namespace has a ResourceQuota `eidf029ns-compute-resources`
  capping `requests.nvidia.com/gpu` at 60 across all users. A job can be admitted by Kueue
  yet get `FailedCreate ... exceeded quota` for its pod; it starts on its own once GPUs free.
- CPU-only jobs (no GPU request) land in Kueue's `default-flavor`, whose CPU quota is small
  and shared: request 500m, not 1+ CPU, or the job stays suspended.
- Kueue's reason for a pending job is on the Workload, not the Job:
  `kubectl get workload <name> -o jsonpath='{.status.conditions}'`.
- Users cannot read ClusterQueues, ResourceFlavors or nodes.

### Jobs being stopped (undocumented)

- Long-running GPU jobs have been stopped in two ways neither documented on
  docs.eidf.ac.uk (policy pages checked 2026-11-18; they mention a 12-GPU project default
  and 35-day max runtime, nothing about idle GPUs):
  - the Workload set to `spec.active=false` with label `infk8s/preemptions=N`; it was
    re-admitted on its own hours later, but on 2026-11-24 one stayed suspended for 10 h
    (Job condition `Suspended`, Workload `Evicted: Deactivated`), so after an hour or so,
    delete and recreate it;
  - `activeDeadlineSeconds` edited down to the job's elapsed time, ending it at once as
    `DeadlineExceeded`. Spot it by a deadline that is not the manifest's value.
- The cause is unknown. The cut jobs had run 6–14 h, and before the CPU fixes below their
  GPUs sat at ~0–10% utilisation. After the fixes, jobs finished in 1–5 h and none was cut,
  so keep GPUs busy and jobs short.

### Pod resources

- Pods see all 124 host CPUs but are cgroup-limited (16 in our manifests), so PyTorch /
  OpenMP oversubscribe and get throttled. Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS` to the CPU limit.
- Check GPU use with `kubectl exec <pod> -- nvidia-smi --query-gpu=utilization.gpu
  --format=csv,noheader,nounits -lms 500`.

### Storage and files

- The UCS-Bench PVC `s2992811-ucs-bench` is mounted at `/pvc` and can be mounted by several
  pods at once. It holds the patched UCS-Bench checkout (`/pvc/UCS-Bench`, see
  `ucs-bench/k8s/scripts/build_edges.patch`), the venv, HF cache and run outputs
  (`/pvc/runs/<run>/`). VSI-Bench jobs keep their repo, venv, HF cache and runs under
  `/pvc/vsi-bench/` on the same PVC.
- To copy files out, use any running pod that mounts the PVC, or start
  `ucs-bench/k8s/pvc-shell.yaml` (instructions in its header). Use `kubectl cp` or stream
  `kubectl exec <pod> -- tar -cf - ... | tar -xf -`. Use `kubectl exec -i` when piping stdin.
- The login node's user slice is capped at 2 GiB (shared with VS Code server), so heavy
  local Python gets OOM-killed (exit 137); do heavy work in a pod.
