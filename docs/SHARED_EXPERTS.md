# Shared host experts on Linux CUDA

This fork runs one server process per replica. Each server opens a complete GGUF
(or the same ordered set of shards). Workers share host MoE experts via the file cache or an optional pinned
memfd. Neither path needs a separate daemon or a converted model.
Request routing, KV, CUDA contexts, draft state, scratch space, graphs and GPU
expert caches remain per process. A replica uses one visible GPU. Two replicas
on two GPUs do not split a model between them.

## Build

Build the launcher and engine together from a committed checkout. The package
script uses HEAD, the upstream llama.cpp commit in scripts/build_linux_cuda.sh
and the single patches/chonk-v2.4.patch. It writes the archive and a SHA-256
sidecar to dist. The second argument is the target CUDA architecture.

```bash
bash scripts/build_shared_experts_bundle.sh dist 86
```

Use a [Linux CUDA build host](LINUX.md) or run the same script in the project's
build image. A target GPU or driver is optional on the build host.

```bash
docker build -t chonk-build:12.8 - < scripts/Containerfile.linux-cuda
mkdir -p dist
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/src:ro" -v "$PWD/dist:/dist" --entrypoint bash \
  chonk-build:12.8 scripts/build_shared_experts_bundle.sh /dist 86
```

Check the CUDA toolkit redistribution terms before distributing a bundle.
Extract the archive on the target and run the following from its top directory.
Use the fork's bundled server. Older releases do not implement these controls.

## Probe direct GGUF registration before loading a model

Use the same account and mount as the server. With idle devices run
`CUDA_DEVICE_ORDER=PCI_BUS_ID python3 probe_shared_experts.py /models/a.gguf --cuda 0 1`.
This uses only a 64 MiB slice plus driver contexts. Use `--workers 2` instead of
`--cuda 0 1` for a CPU-only measurement. Expect combined PSS near 64 MiB on
an otherwise idle local file. This probe tests direct mappings only.
A read-only registration failure does not rule out `memfd`.

## Pinned replicas without read-only host registration

Use `--shared-experts memfd` on each Linux CUDA worker with the same GGUF.
Replace `auto` in both examples below. This mode creates **one RAM copy**
of the union of the host expert ranges. It leaves the source GGUF read-only.
Each worker maps the same size-sealed memfd with MAP_SHARED and registers its
own view with CUDA Portable and Mapped. This avoids the ReadOnly registration
flag that some drivers reject. Registration must preserve the host address on
that worker. Different workers may map the file at different addresses.
Cache fills, prefill staging and prefetch use the local registered address.
The generic expert scheduler uses this address for both gaps between
cache hits and the final range, including any required MMQ padding.
The cumulative `shared_experts.memfd_scheduler_bytes` field at
`/chonk_stats` counts bytes submitted through this specific path, including
padding. It can stay at zero for graph fills and other prefill routes.
It does not measure total PCIe traffic or time spent on the transfer.
Startup fails if registration fails or any cache group lacks in-graph fill.
No silent fallback to pageable memory or private copies occurs.

Use a **dedicated UID for mutually trusted workers** in the same network
namespace. The mapping must permit writes for CUDA registration. Workers
treat it as read-only, but a malicious peer under that UID could modify
weights. The seals prevent resizing, not writes. Keep unrelated jobs and
untrusted plugins under a different UID. This mode requires Linux memfd,
abstract Unix sockets, descriptor passing and CUDA host registration.

The first process binds an abstract socket and copies the tensor ranges in
bounded chunks before publishing. Peers check SO_PEERCRED in both directions
and compare the ordered file identity (device, inode, length, mtime) and
range layout. A hash only selects the socket. All workers receive the same
backing and listener descriptors so a survivor can admit new workers. Linux
releases the backing on the last close and unmap. A concurrent startup can
wait up to ten minutes for publication. Start workers sequentially for
predictable RAM and VRAM admission. Never modify or truncate a live GGUF.

Budget one non-reclaimable expert copy per distinct layout, plus private
overhead per worker, driver resources and room for the source page cache.
Do not combine memfd and file-backed sharing in a single-copy budget.
This allocation does not use the /dev/shm mount. Cgroup limits still apply.
Verify `mode=memfd`, `registered_bytes >= expert_bytes > 0`, and
`groups_in_graph == groups > 0` on every server. The graph count describes
eligibility, not actual replay frequency. Compare the device and inode of
`/memfd:chonk-experts (deleted)` in /proc/PID/maps across replicas and sum
their mapping PSS. Each GPU still fetches its own cache misses over PCIe.

## Launch and verify

Run the two commands in separate terminals. Start the second after the first
answers /health. Use a different port for every worker and one immutable path.

```bash
python3 chonk_launch.py --bin-dir bin --model /models/a.gguf --backend cuda \
  --gpu-index 0 --port 8101 --force-cmoe --shared-experts auto
python3 chonk_launch.py --bin-dir bin --model /models/a.gguf --backend cuda \
  --gpu-index 1 --port 8102 --force-cmoe --shared-experts auto
```

* Omit `--shared-experts` or select `off` to retain normal placement.
* `auto` requests read-only CUDA registration of page-aligned expert spans.
  If any span fails, it releases the successful registrations and keeps using
  the shared, pageable mapping. Expect lower throughput and potential disk I/O.
* `pinned` fails startup unless every span is registered with the same device
  address. Check graph eligibility separately. Limit concurrent cold starts.
* `memfd` requires the shared pinned copy and in-graph fill described above.
* `pageable` skips CUDA registration and keeps the same shared mappings.
  Neither fallback nor an explicit pageable request creates a private full
  expert copy. Do not combine sharing with disk streaming or private pinning.

Linux maps the open files with PROT_READ and MAP_SHARED. The loader bounds-checks
each tensor against a mapping identified by fstat. Spans are merged per file,
including duplicate virtual layers. The kernel shares pages by file identity and
offset. Two filenames with identical hashes can still use distinct RAM. Use
regular files on a coherent filesystem. On NFS use the same mount and verify
memory and cold-start latency. Never write to or truncate live files. Replace
a complete generation atomically and restart workers to upgrade. Keep both
generations in the RAM budget while replacing live mappings. Registration and
mapping lifetimes end with their owner, including abrupt exits. No worker can
free another worker's mapping.

Read `GET /chonk_stats` on each worker when idle. In `shared_experts`, check
`expert_bytes`, `registered_bytes` (including page padding), `mode`,
`groups_in_graph` versus `groups`, and `cache_bytes`. The best-effort
`workers` count uses kernel-owned abstract Unix socket names scoped to a UID,
network namespace and file/layout fingerprint. It returns -1 if unavailable.
The count is advisory and never authorizes memory access or allocations.
`estimated_saved_bytes` counts the potential avoided duplicate tensor bytes for
the entire group. Do not sum across replicas. Compare summed GGUF PSS from
/proc/PID/smaps and cgroup memory.current with the same baseline workload.
RSS double counts shared pages. Reserve private memory for each process, load
peaks, drafts, page tables and driver resources. Stop increasing replicas if
memory pressure rises. A successful registration alone does not prove savings.

## Different models on one device

Use different GGUFs, unique ports and explicit `--vram-budget-mib` on **every**
worker sharing a device. For example, two workers on GPU 0 with budgets of
11000 and 10000 MiB require at least 21000 MiB in total plus headroom. Use
`--force-cmoe` when needed. The budget caps the free-memory input to automatic
MoE cache fitting at the lesser of real free VRAM and the worker's budget.
The fit accounts for resident weights, context, compute buffers and margins.
It rejects an explicit cache size or insufficient room. This is an estimate,
not a CUDA allocation quota. Concurrent startup, external workloads and
transient allocations can still exhaust VRAM. Different models do not share
expert bytes. Plan each GPU and model independently.

## Test matrix

Run `python3 -m pytest -q tests/test_shared_experts.py tests/test_launcher.py`
for CPU-only checks. On a CUDA host compare one unmodified worker, one shared
worker, then multiple workers with identical prompts, sampler settings and
token budgets. Check cold and warm latency, completion contents, throughput,
host PSS, memory.current, VRAM and graph status. Repeat with two distinct
models. Stop one worker and confirm its sibling still generates, then start
the worker again and verify the group count. Record driver and GPU versions.
