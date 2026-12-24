# Locally Core — Phase 1 Offline Network Evidence (Windows)

**Target:** Windows 11 Home (Build `26200`), Python `3.11.4` x64 (`.venv`), `llama-cpp-python==0.3.31` (CUDA 13.0), `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (`sha256: 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`)  
**Raw evidence file:** `results/phase1/day2_probe_and_offline_evidence.json`

## 1. Test Methods Executed

1. **OS-level process & child socket/listener polling (`psutil.Process.net_connections(kind="all")`)**:
   - Sampled the target process and all recursive child processes every `50 ms` across IPv4/IPv6 TCP connections, listening sockets, UDP endpoints, and loopback (`127.0.0.1` / `::1`) from startup through model load, first response, 5 repeat responses, shutdown, and an intentional missing-model failure.
2. **Native DLL PE import table audit**:
   - Inspected the PE import directory of every native DLL loaded from `.venv` (`llama.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `ggml-cuda.dll`, `mtmd.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`, `nvblas64_13.dll`) for any dependency on Windows networking libraries (`WS2_32.dll`, `WSOCK32.dll`, `WINHTTP.dll`, `WININET.dll`, `DNSAPI.dll`, `libcurl.dll`, `curl.dll`, `IPHLPAPI.dll`).
3. **Python-level network blocker (`locally/offline_guard.py`)**:
   - Executed both the unit test suite (`doctor`, `probe`, `bench`, missing-model failures) and a **live CUDA `probe` run** with `socket.socket`, `socket.create_connection`, `socket.create_server`, `socket.getaddrinfo`, `socket.gethostbyname`, `urllib.request.urlopen`, `http.client.HTTPConnection.connect`, and `http.client.HTTPSConnection.connect` monkeypatched to raise immediately on any invocation.

## 2. Observed Results

| Test Case | Exit Code | Duration (ms) | OS Socket Polls | Observed Sockets / Listeners / Loopback | Child Processes | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Live CUDA A–F `probe` (startup → load → 6 generations → close) | `1` *(5/6 intent)* | `39,094.7` | `525` | `0` | `0` *(excluding brief `nvidia-smi` polls)* | Zero sockets/listeners observed |
| Intentional missing-model `probe` failure | `3` (`asset_error`) | `2,197.7` | `32` | `0` | `0` | Rejected cleanly without downloads |
| Live CUDA A–F `probe` under `block_python_network()` | `1` *(5/6 intent)* | — | — | `0` Python calls | — | Zero Python socket/DNS/HTTP attempts |
| Native PE import audit (9 loaded `.dll` files) | `0` | — | — | `0` network DLL imports | — | None of the 9 DLLs import Winsock, WinHTTP, WinINet, DNSAPI, or libcurl |

## 3. Coverage Gaps & What Remains Unverified

- **Kernel-level ETW packet/connection-attempt tracing (`netsh trace`, `wpr`, `pktmon`)**: The execution shell ran non-elevated (`IS_ADMIN=False`), so Windows kernel ETW sessions could not be started here.
- **Unverified edge case**: While zero loaded native DLLs import Winsock/WinHTTP/WinINet/DNSAPI/libcurl and 525 OS socket-table polls observed zero sockets, a `50 ms` polling loop cannot independently prove absence of sub-50 ms transient failed outbound `connect()` or dynamically loaded (`LoadLibrary`) DNS attempts.
- **Repeatable command to close this gap** (run in an elevated Administrator PowerShell, ideally with NIC disabled):
  ```powershell
  netsh trace start scenario=NetConnection capture=yes report=no tracefile=results\phase1\traces\offline_net.etl
  .\.venv\Scripts\python.exe -m locally probe --config configs/local.toml --suite fixtures/decisions.jsonl
  netsh trace stop
  ```
