# AIODT: Assisted Interactive Operator-in-the-Loop Discovery Toolkit for Vietnamese Urban Video Retrieval

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg) ![FastAPI](https://img.shields.io/badge/FastAPI-0.1x-009688.svg) ![Style](https://img.shields.io/badge/system-human--in--the--loop-9c27b0.svg)

Engine and operator-console backend for **"AIODT: Assisted Interactive Operator-in-the-Loop Discovery Toolkit for Vietnamese Urban Video Retrieval"**, accepted at RIVF 2026 - The 20th International Conference on Computing and Communication Technologies.

## Highlights

- A five-channel retrieval stack for Vietnamese known-item search: one dense list over an English bridge string plus four Vietnamese text channels (caption embedding, caption, OCR, ASR), fused by weighted reciprocal rank fusion.
- A pointwise VLM reranker re-judges the fused head for known-item search; question answering scores a bounded frame pool by VQA instead and skips the reranker.
- A VN->EN bridge renders each query into one English sentence before the dense channel; the operator sees and can edit that string on every turn.
- Console backend API: search, history log, assignment board and keyframe serving. The browser front end is not part of this repository.
- A two-session Colab deployment behind public tunnels, sized against the measured 100 s tunnel ceiling - including an unreleased vision-enabled llama.cpp build serving Qwen3.8-Flash-Next.
- Human-in-the-loop by design: run times, answer choices and scores do not reproduce from code alone, so this repository ships **no corpus, no evaluation beds, no query logs and no submission artifacts**.

## Contents

- [Architecture](#architecture)
- [Deployment shape](#deployment-shape)
- [Repository layout](#repository-layout)
- [Running locally](#running-locally)
- [Scope and ethics](#scope-and-ethics)
- [Citation](#citation)
- [License](#license)

## Architecture


```mermaid
flowchart TB
    subgraph IDX["Index time - each organizer-supplied shot keyframe, in parallel"]
        direction LR
        KF[shot keyframe] --> PC["PE-Core bigG<br/>image vector"]
        KF --> VLM["Qwen3-VL-8B<br/>writes caption, reads OCR"]
        AUD[video audio] --> ASR["Qwen3-ASR-1.7B<br/>transcript"]
        VLM --> CVEC["bge-m3<br/>caption vector"]
        VLM --> LX1["lexical index<br/>caption + OCR"]
        ASR --> LX2["lexical index<br/>ASR"]
    end
    subgraph QRY["Query time - five ranked lists"]
        direction LR
        Q[Vietnamese query] --> BR["VN-EN bridge<br/>hosted query-side LLM"]
        BR --> L1[dense list]
        Q --> L2[caption-embedding list]
        Q --> L3[caption list]
        Q --> L4[OCR list]
        Q --> L5[ASR list]
        L1 --> F["weighted RRF, k=60"]
        L2 --> F
        L3 --> F
        L4 --> F
        L5 --> F
        F -->|"KIS: top 30"| RR["pointwise VLM reranker<br/>Qwen3-VL-Reranker-8B"]
        F -->|"QA: head pool (50 on day 1, 20 from day 2)"| VQ["VQA pass<br/>Qwen3.8, 4-bit"]
        RR --> OUT[ranked keyframes]
        VQ --> OUT
    end
    PC -. retrieves against .-> L1
    CVEC -. retrieves against .-> L2
    LX1 -. retrieves against .-> L3
    LX1 -. retrieves against .-> L4
    LX2 -. retrieves against .-> L5
```

The dense list comes from the English bridge string; the caption-embedding,
caption, OCR and ASR lists come from the Vietnamese query. Fusion weights are
task priors. Known-item search reranks the top 30 of the fused list; question
answering scores the head pool by VQA. Moment tracking splits a two-event
description and searches each event.

<details>
<summary><h2>Deployment shape</h2></summary>

Two rented Colab GPU sessions, each behind a Cloudflare tunnel: one serves the
VQA model (Qwen3.8-27B AWQ-INT4 via vLLM on day one; Qwen3.8-Flash-Next Q4_K_M
GGUF via llama.cpp from day two - the llama.cpp build is an unreleased
vision-enabled branch), the other serves retrieval (reranker, PE-Core, text
index). The measured tunnel ceiling (100 s, HTTP 524) is the constraint the
configuration is sized against: one visual turn at a time per session, a VQA
pass fans out pool-sized calls under a concurrency cap.

</details>

<details>
<summary><h2>Repository layout</h2></summary>

| Path | Contents |
|---|---|
| `app/` | FastAPI engine: fusion, bridge, rerank, VQA, console API, history log |
| `extract/` | Index-building utilities (keyframes, OCR/ASR/caption artifacts) |
| `.env.example` | Configuration knobs (priors, pools, concurrency, providers) |

</details>

<details>
<summary><h2>Running locally</h2></summary>

```bash
uv sync                 # or: pip install -e .
cp .env.example .env    # fill in provider keys; add AUTH_ENABLED=false for a local run
LOCAL_PE_CORE=1 python -m uvicorn app.main:app --port 18000
```

The engine expects an Elasticsearch instance (`ES_HOST`) with the Vietnamese text
channels indexed, and the keyframe vectors on disk; neither ships here.

`LOCAL_PE_CORE=1` swaps Milvus/MinIO for the local PE-Core index over the
keyframe vectors. With auth on, the gated endpoints need a login token from
`/api/v1/auth/login` and an `auth/users.json` you create yourself.

</details>

<details>
<summary><h2>Scope and ethics</h2></summary>

The competition system is **human-in-the-loop**: the bridge renders a query
differently per turn, and every operator resolves a question differently. Run
times, answer choices, and scores therefore do not reproduce from code alone.
This repository intentionally ships no corpus, no evaluation beds, no query
logs, and no submission artifacts; the paper reports deployment observations,
not reproducible benchmarks. The AIC-2026 corpus belongs to the organizers.

</details>

## Citation

```bibtex
@inproceedings{kienho2026aiodt,
  title     = {{AIODT}: Assisted Interactive Operator-in-the-Loop Discovery Toolkit for {Vietnamese} Urban Video Retrieval},
  author    = {Kien Ho Trung},
  booktitle = {RIVF 2026 - The 20th International Conference on Computing and Communication Technologies},
  year      = {2026}
}
```

## License

Code released under the [MIT License](LICENSE).
