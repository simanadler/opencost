# Integration Test Plan: Inference Cost Attribution on the llm-d Recipe (Delta and Smoke Suite)

Author(s): @simanadler

**Status:** Draft

This plan covers what is **different** when the attributed inference cost capabilities (`tenant_id`, `workload_id`, `user_id`) run on the llm-d reference deployment: an official [LiteLLM](https://github.com/BerriAI/litellm) proxy in front of the llm-d Router (Envoy and Endpoint Picker, "EPP"), in front of vLLM pods, with OpenCost installed by the [llm-d inference cost recipe](https://github.com/llm-d/llm-d/tree/main/guides/recipes/observability/inferencecost).

It does **not** re-prove attribution. Whether attribution is correct (identity labels, exact token equality, the reconciliation release gates, `__unmetered__` and `__unidentified__`, authorization, aggregation keys) is decided by the [LiteLLM plan](./inference-attribution-litellm-integration-test-plan.md), which runs on plain engines or the simulator. Cases of that plan are cited as `L:G-06`, `L:O-03` and so on. This plan relies on its result and adds only:

1. regression of the existing recipe, and survival of the recipe's installer;
2. the two places where llm-d changes what OpenCost's own logic sees (shared infrastructure cost, prefill/decode counters);
3. one failure case and one header-forging case through the router;
4. one run of the full reconciliation gates on the recipe deployment, to show the recipe wiring does not break them.

**Why llm-d is not needed to prove attribution.** Attribution splits a model's cost using per-identity tokens from LiteLLM, per-token rates from OpenCost's model-level cost, and the engine counters as the reference. None of these changes when llm-d is in the path: `llm-d.ai/model` is the default value of `INFERENCE_MODEL_LABEL` and any label works; the join key `model_name:namespace` is existing OpenCost logic; two namespaces serving one model is already covered by the LiteLLM plan with plain vLLM. A router that drops, rewrites or cancels a request changes the size of the gap between LiteLLM and the engine. The mechanism that handles the gap (`__unmetered__`) is the same.

Dimensions: as in the LiteLLM plan, tenant, workload and user are all enabled, with `user_id` stored in Prometheus on the assumption of a low user count (large user populations: LiteLLM plan Section 15).

Related: [Automated Testing in OpenCost](./AUTOMATED_TESTING.md).

---

## 1. Goals and non-goals

**Goals**

1. Show that turning attribution on does not change the recipe's existing output (`llm_total_hourly_cost`, `llm_cost_per_million_tokens`, `llm_cache_savings_fraction`, the model-level API), and that the recipe's installer does not remove the attribution settings.
2. Resolve the model-name chain from the pod label to the LiteLLM `model` label on the recipe's own guides.
3. Find out whether prefill/decode (P/D) disaggregation breaks OpenCost's coverage reference, and whether the P/D rates are sane.
4. Record what shared infrastructure (router EPP, Envoy) does to allocation-basis cost, with the release gates still holding.
5. Produce the list of recipe changes the results prove necessary (Section 8).

**Non-goals**

- Anything the LiteLLM plan already proves. It is not repeated here.
- llm-d routing quality, flow control, latency or throughput; autoscaling, LoRA, KV offload, wide expert parallelism.
- Gateways other than LiteLLM.

**Deferred** (written in the full draft, not scheduled now; revisit when the recipe change is planned): router-native attribution through the router's `fairness_id` histograms and its comparison with the LiteLLM counters; two producers on the same requests; router-side model rewrites; flow-control rejection and eviction in detail; Gateway mode; pod churn and a second soak; per-pool namespace maps with balancing across pools beyond X-05; the optional C12 (LiteLLM stamping the tenant on the router request). Reasons: they test llm-d itself, are optional design choices, or add little beyond the LiteLLM plan.

---

## 2. What is already known

Facts read from the llm-d repositories on 2026-11-16 (llm-d v1.0.0, llm-d-router v1.0.0, `llm-d-inference-sim` v1.2.0). The recipe and guides change quickly, so each fact used is re-verified by a case.

| Source | Finding | Used by |
|---|---|---|
| Recipe README | Join key is `model_name:namespace`. Cost side groups by pod label `llm-d.ai/model`; token side uses vLLM's `model_name`. They must be exactly equal, which needs `--served-model-name=<short-name>` on every `vllm serve`. Shared pods carry `llm-d.ai/inference-shared="true"` and their cost is spread across models. One OpenCost and one Prometheus per cluster | D-02, X-04, X-05 |
| Recipe installer | Five configuration checks (kube-state-metrics exposes `llm-d.ai/model`; shared pods labelled; `vllm:prompt_tokens_total` present; `model_name` equals the pod label; `INFERENCE_COST_ENABLED=true`). Installs Helm release `opencost-<namespace>` from a fixed values file; `--image` pins a build; no hook for extra environment variables. README says `svc/opencost`, the installer names the service `opencost-<namespace>` | D-01, D-03 |
| Baseline guide `optimized-baseline` | Kustomize label `llm-d.ai/model: Qwen3-32B`, engine started as `Qwen/Qwen3-32B`. In the base GPU patch **no `--served-model-name` was seen**; the OCP overlay sets it to the full model id. Neither equals the label | D-02 |
| llm-d LiteLLM guide | LiteLLM in front of the router (Gateway `http://<gateway-ip>/v1`, or standalone `http://<release>-epp.<ns>.svc.cluster.local:80/v1`), model `hosted_vllm/Qwen/Qwen3-32B`, 3 replicas, Postgres, Redis. Validated with chart 1.94.1 and LiteLLM **v1.90.2**. The key example sets `"user_id"`, which is LiteLLM's key-owner field (label `user`), **not** `end_user`. Postgres and Redis use default-registry images | D-03, Section 3.2 |
| llm-d flow-control guide | Ingress must strip incoming `x-llm-d-*` headers and inject authoritative ones. Router control headers: `x-llm-d-inference-fairness-id`, `x-llm-d-inference-objective`, `x-llm-d-model-name-rewrite`; deprecated `x-gateway-*` aliases still read | X-09 |
| llm-d agent-identity plugin | For Claude Code through LiteLLM, `general_settings.forward_client_headers_to_llm_api: true` is **required**, which forwards every `x-*` client header to the router | X-09 |
| Router | EPP token histograms (`llm_d_epp_request_input_tokens` and so on) carry `fairness_id` (default `default-flow`, capped at 1,000 values). Whether they are exact or estimated is not documented in the material read | Not used (deferred) |
| `llm-d-inference-sim` v1.2.0 | Exposes `vllm:prompt_tokens_total`, `vllm:generation_tokens_total`, prefix-cache series, failure injection, P/D manifests. **An aborted running request does not update the token counters**; real vLLM does count prompt tokens at prefill (#3952, +1,447) | Tier limits, X-08 |
| #3952 measurements | SGLang P/D reports the full prompt on both workers; timeout after prefill leaves engine tokens that LiteLLM never counted | X-06, X-08 |

---

## 3. Test topology

```mermaid
flowchart LR
    H["Test harness"]
    subgraph gw["Namespace litellm"]
        L["LiteLLM x3, Postgres, Redis"]
    end
    subgraph nsA["Namespace llm-d-a"]
        RA["llm-d Router: Envoy and EPP"]
        VA["vLLM pods"]
        RA --> VA
    end
    subgraph nsB["Namespace llm-d-b"]
        RB["llm-d Router"]
        VB["vLLM pods, same model name"]
        RB --> VB
    end
    subgraph nsP["Namespace llm-d-pd (Tier B)"]
        RP["llm-d Router"]
        PF["prefill pod"]
        DC["decode pod"]
        RP --> PF
        RP --> DC
    end
    subgraph mon["Namespace llm-d-monitoring"]
        P["Prometheus, release llmd, kube-state-metrics"]
        OC["OpenCost: recipe release plus attribution"]
    end
    H -->|virtual keys| L
    H -.->|bypass: direct to router or engine| RA
    L --> RA
    L --> RB
    L --> RP
    L -->|"/metrics/ authenticated"| P
    VA -->|vllm:*| P
    VB -->|vllm:*| P
    PF -->|vllm:*| P
    DC -->|vllm:*| P
    P --> OC
    H -->|API and metric assertions| OC
    H -->|before and after reads| VA
```

Read channels are those of the LiteLLM plan: the **engine's own `/metrics`** read directly is the oracle (`E`); LiteLLM and Prometheus are what OpenCost consumes; OpenCost is the system under test. The router's `/metrics` is read only for X-09.

### 3.1 Environments

| Tier | What runs | Cases |
|---|---|---|
| **A. Simulated** (kind or similar) | The real llm-d Router chart, `llm-d-inference-sim` as the model servers (label `llm-d.ai/model`), kube-prometheus-stack, the recipe's installer, LiteLLM | D-01 to D-03, X-01 to X-05, X-09 |
| **B. Real engines** | `optimized-baseline` (vLLM) for X-08; `pd-disaggregation` (1 prefill pod, 1 decode pod, at least two GPUs) for X-06 and X-07 | X-06, X-07, X-08 |

The simulator does not count tokens for aborted requests and P/D is latency only, so the Tier B cases cannot be proved on Tier A. The shipped guides need four GPUs (baseline) or five (P/D); the lab (2x L4) runs a small model through a **local copy of the overlay** with the label and `--served-model-name` kept as a matching pair. That copy is test configuration, not committed to the llm-d repository.

### 3.2 Versions and provenance

- Pin llm-d, the router chart (`ROUTER_CHART_VERSION`), LiteLLM, vLLM, kube-prometheus-stack and the simulator to the **latest stable** release at the start of each run; record versions and image digests in the report. Do not carry a pin forward without checking it is still maintained and has no open critical CVE.
- **Two OpenCost builds**: the **control** (the image the recipe pins today, `ghcr.io/opencost/opencost:develop-latest@sha256:...`, a moving tag, so the digest is recorded each run) and the **build under test**.
- LiteLLM runs at the latest stable and, for D-03 only, at the version the llm-d guide validated (v1.90.2).
- **Container policy.** The llm-d LiteLLM guide uses `postgres:16` and `redis:7.4-alpine` from the default registry, which the project policy does not allow. The lab uses Red Hat registry equivalents or records the deviation. Containers run as non-root; deviations are recorded.
- **Network and secrets.** Port-forwards and local services bind to `127.0.0.1`. The LiteLLM master key, virtual keys, the Hugging Face token and the Prometheus scrape credential come from Kubernetes secrets or environment variables, never from committed files. Test configuration directories are added to `.gitignore`.
- **Metrics authentication.** LiteLLM's `/metrics/` is scraped with a credential (requirements Section 4.1). The recipe's router monitoring values ship with authentication off; the lab restricts access with a NetworkPolicy and records it.

---

## 4. Configuration under test

| Part | Configuration |
|---|---|
| Router, pools A and B | Standalone mode: router chart with `base.values.yaml`, `monitoring.values.yaml` and the guide values; LiteLLM `api_base` is the EPP Service. Two namespaces, each its own InferencePool, **same served model name** |
| Pool P/D | The `pd-disaggregation` guide; pods labelled `llm-d.ai/role` prefill or decode, same `llm-d.ai/model` |
| Model-server pods | Label `llm-d.ai/model: <short>`, `--served-model-name <short>`, port 8000. Router EPP and Envoy labelled `llm-d.ai/inference-shared: "true"` |
| Prometheus | kube-prometheus-stack, release `llmd`, `metricLabelsAllowlist` including the `llm-d.ai/*` pod labels, cluster-wide scraping; scrape jobs for vLLM pods, LiteLLM `/metrics/` (credential from a secret) and OpenCost |
| OpenCost | Installed by the recipe's `install-opencost.sh` (`--image`, `--namespace`, `--cluster-id`, a pricing file so the GPU price is known, `-y`), then the attribution variables of the LiteLLM plan (its Section 4.2, baseline V0) are layered on the same Helm release through `opencost.exporter.extraEnv`. No `INFERENCE_ATTRIBUTION_NAMESPACE_LABEL` (LiteLLM emits none), so namespace resolution is what runs |
| LiteLLM | Helm chart as in the llm-d guide (3 replicas), Groups A to C of the LiteLLM plan (its Section 4.3) applied, plus A-L1 and A-L2 below |

**LiteLLM changes added by this topology**

| # | Change | Why | Kind | Cases |
|---|---|---|---|---|
| A-L1 | `litellm_params.model: hosted_vllm/<served name>` with `<served name>` equal to the engine's `--served-model-name` and the `llm-d.ai/model` label. The guide's `hosted_vllm/Qwen/Qwen3-32B` against label `Qwen3-32B` is a three-way chain | LiteLLM `model` label must equal the engine's `model_name` (F7) | Config | D-02 |
| A-L2 | `general_settings.forward_client_headers_to_llm_api: false` in the baseline | With `true`, clients can set router control headers | Config | X-09 |
| C13 | Forward only an **allowlist** of client headers, never the `x-llm-d-*` control headers | Claude Code needs its session header forwarded and must not bring the control headers along | Code | X-09 |

The config-file forms (`INFERENCE_ATTRIBUTION_CONFIG_PATH`, for `scope` and several producers) need a ConfigMap mounted into the OpenCost pod. D-03 records whether the chart can do that. It is only needed if the deferred cases are scheduled.

---

## 5. Method

The method of the LiteLLM plan applies unchanged: deterministic traffic with per-case identities, the engine oracle, exact-equality assertions on the gateway counters, explicit windows `[T0, T1]`, and the states PASS, FAIL, XFAIL-GAP and BLOCKED (its Section 5). Two additions:

- **Scrape timing follows the recipe's defaults** (OpenCost ServiceMonitor 1 minute, `INFERENCE_COLLECTION_INTERVAL` 2 minutes, vLLM scrape 30 seconds in the recipe's test values). The harness waits for two scrapes of the **slowest** source in the case, and records the smallest query window that is safe with these defaults (X-01).
- A case that exposes an **OpenCost defect** is FAIL and is filed against OpenCost with the numbers.

---

## 6. Cases

Legend for "Expected today": **PASS** expected to pass; **GAP** expected XFAIL-GAP; **Discover** unknown, the case records the behaviour.

### 6.1 Deployment and recipe

| ID | Check | Pass criteria |
|---|---|---|
| D-01 | **Recipe as shipped (control build).** Deploy the llm-d baseline per pool with `MONITORING=true`, run `install-opencost.sh` with the control image, a pricing file and `-y`, generate traffic | All five installer checks pass; the three `llm_*` gauges appear after one completed window. Records the actual OpenCost Service name (installer: `opencost-<namespace>`; README: `opencost`). Versions and digests go to the report. This is the regression baseline for X-01 |
| D-02 | **Name chain.** For each model print: the `llm-d.ai/model` pod label, the engine `model_name` label, the model LiteLLM sends to the router, and LiteLLM's `model` label. Repeat with an engine started without `--served-model-name` | Pod label, engine `model_name` and LiteLLM `model` are equal (F7). If the stock guide overlay does not set `--served-model-name`, record whether installer check 4 fails **and** whether OpenCost's own join still resolves the names (L:O-15). Misconfigured variants (wrong `INFERENCE_MODEL_LABEL`, engine without a matching name) fail installer check 4 and show up as unmatched keys, never as silent zeros. Outcome decides recipe change 1 |
| D-03 | **Attribution on the recipe's release, and version floor.** Add the attribution variables to the recipe's release (build under test). Re-run the installer in validation mode. Run L:P-02, P-08, P-09 on this topology, at the latest LiteLLM and at v1.90.2 | Pod ready, existing gauges still present, the validation run passes **and leaves the attribution settings in place**. LiteLLM labels as the LiteLLM plan expects (team on `team_alias`, workload on `api_key_alias`, body `user` on `end_user`, `user_email` absent, `/metrics/` authenticated, an unauthenticated scrape refused); the label that the guide's key-level `user_id` lands on is recorded (expected `user`). A table of which settings and labels exist on v1.90.2 and on latest gives the **minimum LiteLLM version** the recipe may state. Records whether the chart can mount a ConfigMap |

### 6.2 Delta and smoke

| ID | Case | Procedure | Pass criteria |
|---|---|---|---|
| X-01 | **Existing recipe output unchanged** | Same traffic and fixed window with the control build and with the build under test, attribution off and then on | `llm_total_hourly_cost`, `llm_cost_per_million_tokens` (every `phase` and `allocation_method`), `llm_cache_savings_fraction`, `/inferenceCost/total` and `.../timeseries?aggregate=model_name` are identical across builds and with attribution on or off (L:A-03). No `llm_dimension_*` series when attribution is off. The smallest safe query window with the recipe's default timing is recorded |
| X-02 | **Upgrade continuity** | Upgrade the running recipe release from the control image to the build under test, with attribution added, under steady traffic. Then downgrade | No gap or reset in the existing `llm_*` series across the upgrade; attribution starts without a manual step; downgrade returns to control behaviour |
| X-03 | **Reconciliation gates on the recipe deployment** | Run L:O-03 (both release gates, both bases) and L:O-19 (tenant x workload x user matrix) through LiteLLM to the router to the engine, V0 | Same criteria as the LiteLLM plan: model-level total with attribution on equals the model total; tenant rows plus `__unmetered__` plus `__unidentified__` equal that total on `allocation` and `usage`; every matrix cell equals the oracle. The wiring of the recipe (labels, namespaces, names) does not break the gates |
| X-04 | **Shared infrastructure** | Router EPP and Envoy carry `llm-d.ai/inference-shared=true`. Run X-03's traffic with LiteLLM pods (i) not labelled and (ii) labelled | `allocation` basis carries each model's share of shared infrastructure, `usage` basis does not (recipe README). The two release gates hold in both (i) and (ii). Record how row costs change between (i) and (ii); this is the data for recipe change 5 |
| X-05 | **Two pools, one model name** | Pools A and B serve the same model; LiteLLM balances across both. (a) With `INFERENCE_ATTRIBUTION_NAMESPACE_MAP`. (b) Without it. Then `aggregate=tenant_id` with `filter=namespace:"<pool>"` for each pool | (a) exact via the map; (b) proportional split by engine token share, each part priced at its own namespace rate, rows `approximate`; in both, tenant rows plus remainder equal each namespace's cost (L:O-08, O-09). The namespace filter returns only that pool's rows. The recipe's UI Allocation view by `llm-d.ai/model` is unchanged |
| X-06 | **P/D counters** [B] | `pd-disaggregation` guide, 1 prefill and 1 decode pod. One request; read `vllm:prompt_tokens_total` and `vllm:generation_tokens_total` on **each role** | Record per role. The question is whether both roles report the full prompt, as SGLang did in #3952. LiteLLM's counters equal the client-visible `usage` either way. Expected today: Discover |
| X-07 | **P/D coverage and rates** [B] | Use X-06's deployment and traffic. Read `llm_dimension_token_coverage` for input and output. Compare the per-token rates in `llm_cost_per_million_tokens` (`phase` prompt and generation, `allocation_method`) with the model total | (a) Coverage reads about 1.0 in both directions. If X-06 showed both roles report the full prompt and input coverage reads about 0.5, that is **FAIL**: the engine reference must not sum roles. OpenCost today excludes by SGLang's `engine_type`; whether vLLM P/D needs the same is decided here, and the fix is in OpenCost. (b) Rate sanity: input and output rates times total tokens equal the model cost on both bases, and `allocation_method` is `compute_time` or a documented fallback, not empty. A wrong rate makes tenant cost wrong even when the attribution arithmetic is right (a model-level question, recorded here because P/D is where it is most likely) |
| X-08 | **Timeout after prefill through the router** [B] | The #3952 case (L:G-06) with the router in the path: `request_timeout` 3 s, prompt about 1,450 tokens, long forced generation, non-streamed | Record whether the router cancels upstream and how many tokens the engine still generates after the cut. LiteLLM's counter delta is 0 (gap C1, C2) and the difference lands in `__unmetered__`, not with a tenant and not nowhere (L:O-04). Expected today: GAP on the counters; cancellation behaviour: Discover |
| X-09 | **Forged router control headers** | A client sends `x-llm-d-inference-fairness-id: <other tenant>`, `x-llm-d-inference-objective: <high priority>`, `x-llm-d-model-name-rewrite: <other model>`, and the deprecated `x-gateway-*` aliases. (a) `forward_client_headers_to_llm_api: false`. (b) `true`, as Claude Code requires. Read the router's `fairness_id`, priority and `target_model_name` | (a) None reaches the router. (b) Client `x-*` headers reach the router: the router's priority and fairness queue become client-controlled, and a model rewrite changes what the engine runs against what LiteLLM metered (those tokens are unmatched and land in `__unmetered__`). LiteLLM's `tenant_id` remains key-derived, so attribution rows do not change. Expected today: (a) PASS, (b) GAP, tracked as C13 |

---

## 7. Automation, reporting and exit criteria

**Harness.** The LiteLLM plan's harness, extended to drive the recipe installer (pricing file, `-y`, both OpenCost builds), read per-role pod counters for P/D, and read the router's `/metrics` for X-09.

**Cadence**

| Suite | Trigger |
|---|---|
| D-01 to D-03, X-01 to X-05 (Tier A) | Merge queue for `pkg/inferencecost`, the prometheus source and `core/pkg/source`, and for changes to the llm-d recipe files once they exist |
| X-06 to X-08 (Tier B), X-09 | On llm-d, router chart, LiteLLM or vLLM version bump; before each release; manual |
| D-03 version floor | On every new LiteLLM release the recipe wants to support |

**Run report.** The LiteLLM plan's report, plus: both OpenCost image digests; llm-d, router chart and simulator versions; the name chain table (D-02); the version floor table (D-03); the per-role counters (X-06); the Section 8 items proven by the run.

**Exit criteria**

- No FAIL in D-01 to D-03 and X-01 to X-07. X-03 passes both release gates on both bases.
- X-01 passes: the existing recipe output is unchanged.
- X-06, X-07 and X-09 are not left at "Discover".
- For X-08, the missing tokens land in `__unmetered__`.
- The Tier B cases have been run at least once on real engines.

---

## 8. What the tests will drive in the llm-d recipe

The aim is to extend `guides/recipes/observability/inferencecost` with attribution. Each change is proven necessary or unnecessary by a case.

| # | Recipe change | Proven by |
|---|---|---|
| 1 | Make `--served-model-name` equal to `llm-d.ai/model` in the documented overlays, or relax installer check 4 if OpenCost canonicalizes the names | D-02 |
| 2 | A ServiceMonitor (or scrape job) for LiteLLM `/metrics/` with a credential from a secret, in `manifests/` | D-03 |
| 3 | Installer options to enable attribution (series and label names, sentinels, `ADMIN_TOKEN` from a secret, user aggregation off by default), and a way to mount the producers config file if the chart cannot | D-03 |
| 4 | State the minimum LiteLLM version and the settings it needs (`enable_end_user_cost_tracking_prometheus_only`, `prometheus_exclude_labels`, `require_auth_for_metrics_endpoint`); fix the guide's key example, since key-level `user_id` is not the user dimension | D-03 |
| 5 | State whether LiteLLM pods carry `llm-d.ai/inference-shared` and what that does to allocation-basis cost | X-04 |
| 6 | State the engine counter handling for P/D, and the safe query window | X-06, X-07, X-01 |
| 7 | Document the header rules for LiteLLM (strip, allowlist) and that router-side model rewrites are unsupported for gateway-metered models | X-09 |

---

## 9. Risks and open decisions

| # | Item | Decision needed |
|---|---|---|
| 1 | **Where the recipe change lands and who owns it.** The recipe is in the llm-d repository and pins a moving `develop-latest` digest. Attribution needs a published OpenCost image, so the recipe PR can only follow the OpenCost release | Agree an owner and the sequence with the llm-d maintainers |
| 2 | **GPU capacity.** The shipped guides need four GPUs (baseline) or five (P/D); the lab has two L4s. X-06 to X-08 need a small model and a local overlay, and P/D needs two GPUs | Confirm lab capacity and a named owner with @sugix |
| 3 | **LiteLLM version floor.** The guide validates v1.90.2; the attribution labels and settings may not exist there | Set the minimum from D-03 and update the llm-d guide |
| 4 | **Simulator fidelity.** Aborted requests do not update counters and P/D is latency only | Keep the [B] marking strict |
| 5 | **Container policy.** The guide's Postgres and Redis images are from the default registry; router metrics ship unauthenticated | Use compliant images in the lab, record deviations, raise both with the llm-d maintainers |
| 6 | **Moving targets.** The recipe, guides and router change weekly; the control image is a moving tag | Record digests per run and re-run D-01 to D-03 first on every bump |
| 7 | **Deferred scope.** Producer choice (LiteLLM counters versus the router's `fairness_id` histograms) is left open. It matters only if the recipe wants to document more than one producer | Revisit when the recipe change is planned |

---

## 10. Traceability

| llm-d or recipe item | Cases |
|---|---|
| Recipe join key `model_name:namespace`, `llm-d.ai/model`, `--served-model-name` | D-02 |
| Installer checks and idempotency | D-01, D-03 |
| `llm_*` gauges and model-level API | D-01, X-01, X-02 |
| `llm-d.ai/inference-shared` and shared cost | X-04 |
| Per-cluster OpenCost, same model in two namespaces | X-05 |
| LiteLLM guide (api_base, replicas, versions, key example) | D-03 |
| Router control headers and strip-at-ingress guidance | X-09 |
| Cancellation after dispatch | X-08 |
| P/D disaggregation | X-06, X-07 |
| Attribution release gates on the recipe deployment | X-03 |
| Requirements F7, F9 | D-02, X-08 |
