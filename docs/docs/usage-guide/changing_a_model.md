---
title: "Changing a Model"
sidebar_position: 8
---

## Changing a model in PR-Agent

The [model catalog](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/algo/__init__.py) records model metadata. Use `pr-agent doctor` to check your configured routes and credentials before running a command.
The current default model and fallback tier are defined in the [configuration file](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/configuration.toml).
To use different models, edit these fields in that file:

```toml
[config]
model = "..."
fallback_models = ["..."]
```

Keep `fallback_models` different from `model`, or set it to `[]` for no backup model. Listing the
primary model again only runs a failed call on the same model, so each fallback-eligible failure
repeats. A request the provider rejects (a 429, a 5xx answer or a connection error) is already
retried on the same model up to `config.num_retries` times (default 4) before the fallback models
are tried, waiting for the provider's `Retry-After` (up to 30 seconds) or with exponential backoff
between attempts. Set it to `0` to move to the fallback models at once.

`/describe`, `/add_docs`, `/generate_labels`, `/update_changelog`, `/ask`, `/ask_line`, and `/help`
reject responses with
`finish_reason="length"` before publication and use the existing failure and fallback handling.
If every model attempt fails, they do not publish the truncated result. For large-PR `/describe`,
successful chunks can still produce an output with an incomplete-coverage notice when other chunks
fail. If all chunks fail or the final description is truncated, the overall attempt must recover
through a fallback model before publication. Normal completed responses keep the same model-call count;
fallback attempts can increase latency and token cost.

To see which of these models actually handled a given PR, enable `config.output_run_details` (see [Additional configurations](./additional_configurations.md#showing-the-agent-run-details)).
To send small pull requests to a cheaper model, see [Routing small pull requests to a cheaper model](#routing-small-pull-requests-to-a-cheaper-model).

PR-Agent uses native model adapters with provider-specific routes. The model ID,
endpoint and authentication method must match a supported route. The primary and fallback
models can use different supported providers, each with its own host credentials. The default OpenAI Chat route
supports `gpt-6.1-sol`, `gpt-6-luna`, and `gpt-6.3-astra` with the first-party OpenAI endpoint.

Move retained model settings from `[litellm]` to `[ai]` and change environment keys
from `LITELLM__*` to `AI__*`. Keep provider credentials in their provider sections.
Refer to [model telemetry and migration](./additional_configurations.md#custom-callbacks)
when updating a deployment.

Fireworks serverless GPT-OSS 120B and Vertex AI Gemini 2.5 Pro are excluded from
this cutover. Choose an approved route in the host's model configuration before
upgrading.

For first-party OpenAI Chat, use `gpt-6.1-sol`, `gpt-6-luna`, or `gpt-6.3-astra`.
Add `openai/responses/` to choose the Responses API for Sol or Luna.
Set `OPENAI_API_KEY` or `openai.key` in the host configuration.

For an OpenAI-compatible Chat Completions gateway, set the host's `openai.api_base`
to its API root, set `openai.key` to the gateway credential, and use
`openai/<gateway-model-id>`. The URL can use HTTPS, or HTTP on a loopback
address. Set `config.custom_model_max_tokens` to the verified context limit
if the gateway model has no built-in limit. Responses still requires the
first-party endpoint. Run `pr-agent doctor` to check the configured route.

:::warning[Credential isolation boundary]
PR-Agent captures supported provider settings, credentials and request headers per handler.
Set provider endpoints and credentials through the corresponding deployment settings or
environment variables. Use the host's `AI.EXTRA_HEADERS` for explicit request headers.
Keep deployment-owned credentials and endpoint configuration stable while requests run.
:::

### OpenAI Flex Processing

To reduce costs for non-urgent/background tasks, enable Flex Processing:

```toml
[ai]
extra_body='{"service_tier": "flex"}'
```

See [OpenAI Flex Processing docs](https://platform.openai.com/docs/guides/flex-processing) for details.

### Chat template options

The native handler accepts a string `service_tier` in `ai.extra_body` on routes
that support it. A configured OpenAI-compatible Chat Completions gateway also
accepts `chat_template_kwargs` as an object, `thinking_token_budget` as a
nonnegative integer, and `processing_mode` as a string when the gateway
supports those options.

### Azure

Use `azure/gpt-4o` for Azure Chat Completions, or `azure/responses/gpt-4o`
for Azure Responses. Keep fallbacks in the same API family. Use a direct
Azure resource endpoint and a key, a literal Entra token, a supported
`oidc/env/` selector, or explicit `[azure_ad]` client-secret settings. The
first-party endpoint also supports complete Entra client-secret or username and
password settings supplied through the host environment.

```toml
[config]
model = "azure/gpt-4o"
fallback_models = []

[openai] # host settings
api_type = "azure"
api_base = "https://your-resource.openai.azure.com"
api_version = "2024-06-01"
deployment_id = "your-gpt-4o-deployment"
key = "..."
```

Use API version `v1` or `2025-04-01-preview` for Responses and omit
deployment overrides. Run `pr-agent doctor` after migrating Azure settings.

### Ollama

You can run models locally through either [VLLM](https://docs.litellm.ai/docs/providers/vllm) or [Ollama](https://docs.litellm.ai/docs/providers/ollama)

E.g. to use a new model locally via Ollama, set in `.secrets.toml` or in a configuration file:

```toml
[config]
model = "ollama/qwen3.8:27b"
fallback_models=[]
reasoning_effort = "none" # disable thinking for this example
additional_reasoning_effort_models = ["ollama/qwen3.8:27b"]
custom_model_max_tokens=32768 # match the Ollama server's effective context window
duplicate_prompt_examples=true # will duplicate the examples in the prompt, to help the model to generate structured output

[ollama]
api_base = "http://localhost:11434" # or whatever port you're running Ollama on
```

Ollama's context window may be too small for PR-Agent prompts and pull-request diffs. Set `OLLAMA_CONTEXT_LENGTH` to suit your model and available memory. For the [`qwen3.8:27b` tag](https://ollama.com/library/qwen3.8:27b) used above, start the server with `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` to match the example's 32K budget rather than assuming the tag's full 256K context is available. [Ollama's context-length guide](https://docs.ollama.com/context-length) recommends at least 64K for coding and agent workloads when the model and available memory allow it.

Verify the effective context with `ollama ps` and set `custom_model_max_tokens` no higher than that context or the model's supported limit.

Qwen3.8 enables thinking by default. The example explicitly registers the tagged model for `reasoning_effort` forwarding even when LiteLLM lacks matching metadata; `"none"` maps to Ollama's [`think: false`](https://docs.ollama.com/capabilities/thinking). If you enable thinking, allow additional time and output-token headroom.

:::note[Evaluating local and hosted models]
PR-Agent can use many AI models, but complex code analysis requires reliable instruction following,
structured output, and sufficient context for the prompts and pull-request diffs.

Earlier PR-Agent testing found that the local models tested were better suited to experimentation
and learning (particularly the `ask` command) than to production-level code analysis. These findings
reflect the models available at the time (January 2025), not every newer model or deployment.

For production workflows, use a model that has demonstrated reliable results on your workload.
Hosted commercial models such as GPT-5, Claude Sonnet, and Gemini are established options. Before
using a local model in production, evaluate it on representative pull requests with the intended
PR-Agent commands. Check the quality and correctness of findings, structured-output reliability,
effective context budget, and latency. Local deployment also requires sufficient memory and compute;
model size, quantization, and serving configuration can affect the results.
:::

### Hugging Face

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use a model deployed with Hugging Face Inference Endpoints, such as [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it), set:

```toml
[config] # in configuration.toml
model = "huggingface/google/gemma-4-12B-it"
fallback_models=[]
reasoning_effort = "none" # avoid requesting thinking when forwarded
custom_model_max_tokens=32768 # example; use your deployed endpoint's supported input-token limit

[huggingface] # in .secrets.toml
key = "..." # your Hugging Face API key
api_base = "..." # the base URL for your Hugging Face inference endpoint
```

Deploy the selected model first (see the [verified Inference Endpoints deployment recipe](https://endpoints.huggingface.co/new/google/gemma-4-12B-it)), accept its access terms if required, and adjust `custom_model_max_tokens` to the endpoint's supported input-token limit, not its total context window.

Gemma 4's [vLLM reasoning mode](https://docs.vllm.ai/en/latest/features/reasoning_outputs/) is opt-in by default. PR-Agent only forwards `reasoning_effort` when reasoning support is recognized or explicitly configured; `"none"` avoids enabling thinking if the parameter is forwarded.

(you can obtain a Hugging Face access token from [here](https://huggingface.co/settings/tokens))

### Replicate

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use Llama 3 with Replicate, for example, set:

```toml
[config] # in configuration.toml
model = "replicate/meta/meta-llama-3-8b-instruct"
fallback_models=[]
custom_model_max_tokens=8000 # Set an explicit limit because the locked LiteLLM version has no metadata for this model.
[replicate] # in .secrets.toml
key = "..."
```

(you can obtain a Replicate API token from [here](https://replicate.com/account/api-tokens))

Also, review the [.secrets_template.toml](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/.secrets_template.toml) file for instructions on how to set keys for other models.

### Groq

To use a [GroqCloud model](https://console.groq.com/docs/models), prefix its model ID with `groq/`:

```toml
[config] # in configuration.toml
model = "groq/openai/gpt-oss-120b"
fallback_models = []
[groq] # in .secrets.toml
key = "..." # your Groq API key
```

(you can obtain a Groq key from [here](https://console.groq.com/keys))

### SambaNova

To use an available model on SambaCloud, set:

```toml
[config] # in configuration.toml
model = "sambanova/<model-id>"
fallback_models = []
[sambanova] # in .secrets.toml
key = "..." # your SambaNova api key
```

Replace `<model-id>` with an available chat model ID from the [SambaCloud model catalog](https://docs.sambanova.ai/docs/en/models/sambacloud-models), keeping the `sambanova/` prefix. If PR-Agent has no built-in input-token limit for that model, set `config.custom_model_max_tokens` to its verified positive input-token limit. The empty fallback list disables fallback models; if you configure any, use models available through their respective providers and configure the required credentials and endpoints. You can obtain a SambaNova key from [here](https://cloud.sambanova.ai/apis).

### xAI

To use xAI's models with PR-Agent, set:

```toml
[config] # in configuration.toml
model = "xai/grok-4.6"
fallback_models = [] # or any other model as fallback

[xai] # in .secrets.toml
key = "..." # your xAI API key
```

You can obtain an xAI API key from [xAI's console](https://console.x.ai/) by creating an account and navigating to the developer settings page.

The direct xAI route supports `xai/grok-4.5`, `xai/grok-4.5-latest`, `xai/grok-build-latest` and `xai/grok-4.6` with a 500,000-token context window. xAI publishes `grok-4.5-latest` and `grok-build-latest` aliases for Grok 4.5; Grok 4.6 currently has no published alias.

Grok 4.5 and Grok 4.6 are always-on reasoning models and honor `config.reasoning_effort` (`low`, `medium`, `high`; `"xhigh"` is supported on Grok 4.6 and later). PR-Agent sends `medium` by default; set `"high"` to restore xAI's native default. This setting is global, so changing it also affects other registered reasoning models. Unsupported values are clamped to the closest accepted level (`none`/`minimal` → `"low"`; `"max"`/`"xhigh"` on Grok 4.5 → `"high"`; `"max"` on Grok 4.6 → `"xhigh"`).

### Vertex AI

The retired Vertex AI Gemini 2.5 Pro route is excluded from the native cutover.
The first-party Gemini Developer API is a separate route with its own credentials
and models. See [Google AI Studio](#google-ai-studio).

### Google AI Studio

To use [Google AI Studio](https://aistudio.google.com/) models, set the relevant models in the configuration section of the configuration file:

```toml
[config] # in configuration.toml
model="gemini/gemini-3.8-flash"
fallback_models=[]

[google_ai_studio] # in .secrets.toml
gemini_api_key = "..."
```

If you don't want to set the API key in the .secrets.toml file, you can set the `GOOGLE_AI_STUDIO.GEMINI_API_KEY` environment variable.

The native Developer API route supports `gemini/gemini-2.5-pro`,
`gemini/gemini-3-flash-preview`, `gemini/gemini-3.7-flash` and
`gemini/gemini-3.8-flash`. Keep fallbacks within that set.

### Anthropic

To use Anthropic models, set the relevant models in the configuration section of the configuration file:

```toml
[config]
model="anthropic/claude-sonnet-5"
fallback_models=[]
```

And also set the api key in the .secrets.toml file:

```toml
[anthropic]
KEY = "..."
```

Use the first-party Anthropic Messages endpoint. The configured route accepts
`anthropic/claude-sonnet-5`, `anthropic/claude-opus-4-6` and
`anthropic/claude-opus-4-8`. Set `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`,
or the host's `anthropic.key`.

### Amazon Bedrock

The configured native Runtime route is
`bedrock/converse/anthropic.claude-3-5-sonnet-20240620-v1:0` with a region and
static SigV4 credentials or AWS workload credentials enabled through `AWS_USE_IMDS=true`.
The workload sources are EC2 IMDSv2, standard container-role metadata, and
an IAM role with a web identity token file.
Use `ai.model_id` for the primary model or `ai.model_ids` for an individual
model's matching regional inference profile. The separate `bedrock_mantle/openai.gpt-oss-120b` route
uses a regional Mantle endpoint and bearer authentication.

> Except for the Converse guardrail settings, the examples below describe earlier
> LiteLLM-based Bedrock releases. Profile-based credential chains, application
> profiles, PrivateLink and other model IDs require separate route support.

To use Amazon Bedrock and its foundational models, add the below configuration:

```toml
[config] # in configuration.toml
model="bedrock/us.anthropic.claude-sonnet-4-6"
fallback_models=[]

[aws]
AWS_ACCESS_KEY_ID="..."
AWS_SECRET_ACCESS_KEY="..."
AWS_REGION_NAME="us-east-1"
```

This example uses the US cross-region inference profile for [Claude Sonnet 4.6](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-6.html). Enable model access and allow invocation of the profile and its destination foundation models as shown below.

You can also use the new Meta Llama 4 models available on Amazon Bedrock:

```toml
[config] # in configuration.toml
model="bedrock/us.meta.llama4-scout-17b-instruct-v1:0"
fallback_models=["bedrock/us.meta.llama4-maverick-17b-instruct-v1:0"]
```

Kimi K3 is also available on Amazon Bedrock:

```toml
[config] # in configuration.toml
model="bedrock/moonshotai.kimi-k3"
fallback_models=["bedrock/us.moonshotai.kimi-k3"]
```

Use the bare `bedrock/moonshotai.kimi-k3` id where it's directly available, the `us.` cross-region
prefix to route across US regions, or the `global.` prefix to let Bedrock route across all
supported regions. To call it through the Bedrock Converse API instead of the classic runtime,
prefix the model id with `bedrock/converse/`, e.g. `bedrock/converse/us.moonshotai.kimi-k3`.

Grok 4.3 is available through Amazon Bedrock Mantle rather than the classic Bedrock runtime:

```toml
[config] # in configuration.toml
model="bedrock_mantle/xai.grok-4.3"
fallback_models=[]
```

Bedrock Mantle uses the same AWS credential sources, but its IAM permissions differ from the classic runtime. See
the [AWS Mantle inference permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/inference.html).

#### Using IAM Role Credentials (Recommended on AWS Compute)

When running PR-Agent on AWS infrastructure (EC2, ECS/Fargate, EKS with IRSA, Lambda, or any self-hosted GitHub Actions runner on AWS), the instance or task already has an IAM role attached. You can use those ambient credentials directly instead of storing long-lived static keys.

Set `AWS_USE_IMDS=true` in the environment. PR-Agent will resolve credentials via boto3's standard provider chain, which handles all AWS compute contexts transparently:

| Compute context | Mechanism |
|---|---|
| EC2 instance with IAM role | IMDSv2 (169.254.169.254) |
| ECS / Fargate task role | Task metadata endpoint |
| EKS pod with IRSA | Web identity token + STS |
| Lambda function | Runtime-injected credentials |

Credential discovery runs during handler initialization. Before each eligible SigV4 request, refresh through the
same boto3 credentials object runs in a background thread. Non-AWS and bearer-authenticated requests do not trigger
this refresh. PR-Agent passes a request-local snapshot to LiteLLM without writing credentials into the process
environment. Constructor discovery and credential-file fingerprinting remain synchronous.

AWS calls using this provider chain remain serialized within a handler, including any static-credential retry.
Cancelling a request does not stop an already-running boto3 refresh, but its result cannot overwrite the handler's
credentials or static-fallback decision. A separate lock serializes SDK refreshes, including cancelled callers'
unfinished work. Refresh uses the event loop's shared default executor: blocked operations and workers waiting for
the SDK lock after repeated cancellations can delay unrelated executor work and process shutdown. No service-wide
worker quota or additional SDK timeout is introduced.

The same opt-in is required for other boto3 provider-chain sources, including `AWS_PROFILE` and shared credentials
files. LiteLLM-specific `AWS_PROFILE_NAME` and `AWS_ROLE_NAME` selectors are not supported because they can override
request-local credentials; unset them and use `AWS_USE_IMDS=true` instead.

When upgrading from implicit LiteLLM credential-chain discovery, set `AWS_USE_IMDS=true` explicitly. Without this
opt-in, PR-Agent only uses complete static credentials from settings or environment credentials captured when the
handler is initialized; it does not ask LiteLLM to discover a role or profile at request time.

For classic Bedrock, a supported model ARN supplies the request region ahead of environment/settings regions, including during static-credential retries. Converse also uses a captured `litellm.model_id` ARN, or a region/model path when `model_id` is absent; Invoke does not derive its region from the separate `model_id`. Otherwise, without `AWS_USE_IMDS=true`, set `aws.AWS_REGION_NAME`, `AWS_REGION_NAME`, `AWS_REGION`, or `AWS_DEFAULT_REGION`. Complete environment credentials alone do not enable region discovery from boto3 profiles or LiteLLM's default region. Static credentials in `[aws]` still require `AWS_REGION_NAME`.

For Bedrock Mantle without IMDS or complete static credentials, the region comes from `BEDROCK_MANTLE_REGION`, `AWS_REGION_NAME`, `aws.AWS_REGION_NAME`, or `AWS_REGION`, then defaults to `us-east-1`; `AWS_DEFAULT_REGION` alone does not change that default. A `BEDROCK_MANTLE_API_BASE` on the standard host `https://bedrock-mantle.<region>.api.aws` supplies the region and overrides these sources; a custom endpoint host does not. Complete static credentials and opted-in boto3 discovery retain the AWS region policy described above.

Without `AWS_USE_IMDS=true`, environment authentication follows LiteLLM's `AWS_SESSION_TOKEN` selection. The legacy `AWS_SECURITY_TOKEN` alias is recognized only by the opted-in boto3 chain, which prefers it over `AWS_SESSION_TOKEN` when both are nonempty.

Bedrock bearer tokens must come from handler-captured credentials rather than process-wide LiteLLM fallback, and `AWS_BEARER_TOKEN_BEDROCK` must be unset for `sagemaker_chat` and `sagemaker_nova` routes.

When resolving credentials through profiles with `AWS_USE_IMDS=true`, PR-Agent does not execute
`credential_process` in the selected profile or its `source_profile` chain. If such a process is configured,
PR-Agent uses complete static credentials from `[aws]` (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and
`AWS_REGION_NAME`, plus `AWS_SESSION_TOKEN` when required) instead; without them, credential resolution fails.
This restriction does not apply when using complete environment credentials captured at handler initialization.

Workload token files selected by `AWS_WEB_IDENTITY_TOKEN_FILE`, profile `web_identity_token_file`, or
`AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE` must be controlled by the deployment, not switched between tenants.
PR-Agent retains native token reload and credential refresh from the selected source; it does not freeze token
contents or detect a different identity replacing the contents at the same path. Use separately controlled
credential sources and appropriate process/container isolation for distinct workload identities, or supply
explicit request-local credentials. Request-local configuration is not an isolation boundary against arbitrary
code running in the same process.

Minimal GitHub Actions step for review only (no AWS secret keys required):

```yaml
- uses: the-pr-agent/pr-agent@main
  env:
    GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
    AWS_USE_IMDS: "true"
    CONFIG__MODEL: "bedrock/us.anthropic.claude-sonnet-4-6"
    CONFIG__FALLBACK_MODELS: "[]"
    GITHUB_ACTION_CONFIG__AUTO_DESCRIBE: "false"
    GITHUB_ACTION_CONFIG__AUTO_IMPROVE: "false"
    # AWS_REGION_NAME: us-east-1  # optional if the instance metadata provides it
```

The IAM role must have `bedrock:InvokeModel` permission on the inference profile and its destination foundation models. For the US profile invoked from `us-east-1`, replace `123456789012` with your AWS account ID:

```json
{
  "Effect": "Allow",
  "Action": "bedrock:InvokeModel",
  "Resource": [
    "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-6",
    "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-6",
    "arn:aws:bedrock:us-east-2::foundation-model/anthropic.claude-sonnet-4-6",
    "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-sonnet-4-6"
  ]
}
```

If you also configure static keys in `[aws]`, they serve as an automatic fallback when ambient credentials cannot be resolved or a SigV4 call using the opted-in provider chain raises an authentication or permission error. Transient service errors, timeouts, and rate limits keep the ambient credentials for the normal retry path. This applies to Bedrock, Bedrock Mantle, and SageMaker routes, using only the static credentials captured by the handler.

#### Custom Inference Profiles

To invoke an [application inference profile](https://docs.aws.amazon.com/bedrock/latest/userguide/cost-mgmt-application-inference-profiles.html) with a classic `bedrock/` model (for cost allocation tags and other configuration settings), set `model_id` to the profile ARN in your configuration:

```toml
[config] # in configuration.toml
model="bedrock/us.anthropic.claude-sonnet-4-6"
fallback_models=[]

[aws]
AWS_ACCESS_KEY_ID="..."
AWS_SECRET_ACCESS_KEY="..."
AWS_REGION_NAME="..."

[ai]
model_id = "your-application-inference-profile-arn"
```

The `litellm.model_id` parameter applies only to classic `bedrock/` calls made through the `bedrock-runtime` APIs. It does not apply to `bedrock_mantle/`; for cost allocation with the Mantle Chat Completions and Responses APIs, use [Amazon Bedrock Projects](https://docs.aws.amazon.com/bedrock/latest/userguide/cost-mgmt-projects.html).

The profile is sent only with requests for the model set in `config.model`. Models in `config.fallback_models` do not use it, so a fallback is never routed to the primary model's inference profile.

To give a fallback its own application inference profile, list it in `litellm.model_ids`, keyed by the exact model name. An entry in `model_ids` takes priority for that model; `model_id` still applies to `config.model` when it has no entry. A model that is in neither gets no profile.

```toml
[ai]
model_ids = {"bedrock/us.anthropic.claude-sonnet-4-6" = "your-primary-profile-arn", "bedrock/qwen.qwen3-235b-a22b-2507-v1:0" = "your-fallback-profile-arn"}
```

##### Prompt caching and run cost with an ARN

Prompt caching and run-cost estimation identify the model by name, so an opaque application
inference profile ARN needs extra configuration:

- Add the ARN to `claude_adaptive_thinking_models_override` (or
  `claude_extended_thinking_models_override` for extended thinking) so PR-Agent treats it as
  Claude and forwards `cache_control_injection_points`. See [Claude 5 thinking with an
  application inference profile ARN](#claude-5-thinking-with-an-application-inference-profile-arn).
- An opaque profile ARN can leave run cost unavailable. Use a provider-reported amount
  or a verified model identity and usage to report cost. Leave `[ai] base_models` empty.

#### Claude 5 thinking with an application inference profile ARN

Claude Sonnet 5 on Bedrock is invoked through an inference profile rather than a direct
foundation-model id. When that profile is an application inference profile, its ARN is an
opaque value that carries no model name. Add that ARN to
`claude_adaptive_thinking_models_override` so PR-Agent and LiteLLM both treat it as an
adaptive-thinking model:

Use the ARN as the model id and repeat that exact value in the override:

```toml
[config] # in configuration.toml
model = "bedrock/converse/arn:aws:bedrock:eu-central-1:<account-id>:application-inference-profile/<profile-id>"
enable_claude_adaptive_thinking = true
claude_adaptive_thinking_models_override = [
    "bedrock/converse/arn:aws:bedrock:eu-central-1:<account-id>:application-inference-profile/<profile-id>"
]
```

The override is additive, so named Claude models in the same fallback chain continue to use
built-in detection. PR-Agent also registers each override with LiteLLM, preventing LiteLLM from
converting the adaptive payload to the legacy `budget_tokens` shape that Bedrock rejects.

ARNs only need the override when the suffix is opaque. An ARN that embeds the model family,
for example `...:inference-profile/us.anthropic.claude-sonnet-5`, normalises to a string the
adaptive regex already matches.

#### Using a Custom VPC Endpoint (PrivateLink)

To route Bedrock traffic through a VPC interface endpoint instead of the public `bedrock-runtime` endpoint, set `AWS_BEDROCK_RUNTIME_ENDPOINT` either as an environment variable or in `[aws]`:

```toml
[aws]
AWS_BEDROCK_RUNTIME_ENDPOINT="https://bedrock-runtime.us-east-1.amazonaws.com"
```

#### Guardrails

To apply an [Amazon Bedrock Guardrail](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-use-converse-api.html) to every request, use a `bedrock/converse/` model and set:

```toml
[bedrock]
guardrail_identifier = "your-guardrail-id"
guardrail_version = "1"
guardrail_trace = "disabled" # or "enabled" / "enabled_full"
```

or the equivalent environment variables `BEDROCK__GUARDRAIL_IDENTIFIER` and `BEDROCK__GUARDRAIL_VERSION`. The `[bedrock]` section is host-only and cannot be overridden from a repository's `.pr_agent.toml`. When a guardrail is configured, every Bedrock model (including fallback models) must use the explicit `bedrock/converse/` prefix; other Bedrock routes (`bedrock/invoke/`, unprefixed `bedrock/<model>`, `bedrock_mantle/`) fail instead of running without the guardrail. A fallback model on a non-Bedrock provider runs without the guardrail.

See [ai](https://docs.litellm.ai/docs/providers/bedrock#usage) documentation for more information about the environment variables required for Amazon Bedrock.

### DeepSeek

To use deepseek-v4 model with DeepSeek, for example, set:

```toml
[config] # in configuration.toml
model = "deepseek/deepseek-v4-pro"
fallback_models=["deepseek/deepseek-v4-flash"]
```

and fill up your key

```toml
[deepseek] # in .secrets.toml
key = "..."
```

(you can obtain a deepseek-v4 key from [here](https://platform.deepseek.com/api_keys))

### CompactifAI

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use [CompactifAI](https://docs.compactif.ai/), select a model with LiteLLM's
`compactifai/` prefix, for example:

```toml
[config] # in configuration.toml
model = "compactifai/glm-5-3"
fallback_models = ["compactifai/glm-5-2"]
reasoning_effort = "high"
additional_reasoning_effort_models = ["compactifai/glm-5-3", "compactifai/glm-5-2"]
```

Set `config.custom_model_max_tokens` to a positive limit for PR-Agent's
context-window budgeting, within the verified limits of your CompactifAI
deployment. This is required until the selected model's input limit is available
in PR-Agent's registry or the installed LiteLLM metadata.
CompactifAI's public model pages do not currently specify those limits.

PR-Agent also caps the effective budget with `config.max_model_tokens`. To use a
larger verified budget, raise both `config.custom_model_max_tokens` and
`config.max_model_tokens` as needed; the effective limit is the smaller value.

This budgeting limit is not the amount of space available for the changed-code diff.
PR-Agent reserves output tokens and subtracts fixed prompt tokens before fitting
the diff, so its usable capacity is lower. Account for these reservations when
choosing your verified limits.

Provide your API key in `.secrets.toml`:

```toml
[compactifai]
key = "..."
```

Alternatively, set `COMPACTIFAI__KEY` or LiteLLM's native `COMPACTIFAI_API_KEY`
environment variable. The configured key takes precedence over the native
environment variable. LiteLLM uses `https://api.compactif.ai/v1` automatically;
no OpenAI API key or endpoint override is required.

Other [available models](https://docs.compactif.ai/models/) include
`compactifai/quasar-438b`. When selecting it, include that model ID in
`config.additional_reasoning_effort_models` as well. The explicit list enables
reasoning when the installed LiteLLM metadata does not yet recognize these models.
Use `"high"`, which is supported by GLM-5.2, GLM-5.3 and Quasar-438B; PR-Agent's
default `"medium"` is not a supported effort for these models. See the
[GLM-5.3](https://docs.compactif.ai/models/glm_5_3/),
[GLM-5.2](https://docs.compactif.ai/models/glm_5_2/) and
[Quasar-438B](https://docs.compactif.ai/models/quasar_438b/) documentation.

### GLM (Z.AI)

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use GLM models with Z.AI (Zhipu), for example, set:

```toml
[config] # in configuration.toml
model = "zai/glm-5.2"
fallback_models=[]
```

and fill up your key

```toml
[zai] # in .secrets.toml
key = "..."
```

(you can obtain a Z.AI API key from [here](https://z.ai/))

### Kimi (Moonshot)

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use Kimi models with Moonshot, for example, set:

```toml
[config] # in configuration.toml
model = "moonshot/kimi-k3"
fallback_models=[]
```

and fill up your key

```toml
[moonshot] # in .secrets.toml
key = "..."
```

(you can obtain a Moonshot API key from [here](https://platform.moonshot.ai/))

If you are on the China endpoint instead, add `api_base = "https://api.moonshot.cn/v1"` under `[moonshot]`.

### Qwen (DashScope)

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use Qwen models with Alibaba DashScope, for example, set:

```toml
[config] # in configuration.toml
model = "dashscope/qwen3.8-max"
fallback_models=[]
```

and fill up your key

```toml
[dashscope] # in .secrets.toml
key = "..."
```

(you can obtain a DashScope API key from [here](https://dashscope.console.aliyun.com/))

### Xiaomi MiMo

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use Xiaomi MiMo models, for example, set:

```toml
[config] # in configuration.toml
model = "xiaomi_mimo/mimo-v2.5"
fallback_models=[]
```

and fill up your key

```toml
[xiaomi_mimo] # in .secrets.toml
key = "..."
```

(you can obtain a Xiaomi MiMo API key from [here](https://platform.xiaomimimo.com/#/docs))

### OpenCode Go

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use models from an [OpenCode Go](https://opencode.ai/docs/console/go/) subscription, for example, set:

```toml
[config] # in configuration.toml
model = "opencode_go/deepseek-v4.1-flash"
fallback_models=[]

[ai] # in configuration.toml
add_session_id_to_requests = true
```

OpenCode Go rejects requests without an `x-opencode-session` header (`MissingSessionID`). `add_session_id_to_requests` sends one per PR, see [Grouping model requests by PR](./additional_configurations.md#grouping-requests-by-pr-in-litellm). To use a fixed session instead, set `extra_headers='{"x-opencode-session": "<session id>"}'` in the `[ai]` section.

and fill up your key

```toml
[opencode_go] # in .secrets.toml
key = "..."
```

You can also set the `OPENCODE_API_KEY` (or `OPENCODE_GO_API_KEY`) environment variable instead.

:::note[Reasoning models can stall on OpenCode Go]
On large PRs, `deepseek-v4.1-flash` and `deepseek-v4-pro` have been seen streaming reasoning for over 10 minutes without returning an answer, so the request ends in `litellm.Timeout`. Using a different model such as `opencode_go/glm-5.3-flash`, or setting `reasoning_effort = "none"` in the `[config]` section, avoids it.
:::

### DeepInfra

To use DeepSeek model with DeepInfra, for example, set:

```toml
[config] # in configuration.toml
model = "deepinfra/deepseek-ai/DeepSeek-R1-Distill-Llama-70B"
fallback_models = ["deepinfra/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"]
[deepinfra] # in .secrets.toml
key = "..." # your DeepInfra api key
```

(you can obtain a DeepInfra key from [here](https://deepinfra.com/dash/api_keys))

### Mistral

To use models like Mistral or Codestral with Mistral, for example, set:

```toml
[config] # in configuration.toml
model = "mistral/mistral-small-latest"
fallback_models = ["mistral/mistral-medium-latest"]
[mistral] # in .secrets.toml
key = "..." # your Mistral api key
```

(you can obtain a Mistral key from [here](https://console.mistral.ai/api-keys))

### Codestral

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

To use Codestral model with Codestral, for example, set:

```toml
[config] # in configuration.toml
model = "codestral/codestral-latest"
fallback_models = []
[codestral] # in .secrets.toml
key = "..." # your Codestral api key
```

(you can obtain a Codestral key from [here](https://console.mistral.ai/codestral))

### Databricks

The native route supports workspace Chat Completions with a personal access token or OAuth
machine-to-machine credentials. Set `DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET`
for OAuth. When both are present alongside a token, the handler verifies the OAuth
exchange before using the token for inference.

To use a model hosted on Databricks (e.g. an Azure Databricks serving endpoint), set:

```toml
[config] # in configuration.toml
model = "databricks/<endpoint-name>"
fallback_models = []
[databricks] # in .secrets.toml
api_key = "..." # your Databricks personal access token (PAT)
api_base = "https://adb-xxxx.azuredatabricks.net/serving-endpoints" # your workspace serving-endpoints URL
```

Replace `<endpoint-name>` with the name of an available chat model serving endpoint in your workspace. For Databricks-hosted models, consult the model catalog for your cloud ([Azure](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/foundation-model-apis/supported-models), [AWS](https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/supported-models), or [Google Cloud](https://docs.databricks.com/gcp/en/machine-learning/foundation-model-apis/supported-models)) and confirm that the model can be queried through a serving endpoint in your workspace. If neither PR-Agent nor LiteLLM can resolve the endpoint's input-token limit, set `config.custom_model_max_tokens` to its verified positive input-token limit. See LiteLLM's [Databricks provider docs](https://docs.litellm.ai/docs/providers/databricks) for details.

The endpoint and credentials are captured per handler. The OAuth exchange stays on the
configured HTTPS workspace origin. SDK-managed profiles and route-optimized endpoints
use different authentication flows and are outside this route.

### Openrouter

To use model from Openrouter, for example, set:

```toml
[config] # in configuration.toml
model="openrouter/anthropic/claude-sonnet-5"
fallback_models=["openrouter/deepseek/deepseek-chat"]
custom_model_max_tokens=20000

[openrouter]  # in .secrets.toml or passed an environment variable openrouter__key
key = "..." # your openrouter api key
```

(you can obtain an Openrouter API key from [here](https://openrouter.ai/settings/keys))

OpenRouter's router models can be selected directly without setting `custom_model_max_tokens`:

```toml
[config]
model = "openrouter/auto"
fallback_models = ["openrouter/free"]
```

PR-Agent also registers `openrouter/fusion` and `openrouter/pareto-code`. Provider routing, reasoning, and output-cap
settings are optional for all four router models; omit them to use OpenRouter's defaults. See OpenRouter's documentation
for the [Auto](https://openrouter.ai/docs/guides/routing/routers/auto-router),
[Free](https://openrouter.ai/docs/guides/routing/routers/free-router),
[Fusion](https://openrouter.ai/docs/guides/routing/routers/fusion-router), and
[Pareto](https://openrouter.ai/docs/guides/routing/routers/pareto-router) routers.

#### OpenRouter model context limits {#openrouter-model-context-discovery}

The native handler resolves context limits for its supported model IDs from built-in metadata.
If a supported ID has no built-in limit, set `config.custom_model_max_tokens` to the verified limit
of that exact model. A routing suffix can need a separate limit. Inference uses the configured
OpenRouter endpoint and makes no separate metadata request.

`config.max_model_tokens` caps a resolved window, and `/help` fits its documentation against the
model's uncapped limit. PR-Agent reserves output headroom separately.

#### Openrouter provider routing, reasoning and output cap

For `openrouter/...` models you can optionally restrict which upstream providers Openrouter uses, control reasoning, and cap the completion length. All keys live in the `[openrouter]` section of `configuration.toml`. Supported reasoning models inherit `config.reasoning_effort` unless an OpenRouter-specific effort or token budget is set.

```toml
[openrouter]
# Uncomment and adjust the keys you need; unset keys keep Openrouter's defaults.
# provider_only = ["z-ai"]             # hard allowlist of upstream providers; empty = default routing
# provider_order = ["z-ai", "novita"]  # preferred order instead of an allowlist; ignored when provider_only is set
# allow_fallbacks = true               # when provider_order is set, allow routing beyond the list
# reasoning_effort = "low"             # override global effort: "none", "minimal", "low", "medium", "high", "xhigh" or "max"
# reasoning_max_tokens = 2048          # explicit budget; ignored only when final effort remains "none"
# max_tokens = 16000                   # hard cap on completion tokens for the request
```

`provider_only` and `reasoning_effort = "none"` are useful to pin a specific provider and to bound the cost of reasoning models. Because Openrouter treats effort and token budgets as mutually exclusive, an explicit Openrouter-specific `"none"` keeps reasoning disabled when the model supports disabling it. Grok 4.5/4.6, Gemini 3.7/3.8 Flash, Gemini 4 Argon/Hydrogen, and the GPT-6 models whose pages omit `"none"` (GPT-6 Astra and GPT-6.1 Sol) clamp it to `"low"` before precedence is applied, so a positive budget wins for those models. For Gemini 3.7/3.8 Flash and Gemini 4 Argon, `"xhigh"` and `"max"` are clamped to `"high"`, and for Gemini 4 Hydrogen `"max"` is clamped to `"xhigh"`; explicit Openrouter `"minimal"` remains unchanged for Gemini. Otherwise a positive `reasoning_max_tokens` value takes precedence over the global effort and other Openrouter-specific values. Invalid Openrouter-specific effort values are warned about and treated as unset, so registered reasoning models fall back to `config.reasoning_effort`. After model-specific clamps, Openrouter normalizes any remaining `"max"` to `"xhigh"`. Supported effort values vary by model. For models not covered by these clamps, do not assume `"none"` disables reasoning; check the selected model and provider's support. For Anthropic models using a reasoning budget, set the effective output `max_tokens` higher than `reasoning_max_tokens` so the final answer has output headroom. See the Openrouter [provider routing](https://openrouter.ai/docs/guides/routing/provider-selection) and [reasoning tokens](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) docs.

### GitHub Copilot

> The example below applies to releases that still use LiteLLM. This route is unavailable in the native handler.

Models under an active GitHub Copilot subscription are available through litellm's `github_copilot` provider, which authenticates as your GitHub identity rather than with a dedicated API key:

```toml
[config]
model = "github_copilot/<model-id>"
fallback_models = []
```

Replace `<model-id>` with a model ID supported by the [LiteLLM GitHub Copilot provider](https://docs.litellm.ai/docs/providers/github_copilot) and available for your [Copilot plan and model policies](https://docs.github.com/en/copilot/reference/ai-models/supported-models). Optionally list other available `github_copilot/` model IDs in `fallback_models`.

The GitHub identity behind the model needs an active Copilot subscription. LiteLLM resolves token budgets for models with known metadata automatically, so `custom_model_max_tokens` is not required for those models. PR-Agent still caps the effective window at `config.max_model_tokens`; raise that setting only if it is below the selected model's supported input limit.

Authentication uses the [GitHub Copilot provider](https://docs.litellm.ai/docs/providers/github_copilot) flow:

1. litellm first looks for a pre-seeded GitHub access token in `access-token` under `GITHUB_COPILOT_TOKEN_DIR` (default `~/.config/litellm/github_copilot`; the filename is overridable with `GITHUB_COPILOT_ACCESS_TOKEN_FILE`). In a CI runner, write that token before the job runs - for example, mount a secret into the directory or point the variable at a mounted secret directory - and the flow never becomes interactive.
2. Only when the file is missing or empty does litellm fall back to the interactive device-code flow (`POST https://github.com/login/device/code`, up to three attempts), which does not suit unattended runners.
3. The Copilot API key (`api-key.json` in the same directory) is refreshed automatically against `https://api.github.com/copilot_internal/v2/token`, using the pre-seeded access token.

Whether Copilot's terms permit this programmatic use is a question for GitHub rather than a guarantee this project can make, so confirm before relying on the route.

### Custom models

`config.custom_model_max_tokens` sets an input limit for a supported model.
A custom limit does not register a route. The Bedrock Converse route accepts
`ai.model_ids` for matching inference profiles. `config.custom_reasoning_model`
is unavailable in the native handler.

## Dedicated parameters

### OpenAI models

```toml
[config]
reasoning_effort = "medium" # "none", "minimal", "low", "medium", "high", "xhigh", "max"
```

The default reasoning effort is `medium`. The native adapter maps
`minimal` to `low` for GPT-6.1 Sol and GPT-6 Luna. Sol also maps `none`
to `low`. Both models have a 1,050,000-token context window, a
922,000-token input ceiling and a 128,000-token output ceiling.
`config.max_model_tokens` can further cap prompt size.

To use [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra):

```toml
[config]
model = "gpt-6.3-astra"
reasoning_effort = "medium" # "low", "medium", "high", "xhigh", "max"
```

The native OpenAI Chat adapter omits temperature for GPT-6.3 Astra and maps `none` and `minimal` reasoning effort to `low`.
Its 1,050,000-token context window and 922,000-token input ceiling remain subject to `config.max_model_tokens`.
Run details report cost as unavailable when the provider does not supply it.

### Anthropic models

PR-Agent registers existing Claude Sonnet 4.6, Opus 4.6, and Fable 5.2 aliases with a 1,000,000-token context window. `config.max_model_tokens` still caps the usable prompt budget unless a command explicitly bypasses that cap.

```toml
[config]
enable_claude_extended_thinking = false # Set to true to enable extended thinking feature
extended_thinking_budget_tokens = 2048
extended_thinking_max_output_tokens = 4096
```

By default, PR-Agent applies the extended-thinking payload only to a built-in list of Claude models
(see `CLAUDE_EXTENDED_THINKING_MODELS` in `pr_agent/algo/__init__.py`). If you use a newer or custom
Claude model that is not in that list, you can override it:

```toml
[config]
claude_extended_thinking_models_override = ["anthropic/claude-my-new-model"]
```

When `claude_extended_thinking_models_override` is non-empty, it fully replaces the built-in list, so
include every model that should receive extended thinking. Leave it empty (the default) to use the
built-in defaults.

:::note[Only models that accept a thinking budget are supported]
PR-Agent enables extended thinking through the manual
`thinking={"type": "enabled", "budget_tokens": ...}` request. Adaptive-only Claude models
(e.g. Opus 4.7/4.8, Opus 5/5.5, Sonnet 5/5.5, Haiku 5.5, Fable 5, Fable 5.1/5.2) reject `budget_tokens`, so they are
intentionally excluded from the built-in defaults. If you add one to
`claude_extended_thinking_models_override` anyway, PR-Agent skips the extended-thinking payload
for it and logs a warning rather than sending a request the provider would reject — use
`enable_claude_adaptive_thinking` for those models instead.
:::

Both thinking gates only fire when the model id itself is recognizable: an opaque id such as a
Bedrock application inference profile ARN matches neither gate, and PR-Agent logs a warning
instead of silently sending nothing. See [Claude 5 thinking with an application inference
profile ARN](#claude-5-thinking-with-an-application-inference-profile-arn).

## Output token limit

```toml
[config]
max_output_tokens = 0 # 0 = unset (default)
```

A positive `config.max_output_tokens` sets a completion cap through the
selected adapter. The cap includes reasoning tokens. Choose a value the
provider accepts and leave enough room for both the packed prompt and the
answer. When Claude extended thinking is enabled, its own output cap takes
precedence.

## Routing small pull requests to a cheaper model

Without routing, regular-model calls use `config.model`, however small the pull request. In this example,
the first rule selects Luna for smaller pull requests; the second selects Sol for larger ones.
`config.fallback_models` still apply after the selected primary:

```toml
[model_routing]
enable = true

[[model_routing.rules]]
max_hunks = 3
max_patch_chars = 10000
model = "gpt-6-luna"

[[model_routing.rules]]
max_hunks = 15
max_files = 6
model = "gpt-6.1-sol"
```

Rules are checked in order, and the first one whose limits the pull request fits selects the primary model for
the call. A pull request that fits no rule uses `config.model`. Size is measured by the number of diff hunks
(`max_hunks`) and changed files (`max_files`) left after the `[ignore]` rules. Every git provider reports both,
and neither depends on a model's tokenizer, so a threshold means the same thing whichever model it selects.

A rule can also set `max_patch_chars`, an inclusive ceiling on the sum of Python character counts in the supplied
patch strings. All limits named by a rule must match. This can distinguish a long single-line change from a
short change with the same file and hunk counts. Headers and line endings count too: LF is one character,
CRLF is two, and a combining character counts separately from its base character.

If any file has a missing or non-string patch, or its content could not be fetched, the character count is
unknown. Rules with `max_patch_chars` are then skipped; later rules without it can still match. An explicit
empty patch counts as zero. An incomplete head file alone does not invalidate its supplied patch string.
The limit measures the text the provider supplies, including any normalization or undetectable clipping;
it does not measure tokens, complete files, or a guaranteed complete diff. Rules without this field keep
using their existing file and hunk limits.

The retry chain starts as `[config.model] + config.fallback_models`, with a deployment paired to each model.
A matched rule replaces the first pair. If the routed `(model, deployment)` pair also appears among the
configured fallbacks, the effective chain removes duplicate pairs while preserving their order and adds
the displaced configured primary pair at the end, unless it is already present. This avoids retrying the
same endpoint while retaining the configured primary in this collision case. For example, with
`config.model = "gpt-6.1-sol"`, no deployment configured, and the first rule above:

| `config.fallback_models` | retry order if earlier attempts fail |
| --- | --- |
| `["gpt-6-luna"]` | `gpt-6-luna`, `gpt-6.1-sol` |
| `["gpt-6-luna", "other-model"]` | `gpt-6-luna`, `other-model`, `gpt-6.1-sol` |

The first successful attempt returns immediately; later entries are attempted only after fallback-eligible
failures. An empty fallback list adds no backup, and a noncolliding route still replaces the primary without
adding it back. The same model with distinct deployment IDs is treated as distinct endpoints. `/review`
uses this effective chain to recover failed chunks without rerunning successful chunks. Its defensive
uniqueness checks remain: repeated complete pairs in unchanged, noncolliding or unrouted chains can still
disable chunk recovery; those chains are not deduplicated by this routing-specific repair.

Routing applies only to calls that ask for the regular model: `/review` (which `/improve` runs), `/generate_labels` and
`/add_docs`. Commands that already use `config.model_weak` (`/describe`, `/ask`, `/update_changelog`) are left
alone, and `config.model_reasoning` is no longer used by any command, since `/improve` and its self-reflection call were folded into `/review`. With `config.output_run_details`
enabled, the run details show which model a routed pull request ended up on.

:::note[Azure deployments]
An Azure deployment is tied to one model, so when `openai.deployment_id` is set each rule also needs its own
`deployment_id`. A rule without one is skipped with a warning and the next rule is tried.
:::
