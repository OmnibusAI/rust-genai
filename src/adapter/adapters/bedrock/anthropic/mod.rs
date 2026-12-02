//! Anthropic Messages on AWS Bedrock, through `InvokeModel` and `InvokeModelWithResponseStream`.
//!
//! Two adapters share this module, with the same auth as the Converse pair:
//!
//! * `BedrockAnthropicApiAdapter` (`bedrock_anthropic_api::`): Bearer token from
//!   `BEDROCK_API_KEY`, else `AWS_BEARER_TOKEN_BEDROCK`.
//! * `BedrockAnthropicSigv4Adapter` (`bedrock_anthropic_sigv4::`): SigV4 and the AWS credential
//!   chain, behind the `bedrock-sigv4` feature. `AuthData` carries an AWS profile name.
//!
//! Model names are Bedrock model or inference-profile IDs, e.g.
//! `bedrock_anthropic_sigv4::us.anthropic.claude-opus-5-5`. Only Anthropic models are supported.
//!
//! How this pair differs from Converse:
//!
//! * **Native Messages body.** The request is the Anthropic adapter's body, so prompt caching,
//!   thinking capture and replay, `response_format`, `extra_body` and usage with thinking tokens
//!   all work as on Anthropic's API. The body has no `model` or `stream`, and carries
//!   `anthropic_version: "bedrock-2023-05-31"`, which overrides any caller value.
//! * **Betas go in the body**, as `extra_body.anthropic_beta: ["…"]`. No `anthropic-beta` header
//!   is sent or translated.
//! * **The stream** is AWS event-stream. Each `chunk` frame carries one Anthropic SSE event, which
//!   is decoded and handed to `AnthropicStreamer`. Mid-stream `exception` and `error` frames become
//!   Anthropic-shaped `error` events, so they surface as `Error::ChatResponse` with
//!   `{"type": "error", "error": {"type": <exception>, "message": …}}`.
//!
//! Caveats:
//!
//! * **The `extra_body` merge is shallow.** A caller's `thinking` replaces the builder's whole
//!   object (`display: "summarized"` included), and a caller's `output_config` replaces the effort
//!   and `format` together.
//! * **`extra_headers` are merged after signing**, insert-or-replace. Added headers go out
//!   unsigned, which Bedrock tolerates; overriding `Authorization`, `x-amz-date` or another signed
//!   header breaks the SigV4 signature. `AuthData::RequestOverride` replaces the URL and every
//!   header, the signature included.
//! * **Application-inference-profile ARNs get no capability detection.** The Anthropic model is
//!   read from the `anthropic.` segment of the ID, and an ARN has none, so the builder falls back
//!   to legacy name matching: max tokens, effort and thinking defaults can come out wrong. Use a
//!   model or inference-profile ID, or set those options explicitly. Converse has the same limit.
//! * **SigV4 needs a multi-thread Tokio runtime.** The credential fetch runs inside
//!   `tokio::task::block_in_place`, which panics on a `current_thread` runtime.
//!
//! API Documentation:
//!   - InvokeModel:                    https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html
//!   - InvokeModelWithResponseStream:  https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModelWithResponseStream.html
//!   - Anthropic on Bedrock:           https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-anthropic-claude-messages.html

// region:    --- Modules

mod adapter_api;
mod event_source;
mod invoke;

#[cfg(feature = "bedrock-sigv4")]
mod adapter_sigv4;

pub use adapter_api::*;

#[cfg(feature = "bedrock-sigv4")]
pub use adapter_sigv4::*;

// endregion: --- Modules
