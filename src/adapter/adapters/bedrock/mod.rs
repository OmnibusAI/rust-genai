//! AWS Bedrock adapters, in two pairs.
//!
//! **Converse** (`converse.rs`, `streamer.rs`, `adapter_api.rs`, `adapter_sigv4.rs`): Bedrock's
//! Converse API, which normalizes chat requests across Bedrock's publishers (Anthropic, Amazon
//! Nova, Meta Llama, Mistral, Cohere, AI21).
//!
//! * `BedrockApiAdapter` (`bedrock_api::`) — always available. Uses Bedrock's simple
//!   `Authorization: Bearer $BEDROCK_API_KEY` auth. Adds no new dependencies; reuses the shared
//!   reqwest `WebClient` and a hand-rolled event-stream parser.
//!
//! * `BedrockSigv4Adapter` (`bedrock_sigv4::`) — opt-in via the `bedrock-sigv4` Cargo feature.
//!   Full AWS credential chain + SigV4 request signing via `aws-config` and `aws-sigv4`. Best for
//!   workloads that already use AWS credentials (env, profile, SSO, IMDS, AssumeRole). `AuthData`
//!   carries an AWS profile name (`Key`/`FromEnv`/`MultiKeys`; `None` follows `AWS_PROFILE`, else
//!   `default`), and each profile caches its own credentials and region. Temporary credentials
//!   are refreshed before they expire.
//!
//! **Anthropic Messages** (`anthropic/`): Anthropic's native Messages body through `InvokeModel`
//! and `InvokeModelWithResponseStream`, for Anthropic models only. Everything the Anthropic
//! adapter does (prompt caching, thinking replay, `extra_body`, betas in
//! `extra_body.anthropic_beta`) works on Bedrock too. `BedrockAnthropicApiAdapter`
//! (`bedrock_anthropic_api::`) and `BedrockAnthropicSigv4Adapter` (`bedrock_anthropic_sigv4::`,
//! behind `bedrock-sigv4`) authenticate as the Converse pair does. See `anthropic/mod.rs`.
//!
//! `shared` holds the endpoint, URL and bearer-token helpers, `sigv4` the credential chain and
//! signing, and `event_stream` the AWS event-stream frame decoder; both pairs use them.
//!
//! Usage: namespace model names with the adapter's namespace, e.g.
//!   `bedrock_api::anthropic.claude-sonnet-4-5-20250929-v1:0`
//!   `bedrock_sigv4::amazon.nova-pro-v1:0`
//!   `bedrock_anthropic_sigv4::us.anthropic.claude-opus-5-5`
//!
//! API Documentation:
//!   - Converse:        https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
//!   - ConverseStream:  https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html
//!   - InvokeModel:     https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html

mod adapter_api;
mod anthropic;
mod converse;
mod event_stream;
mod shared;
mod streamer;

#[cfg(feature = "bedrock-sigv4")]
mod adapter_sigv4;
#[cfg(feature = "bedrock-sigv4")]
mod sigv4;

pub use adapter_api::*;
pub use anthropic::*;

#[cfg(feature = "bedrock-sigv4")]
pub use adapter_sigv4::*;
