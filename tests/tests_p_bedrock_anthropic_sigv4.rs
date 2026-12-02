#![cfg(feature = "bedrock-sigv4")]

//! Live tests for `bedrock_anthropic_sigv4` (Anthropic Messages through `InvokeModel`, signed with
//! SigV4 from the AWS credential chain).
//!
//! Needs the `bedrock-sigv4` feature and AWS credentials with Bedrock access. Most tests use the
//! default chain (env credentials, then `AWS_PROFILE`, else `default`);
//! `test_chat_with_selected_profile_ok` selects the profile in code, from
//! `BEDROCK_SIGV4_TEST_PROFILE` (defaults to `default`).
//!
//! A `login_session` profile (`aws login`) needs aws-config's `credentials-login` feature, which
//! genai doesn't enable; export its credentials instead
//! (`eval "$(aws configure export-credentials --format env)"`).
//! The region comes from the AWS config chain (`AWS_REGION`, then the profile's `region`), else
//! `us-east-1`.
//!
//! The credential fetch uses `tokio::task::block_in_place`, so every test runs on a
//! `multi_thread` runtime.
//!
//! Run with: `cargo test --features bedrock-sigv4 --test tests_p_bedrock_anthropic_sigv4 -- --nocapture`
//!
//! The thinking + tool round trip, prompt-cache reads and `thinking.block_binding` are covered by
//! the replay tests in `tests_yakbak_bedrock_anthropic.rs`.

mod support;

use crate::support::{Check, TestResult, common_tests};
use genai::adapter::AdapterKind;
use genai::chat::ReasoningEffort;
use genai::resolver::AuthData;
use serial_test::serial;

const MODEL: &str = "bedrock_anthropic_sigv4::us.anthropic.claude-opus-5-5";

// region:    --- Chat

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_simple_ok() -> TestResult<()> {
	common_tests::common_test_chat_simple_ok(MODEL, None).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_multi_system_ok() -> TestResult<()> {
	common_tests::common_test_chat_multi_system_ok(MODEL).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_stop_sequences_ok() -> TestResult<()> {
	common_tests::common_test_chat_stop_sequences_ok(MODEL).await
}

/// Sent as `output_config.format`.
#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_json_structured_ok() -> TestResult<()> {
	common_tests::common_test_chat_json_structured_ok(MODEL, Some(Check::USAGE)).await
}

/// Adaptive thinking with summarized text; Bedrock reports `thinking_tokens`.
#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_reasoning_high_ok() -> TestResult<()> {
	common_tests::common_test_chat_reasoning_ok(
		MODEL,
		ReasoningEffort::High,
		Some(Check::REASONING_CONTENT | Check::REASONING_USAGE),
	)
	.await
}

/// Opus 5.5 can't turn thinking off and rejects `thinking.type: disabled`, so `Zero` sends no `thinking`.
#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_reasoning_zero_ok() -> TestResult<()> {
	common_tests::common_test_chat_reasoning_ok(MODEL, ReasoningEffort::Zero, None).await
}

// endregion: --- Chat

// region:    --- Chat Explicit Cache

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_cache_explicit_user_ok() -> TestResult<()> {
	common_tests::common_test_chat_cache_explicit_user_ok(MODEL).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_cache_explicit_system_ok() -> TestResult<()> {
	common_tests::common_test_chat_cache_explicit_system_ok(MODEL).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_cache_explicit_1h_ttl_ok() -> TestResult<()> {
	common_tests::common_test_chat_cache_explicit_1h_ttl_ok(MODEL).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_stream_cache_explicit_1h_ttl_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_cache_explicit_1h_ttl_ok(MODEL).await
}

// endregion: --- Chat Explicit Cache

// region:    --- Chat Stream

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_stream_simple_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_simple_ok(MODEL, None).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_stream_capture_content_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_capture_content_ok(MODEL).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_stream_capture_all_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_capture_all_ok(MODEL, None).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_stream_frame_sink_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_frame_sink_ok(MODEL).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_stream_tool_capture_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_tool_capture_ok(MODEL).await
}

// endregion: --- Chat Stream

// region:    --- Binary Tests

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_binary_image_b64_ok() -> TestResult<()> {
	common_tests::common_test_chat_image_b64_ok(MODEL).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_binary_pdf_b64_ok() -> TestResult<()> {
	common_tests::common_test_chat_pdf_b64_ok(MODEL).await
}

// endregion: --- Binary Tests

// region:    --- Tools

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_tool_simple_ok() -> TestResult<()> {
	common_tests::common_test_tool_simple_ok(MODEL).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_tool_full_flow_ok() -> TestResult<()> {
	common_tests::common_test_tool_full_flow_ok(MODEL).await
}

// endregion: --- Tools

// region:    --- Resolver & List

/// The profile is selected in code; a second client could use a different one in the same process.
#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_chat_with_selected_profile_ok() -> TestResult<()> {
	// -- Setup & Fixtures
	let profile = std::env::var("BEDROCK_SIGV4_TEST_PROFILE").unwrap_or_else(|_| "default".to_string());

	// -- Exec & Check
	common_tests::common_test_resolver_auth_ok(MODEL, AuthData::Key(profile)).await
}

#[tokio::test(flavor = "multi_thread")]
#[serial(bedrock_anthropic_sigv4)]
async fn test_list_models() -> TestResult<()> {
	common_tests::common_test_list_models(AdapterKind::BedrockAnthropicSigv4, "us.anthropic.claude-opus-5-5").await
}

// endregion: --- Resolver & List
