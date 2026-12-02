//! Live tests for `bedrock_anthropic_api` (Anthropic Messages through `InvokeModel`, with a Bearer
//! API key).
//!
//! Needs `BEDROCK_API_KEY` or `AWS_BEARER_TOKEN_BEDROCK`. `AWS_REGION` defaults to `us-east-1`.
//!
//! Run with: `cargo test --test tests_p_bedrock_anthropic_api -- --nocapture`
//!
//! The thinking + tool round trip, prompt-cache reads and `thinking.block_binding` are covered by
//! the replay tests in `tests_yakbak_bedrock_anthropic.rs`.

mod support;

use crate::support::{Check, TestResult, common_tests};
use genai::adapter::AdapterKind;
use genai::chat::ReasoningEffort;
use genai::resolver::AuthData;
use serial_test::serial;

const MODEL: &str = "bedrock_anthropic_api::us.anthropic.claude-opus-5-5";

// region:    --- Chat

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_simple_ok() -> TestResult<()> {
	common_tests::common_test_chat_simple_ok(MODEL, None).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_multi_system_ok() -> TestResult<()> {
	common_tests::common_test_chat_multi_system_ok(MODEL).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_stop_sequences_ok() -> TestResult<()> {
	common_tests::common_test_chat_stop_sequences_ok(MODEL).await
}

/// Sent as `output_config.format`.
#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_json_structured_ok() -> TestResult<()> {
	common_tests::common_test_chat_json_structured_ok(MODEL, Some(Check::USAGE)).await
}

/// Adaptive thinking with summarized text; Bedrock reports `thinking_tokens`.
#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_reasoning_high_ok() -> TestResult<()> {
	common_tests::common_test_chat_reasoning_ok(
		MODEL,
		ReasoningEffort::High,
		Some(Check::REASONING_CONTENT | Check::REASONING_USAGE),
	)
	.await
}

/// Opus 5.5 can't turn thinking off and rejects `thinking.type: disabled`, so `Zero` sends no `thinking`.
#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_reasoning_zero_ok() -> TestResult<()> {
	common_tests::common_test_chat_reasoning_ok(MODEL, ReasoningEffort::Zero, None).await
}

// endregion: --- Chat

// region:    --- Chat Explicit Cache

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_cache_explicit_user_ok() -> TestResult<()> {
	common_tests::common_test_chat_cache_explicit_user_ok(MODEL).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_cache_explicit_system_ok() -> TestResult<()> {
	common_tests::common_test_chat_cache_explicit_system_ok(MODEL).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_cache_explicit_1h_ttl_ok() -> TestResult<()> {
	common_tests::common_test_chat_cache_explicit_1h_ttl_ok(MODEL).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_stream_cache_explicit_1h_ttl_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_cache_explicit_1h_ttl_ok(MODEL).await
}

// endregion: --- Chat Explicit Cache

// region:    --- Chat Stream

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_stream_simple_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_simple_ok(MODEL, None).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_stream_capture_content_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_capture_content_ok(MODEL).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_stream_capture_all_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_capture_all_ok(MODEL, None).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_stream_frame_sink_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_frame_sink_ok(MODEL).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_stream_tool_capture_ok() -> TestResult<()> {
	common_tests::common_test_chat_stream_tool_capture_ok(MODEL).await
}

// endregion: --- Chat Stream

// region:    --- Binary Tests

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_binary_image_b64_ok() -> TestResult<()> {
	common_tests::common_test_chat_image_b64_ok(MODEL).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_chat_binary_pdf_b64_ok() -> TestResult<()> {
	common_tests::common_test_chat_pdf_b64_ok(MODEL).await
}

// endregion: --- Binary Tests

// region:    --- Tools

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_tool_simple_ok() -> TestResult<()> {
	common_tests::common_test_tool_simple_ok(MODEL).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_tool_full_flow_ok() -> TestResult<()> {
	common_tests::common_test_tool_full_flow_ok(MODEL).await
}

// endregion: --- Tools

// region:    --- Resolver & List

/// The key read from an explicitly named env var, through an auth resolver.
#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_resolver_auth_ok() -> TestResult<()> {
	// -- Setup & Fixtures
	let env_name = ["BEDROCK_API_KEY", "AWS_BEARER_TOKEN_BEDROCK"]
		.into_iter()
		.find(|name| std::env::var(name).is_ok())
		.ok_or("needs BEDROCK_API_KEY or AWS_BEARER_TOKEN_BEDROCK")?;

	// -- Exec & Check
	common_tests::common_test_resolver_auth_ok(MODEL, AuthData::from_env(env_name)).await
}

#[tokio::test]
#[serial(bedrock_anthropic_api)]
async fn test_list_models() -> TestResult<()> {
	common_tests::common_test_list_models(AdapterKind::BedrockAnthropicApi, "us.anthropic.claude-opus-5-5").await
}

// endregion: --- Resolver & List
