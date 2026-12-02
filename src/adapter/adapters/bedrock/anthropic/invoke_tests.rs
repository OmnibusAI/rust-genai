type Result<T> = core::result::Result<T, Box<dyn std::error::Error>>; // For tests.

use super::*;
use crate::Error;
use crate::adapter::AdapterKind;
use crate::adapter::adapters::anthropic::MAX_TOKENS_128K;
use crate::chat::{
	CacheControl, ChatMessage, ChatOptions, ContentPart, MessageContent, ReasoningEffort, Tool, ToolCall, ToolResponse,
};
use serde_json::json;

const OPUS_5_5: &str = "us.anthropic.claude-opus-5-5";
const BASE_URL: &str = "https://bedrock-runtime.us-west-2.amazonaws.com/";
/// An inference-profile ARN: its `:` and `/` must be percent-encoded in the URL path.
const OPUS_5_5_PROFILE_ARN: &str =
	"arn:aws:bedrock:us-west-2:111122223333:inference-profile/us.anthropic.claude-opus-5-5";

// region:    --- Payload

#[test]
fn test_bedrock_anthropic_payload_drops_model_and_stream_and_sets_version() -> Result<()> {
	for service_type in [ServiceType::Chat, ServiceType::ChatStream] {
		// -- Setup & Fixtures
		let chat_options = ChatOptions::default().with_extra_body(json!({"anthropic_version": "caller-value"}));

		// -- Exec
		let payload = invoke(OPUS_5_5, service_type, ChatRequest::from_user("hello"), &chat_options)?.payload;

		// -- Check
		assert!(payload.get("model").is_none(), "{service_type:?}: {payload}");
		assert!(payload.get("stream").is_none(), "{service_type:?}: {payload}");
		assert_eq!(
			payload["anthropic_version"], BEDROCK_ANTHROPIC_VERSION,
			"overrides the caller's value"
		);
		assert_eq!(payload["messages"][0]["role"], "user");
	}
	Ok(())
}

#[test]
fn test_bedrock_anthropic_payload_keeps_cache_control() -> Result<()> {
	// -- Setup & Fixtures
	let tool = Tool::new("get_weather")
		.with_schema(json!({"type": "object", "properties": {}}))
		.with_cache_control(CacheControl::Ephemeral1h);
	let chat_req = ChatRequest::new(vec![
		ChatMessage::system("a long, stable system prompt").with_options(CacheControl::Ephemeral1h),
		ChatMessage::user("hello").with_options(CacheControl::Ephemeral),
	])
	.with_tools(vec![tool]);

	// -- Exec
	let payload = invoke(OPUS_5_5, ServiceType::Chat, chat_req, &ChatOptions::default())?.payload;

	// -- Check
	assert_eq!(
		payload["system"][0]["cache_control"],
		json!({"type": "ephemeral", "ttl": "1h"}),
		"{payload}"
	);
	assert_eq!(
		payload["messages"][0]["content"][0]["cache_control"],
		json!({"type": "ephemeral"}),
		"{payload}"
	);
	assert_eq!(
		payload["tools"][0]["cache_control"],
		json!({"type": "ephemeral", "ttl": "1h"}),
		"{payload}"
	);
	Ok(())
}

#[test]
fn test_bedrock_anthropic_payload_merges_extra_body_as_given() -> Result<()> {
	// -- Setup & Fixtures
	let thinking = json!({
		"type": "adaptive",
		"block_binding": {"prefix_mismatch_behavior": "drop_block"},
	});
	let chat_options = ChatOptions::default()
		.with_reasoning_effort(ReasoningEffort::High)
		.with_include_reasoning(true)
		.with_extra_body(json!({
			"anthropic_beta": ["thinking-binding-controls-2026-08-01"],
			"thinking": thinking,
		}));

	// -- Exec
	let payload = invoke(
		OPUS_5_5,
		ServiceType::Chat,
		ChatRequest::from_user("hello"),
		&chat_options,
	)?
	.payload;

	// -- Check
	assert_eq!(
		payload["anthropic_beta"],
		json!(["thinking-binding-controls-2026-08-01"])
	);
	assert_eq!(
		payload["thinking"], thinking,
		"the caller's object replaces the builder's whole"
	);
	assert_eq!(payload["output_config"]["effort"], "high");
	Ok(())
}

#[test]
fn test_bedrock_anthropic_payload_replays_summarized_thinking_before_tool_use() -> Result<()> {
	// -- Setup & Fixtures
	let chat_req = tool_use_continuation(Some("Cairo is in Africa."));

	// -- Exec
	let payload = invoke(OPUS_5_5, ServiceType::Chat, chat_req, &ChatOptions::default())?.payload;

	// -- Check
	assert_eq!(
		payload["messages"][0]["content"][0],
		json!({"type": "thinking", "thinking": "Cairo is in Africa.", "signature": "opaque-signature"})
	);
	assert_eq!(payload["messages"][0]["content"][1]["type"], "tool_use");
	assert_eq!(payload["messages"][1]["content"][0]["type"], "tool_result");
	Ok(())
}

/// Bedrock omits thinking text by default (`thinking: ""` with a signature); the block goes back
/// as received.
#[test]
fn test_bedrock_anthropic_payload_replays_omitted_thinking_before_tool_use() -> Result<()> {
	// -- Setup & Fixtures
	let chat_req = tool_use_continuation(Some(""));

	// -- Exec
	let payload = invoke(OPUS_5_5, ServiceType::Chat, chat_req, &ChatOptions::default())?.payload;

	// -- Check
	assert_eq!(
		payload["messages"][0]["content"][0],
		json!({"type": "thinking", "thinking": "", "signature": "opaque-signature"})
	);
	assert_eq!(payload["messages"][0]["content"][1]["type"], "tool_use");
	Ok(())
}

#[test]
fn test_bedrock_anthropic_payload_replays_redacted_thinking_in_place() -> Result<()> {
	// -- Setup & Fixtures
	let assistant = ChatMessage::assistant(MessageContent::from_parts(vec![
		ContentPart::from_custom(json!({"type": "redacted_thinking", "data": "redacted-one"}), None),
		ContentPart::from_custom(
			json!({"type": "thinking", "thinking": "First block.", "signature": "signature-one"}),
			None,
		),
		ContentPart::ToolCall(ToolCall {
			call_id: "call-1".to_string(),
			fn_name: "lookup".to_string(),
			fn_arguments: json!({}),
			thought_signatures: None,
		}),
	]));
	let chat_req = ChatRequest::new(vec![
		assistant,
		ChatMessage::from(ToolResponse::new("call-1", "available")),
	]);

	// -- Exec
	let payload = invoke(OPUS_5_5, ServiceType::Chat, chat_req, &ChatOptions::default())?.payload;

	// -- Check
	assert_eq!(
		payload["messages"][0]["content"],
		json!([
			{"type": "redacted_thinking", "data": "redacted-one"},
			{"type": "thinking", "thinking": "First block.", "signature": "signature-one"},
			{"type": "tool_use", "id": "call-1", "name": "lookup", "input": {}}
		])
	);
	Ok(())
}

/// `Zero` gets the Anthropic adapter's per-model opt-out, read from the Bedrock ID. Live probes
/// (2026-12-02) match: `disabled` is a 400 on Opus 5.5 and Sonnet 5.5, a 200 on Opus 5.
#[test]
fn test_bedrock_anthropic_payload_zero_effort_follows_the_model() -> Result<()> {
	// -- Setup & Fixtures
	let chat_options = ChatOptions::default().with_reasoning_effort(ReasoningEffort::Zero);

	for (model_id, thinking) in [
		(OPUS_5_5, None),
		("us.anthropic.claude-sonnet-5-5", Some(json!({"type": "between_tools"}))),
		("us.anthropic.claude-opus-5", Some(json!({"type": "disabled"}))),
	] {
		// -- Exec
		let payload = invoke(
			model_id,
			ServiceType::Chat,
			ChatRequest::from_user("hello"),
			&chat_options,
		)?
		.payload;

		// -- Check
		assert_eq!(payload.get("thinking"), thinking.as_ref(), "{model_id}: {payload}");
		assert!(payload.get("output_config").is_none(), "{model_id}: {payload}");
	}
	Ok(())
}

#[test]
fn test_bedrock_anthropic_payload_edits_keep_other_thinking() -> Result<()> {
	// -- Setup & Fixtures
	let mut payload = json!({"model": "claude-opus-5-5", "stream": true, "thinking": {"type": "adaptive"}});

	// -- Exec
	apply_bedrock_payload_edits(&mut payload)?;

	// -- Check
	assert_eq!(
		payload,
		json!({"thinking": {"type": "adaptive"}, "anthropic_version": BEDROCK_ANTHROPIC_VERSION})
	);
	Ok(())
}

// endregion: --- Payload

// region:    --- Capabilities

#[test]
fn test_bedrock_anthropic_capabilities_come_from_the_anthropic_name() -> Result<()> {
	for model_id in [
		"us.anthropic.claude-opus-5-5",
		"global.anthropic.claude-opus-5-5",
		"us.anthropic.claude-opus-5-5-v1:0",
		OPUS_5_5_PROFILE_ARN,
	] {
		// -- Setup & Fixtures
		let chat_options = ChatOptions::default()
			.with_reasoning_effort(ReasoningEffort::High)
			.with_temperature(0.5)
			.with_top_p(0.9);

		// -- Exec
		let payload = invoke(
			model_id,
			ServiceType::Chat,
			ChatRequest::from_user("hello"),
			&chat_options,
		)?
		.payload;

		// -- Check
		assert_eq!(payload["max_tokens"], MAX_TOKENS_128K, "{model_id}");
		assert_eq!(payload["thinking"], json!({"type": "adaptive"}), "{model_id}");
		assert_eq!(payload["output_config"]["effort"], "high", "{model_id}");
		assert!(payload.get("temperature").is_none(), "{model_id}: {payload}");
		assert!(payload.get("top_p").is_none(), "{model_id}: {payload}");
	}
	Ok(())
}

#[test]
fn test_bedrock_anthropic_capture_reasoning_requests_summarized_thinking() -> Result<()> {
	// -- Setup & Fixtures
	let chat_options = ChatOptions::default()
		.with_reasoning_effort(ReasoningEffort::Medium)
		.with_include_reasoning(true);

	// -- Exec
	let payload = invoke(
		OPUS_5_5,
		ServiceType::Chat,
		ChatRequest::from_user("hello"),
		&chat_options,
	)?
	.payload;

	// -- Check
	assert_eq!(
		payload["thinking"],
		json!({"type": "adaptive", "display": "summarized"})
	);
	Ok(())
}

// endregion: --- Capabilities

// region:    --- Effort suffix

#[test]
fn test_bedrock_anthropic_effort_suffix_is_stripped_from_url() -> Result<()> {
	// -- Setup & Fixtures
	let model_id = "us.anthropic.claude-opus-5-5-high";

	// -- Exec
	let request = invoke(
		model_id,
		ServiceType::Chat,
		ChatRequest::from_user("hello"),
		&ChatOptions::default(),
	)?;

	// -- Check
	assert_eq!(
		request.url,
		format!("{BASE_URL}model/us.anthropic.claude-opus-5-5/invoke")
	);
	assert_eq!(request.payload["output_config"]["effort"], "high");
	Ok(())
}

#[test]
fn test_bedrock_anthropic_explicit_effort_overrides_suffix() -> Result<()> {
	// -- Setup & Fixtures
	let model_id = "us.anthropic.claude-opus-5-5-high";
	let chat_options = ChatOptions::default().with_reasoning_effort(ReasoningEffort::Low);

	// -- Exec
	let request = invoke(
		model_id,
		ServiceType::Chat,
		ChatRequest::from_user("hello"),
		&chat_options,
	)?;

	// -- Check
	assert_eq!(
		request.url,
		format!("{BASE_URL}model/us.anthropic.claude-opus-5-5/invoke")
	);
	assert_eq!(request.payload["output_config"]["effort"], "low");
	Ok(())
}

// endregion: --- Effort suffix

// region:    --- URLs

#[test]
fn test_bedrock_anthropic_urls_per_service_type() -> Result<()> {
	// -- Setup & Fixtures
	let model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0";
	let cases = [
		(ServiceType::Chat, "invoke"),
		(ServiceType::ChatStream, "invoke-with-response-stream"),
	];

	for (service_type, path) in cases {
		// -- Exec
		let request = invoke(
			model_id,
			service_type,
			ChatRequest::from_user("hello"),
			&ChatOptions::default(),
		)?;

		// -- Check
		assert_eq!(
			request.url,
			format!("{BASE_URL}model/us.anthropic.claude-sonnet-4-5-20250929-v1%3A0/{path}")
		);
	}
	Ok(())
}

#[test]
fn test_bedrock_anthropic_url_encodes_an_inference_profile_arn() -> Result<()> {
	// -- Exec
	let request = invoke(
		OPUS_5_5_PROFILE_ARN,
		ServiceType::Chat,
		ChatRequest::from_user("hello"),
		&ChatOptions::default(),
	)?;

	// -- Check
	assert_eq!(
		request.url,
		format!(
			"{BASE_URL}model/arn%3Aaws%3Abedrock%3Aus-west-2%3A111122223333%3Ainference-profile%2Fus.anthropic.claude-opus-5-5/invoke"
		)
	);
	Ok(())
}

#[test]
fn test_bedrock_anthropic_url_keeps_a_custom_endpoint() -> Result<()> {
	// -- Setup & Fixtures
	let endpoint = Endpoint::from_static("https://vpce-0123.bedrock-runtime.eu-west-1.vpce.amazonaws.com/");
	let model = ModelIden::new(
		AdapterKind::BedrockAnthropicApi,
		format!("bedrock_anthropic_api::{OPUS_5_5}"),
	);

	// -- Exec
	let request = build_invoke_request(
		&model,
		ServiceType::ChatStream,
		endpoint,
		ChatRequest::from_user("hello"),
		ChatOptionsSet::default(),
	)?;

	// -- Check
	assert_eq!(
		request.url,
		"https://vpce-0123.bedrock-runtime.eu-west-1.vpce.amazonaws.com/model/us.anthropic.claude-opus-5-5/invoke-with-response-stream"
	);
	Ok(())
}

#[test]
fn test_bedrock_anthropic_embed_is_not_supported() -> Result<()> {
	// -- Setup & Fixtures
	let model = ModelIden::new(AdapterKind::BedrockAnthropicApi, OPUS_5_5);

	// -- Exec
	let result = build_service_url(
		&model,
		ServiceType::Embed,
		Endpoint::from_static(BASE_URL),
		&INVOKE_PATHS,
	);

	// -- Check
	assert!(matches!(
		result,
		Err(Error::AdapterNotSupported {
			adapter_kind: AdapterKind::BedrockAnthropicApi,
			..
		})
	));
	Ok(())
}

// endregion: --- URLs

// region:    --- Model names

#[test]
fn test_bedrock_anthropic_model_names_are_anthropic_profiles() -> Result<()> {
	// -- Exec
	let names = curated_model_names();

	// -- Check
	assert!(names.iter().any(|name| name == OPUS_5_5));
	assert!(
		names.iter().all(|name| name.contains(".anthropic.claude-")),
		"{names:?}"
	);
	Ok(())
}

// endregion: --- Model names

// region:    --- Support

/// Builds the request for a namespaced `model_id` against the `us-west-2` endpoint.
fn invoke(
	model_id: &str,
	service_type: ServiceType,
	chat_req: ChatRequest,
	chat_options: &ChatOptions,
) -> Result<InvokeRequest> {
	let model = ModelIden::new(
		AdapterKind::BedrockAnthropicApi,
		format!("bedrock_anthropic_api::{model_id}"),
	);
	let options_set = ChatOptionsSet::default().with_chat_options(Some(chat_options));
	Ok(build_invoke_request(
		&model,
		service_type,
		Endpoint::from_static(BASE_URL),
		chat_req,
		options_set,
	)?)
}

/// An assistant tool call carrying a signed thinking block, then its tool result.
fn tool_use_continuation(reasoning: Option<&str>) -> ChatRequest {
	let tool_call = ToolCall {
		call_id: "call-1".to_string(),
		fn_name: "get_weather".to_string(),
		fn_arguments: json!({"city": "Cairo"}),
		thought_signatures: Some(vec!["opaque-signature".to_string()]),
	};
	let assistant =
		ChatMessage::assistant_tool_calls_with_thoughts(vec![tool_call.clone()], vec!["opaque-signature".to_string()])
			.with_reasoning_content(reasoning.map(str::to_string));
	ChatRequest::new(vec![
		assistant,
		ChatMessage::from(ToolResponse::from_tool_call(&tool_call, "25 C and clear")),
	])
}

// endregion: --- Support
