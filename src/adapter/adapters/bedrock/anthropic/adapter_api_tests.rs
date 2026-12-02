type Result<T> = core::result::Result<T, Box<dyn std::error::Error>>; // For tests.

use super::*;
use reqwest::StatusCode;
use serde_json::json;

const KIND: AdapterKind = AdapterKind::BedrockAnthropicApi;

#[test]
fn test_bedrock_anthropic_api_default_auth_enables_the_aws_env_fallback() -> Result<()> {
	// -- Exec
	let auth = BedrockAnthropicApiAdapter::default_auth(KIND);

	// -- Check
	assert!(
		matches!(&auth, AuthData::FromEnv(name) if name == "BEDROCK_API_KEY"),
		"resolve_api_key falls back to AWS_BEARER_TOKEN_BEDROCK only for FromEnv(\"BEDROCK_API_KEY\")"
	);
	assert_eq!(KIND.default_key_env_name(), Some("BEDROCK_API_KEY"));
	Ok(())
}

#[test]
fn test_bedrock_anthropic_api_request_uses_bearer_auth_only() -> Result<()> {
	// -- Setup & Fixtures
	let target = ServiceTarget {
		endpoint: Endpoint::from_static("https://bedrock-runtime.us-west-2.amazonaws.com/"),
		auth: AuthData::from_single("test-token"),
		model: ModelIden::new(KIND, "bedrock_anthropic_api::us.anthropic.claude-opus-5-5"),
	};

	// -- Exec
	let request = BedrockAnthropicApiAdapter::to_web_request_data(
		target,
		ServiceType::ChatStream,
		ChatRequest::from_user("hello"),
		ChatOptionsSet::default(),
	)?;

	// -- Check
	assert_eq!(
		request.url,
		"https://bedrock-runtime.us-west-2.amazonaws.com/model/us.anthropic.claude-opus-5-5/invoke-with-response-stream"
	);
	let header = |name: &str| {
		request
			.headers
			.iter()
			.find(|(key, _)| key.eq_ignore_ascii_case(name))
			.map(|(_, value)| value.as_str())
	};
	assert_eq!(header("authorization"), Some("Bearer test-token"));
	assert_eq!(header("content-type"), Some("application/json"));
	assert_eq!(header("x-api-key"), None);
	assert_eq!(header("anthropic-version"), None);
	assert_eq!(request.payload["anthropic_version"], "bedrock-2023-05-31");
	Ok(())
}

#[test]
fn test_bedrock_anthropic_api_chat_response_parses_anthropic_message() -> Result<()> {
	// -- Setup & Fixtures
	let model_iden = ModelIden::new(KIND, "bedrock_anthropic_api::us.anthropic.claude-opus-5-5");
	let web_response = WebResponse {
		status: StatusCode::OK,
		body: json!({
			"model": "claude-opus-5-5",
			"content": [
				{"type": "thinking", "thinking": "", "signature": "sig"},
				{"type": "text", "text": "Hello"}
			],
			"stop_reason": "end_turn",
			"usage": {
				"input_tokens": 10,
				"cache_read_input_tokens": 5,
				"output_tokens": 7,
				"output_tokens_details": {"thinking_tokens": 3}
			}
		}),
	};

	// -- Exec
	let response =
		BedrockAnthropicApiAdapter::to_chat_response(model_iden.clone(), web_response, ChatOptionsSet::default())?;

	// -- Check
	assert_eq!(response.first_text(), Some("Hello"));
	assert_eq!(response.model_iden, model_iden);
	assert_eq!(response.content.thought_signatures(), vec!["sig"]);
	let reasoning_tokens = response
		.usage
		.completion_tokens_details
		.as_ref()
		.and_then(|details| details.reasoning_tokens);
	assert_eq!(reasoning_tokens, Some(3));
	Ok(())
}
