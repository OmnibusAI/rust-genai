type Result<T> = core::result::Result<T, Box<dyn std::error::Error>>; // For tests.

use super::*;
use serde_json::Value;

const KIND: AdapterKind = AdapterKind::BedrockAnthropicSigv4;

#[test]
fn test_bedrock_anthropic_sigv4_default_endpoint_follows_the_signing_region() -> Result<()> {
	// -- Setup & Fixtures
	let signing_region = region_different_from_env();
	let endpoint = BedrockAnthropicSigv4Adapter::default_endpoint(KIND);

	// -- Exec
	let request = signed_request(endpoint, signing_region)?;

	// -- Check
	assert_eq!(
		request.url,
		format!("https://bedrock-runtime.{signing_region}.amazonaws.com/model/us.anthropic.claude-opus-5-5/invoke")
	);
	Ok(())
}

#[test]
fn test_bedrock_anthropic_sigv4_custom_endpoint_is_left_alone() -> Result<()> {
	// -- Setup & Fixtures
	let endpoint = Endpoint::from_static("https://vpce-0123.bedrock-runtime.eu-west-1.vpce.amazonaws.com/");

	// -- Exec
	let request = signed_request(endpoint, "us-east-1")?;

	// -- Check
	assert!(
		request
			.url
			.starts_with("https://vpce-0123.bedrock-runtime.eu-west-1.vpce.amazonaws.com/model/"),
		"{}",
		request.url
	);
	Ok(())
}

#[test]
fn test_bedrock_anthropic_sigv4_signs_the_edited_body() -> Result<()> {
	// -- Setup & Fixtures
	let endpoint = Endpoint::from_static("https://bedrock-runtime.us-west-2.amazonaws.com/");

	// -- Exec
	let request = signed_request(endpoint, "us-west-2")?;

	// -- Check
	let header = |name: &str| {
		request
			.headers
			.iter()
			.find(|(key, _)| key.eq_ignore_ascii_case(name))
			.map(|(_, value)| value.as_str())
	};
	let authorization = header("authorization").ok_or("missing authorization")?;
	assert!(
		authorization.starts_with("AWS4-HMAC-SHA256 Credential=AKIATEST/"),
		"{authorization}"
	);
	assert!(
		authorization.contains("/us-west-2/bedrock/aws4_request"),
		"{authorization}"
	);
	assert!(header("x-amz-date").is_some());
	assert_eq!(header("x-api-key"), None);
	assert_eq!(header("anthropic-version"), None);
	assert!(request.payload.get("model").is_none());
	assert_eq!(request.payload["anthropic_version"], Value::from("bedrock-2023-05-31"));
	Ok(())
}

// region:    --- Support

/// A region that differs from the ambient `AWS_REGION`, to keep the test deterministic.
fn region_different_from_env() -> &'static str {
	if resolve_region() == "eu-west-1" {
		"us-west-2"
	} else {
		"eu-west-1"
	}
}

/// Builds and signs a chat request with static test credentials (no credential chain).
fn signed_request(endpoint: Endpoint, region: &str) -> Result<WebRequestData> {
	let creds = Credentials::new("AKIATEST", "secret", None, None, "genai-test");
	let model = ModelIden::new(KIND, "bedrock_anthropic_sigv4::us.anthropic.claude-opus-5-5");
	Ok(signed_web_request_data(
		&model,
		ServiceType::Chat,
		endpoint,
		ChatRequest::from_user("hello"),
		ChatOptionsSet::default(),
		&creds,
		region,
	)?)
}

// endregion: --- Support
