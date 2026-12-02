//! Helpers shared by the Bedrock adapters: endpoints, regions, URLs, model names, bearer tokens
//! and the response byte stream.

use crate::adapter::ServiceType;
use crate::adapter::adapters::support::get_api_key;
use crate::chat::ReasoningEffort;
use crate::resolver::{AuthData, Endpoint};
use crate::webc::StreamRequest as RequestBuilder;
use crate::{Error, Headers, ModelIden, Result};

// region:    --- Endpoints & URLs

/// The hostname prefix for the Bedrock runtime endpoint. Regions are interpolated between this
/// prefix and `.amazonaws.com`.
const BEDROCK_RUNTIME_HOST_PREFIX: &str = "bedrock-runtime";

/// Region used when neither `aws-config` nor the environment provides one.
const DEFAULT_REGION: &str = "us-east-1";

/// Region from the environment: `AWS_REGION`, else `AWS_DEFAULT_REGION`.
fn region_from_env() -> Option<String> {
	std::env::var("AWS_REGION")
		.ok()
		.or_else(|| std::env::var("AWS_DEFAULT_REGION").ok())
}

/// Region the default endpoint targets: the environment's, else [`DEFAULT_REGION`].
pub(super) fn resolve_region() -> String {
	region_from_env().unwrap_or_else(|| DEFAULT_REGION.to_string())
}

/// Bedrock runtime base URL for `region`.
pub(super) fn endpoint_for_region(region: &str) -> String {
	format!("https://{BEDROCK_RUNTIME_HOST_PREFIX}.{region}.amazonaws.com/")
}

/// Rebuilds the default endpoint for the region we sign for (which may come from
/// `~/.aws/config`); a user-supplied endpoint is left alone.
#[cfg(feature = "bedrock-sigv4")]
pub(super) fn override_endpoint_region(endpoint: Endpoint, signed_region: &str) -> Endpoint {
	if endpoint.base_url() == endpoint_for_region(&resolve_region()) {
		Endpoint::from_owned(endpoint_for_region(signed_region))
	} else {
		endpoint
	}
}

/// Path suffixes appended to `{base}model/{model_id}` per service type.
pub(super) struct ServicePaths {
	pub(super) chat: &'static str,
	pub(super) chat_stream: &'static str,
}

/// Build the `Chat` / `ChatStream` URL for a model; `Embed` is unsupported.
pub(super) fn build_service_url(
	model: &ModelIden,
	service_type: ServiceType,
	endpoint: Endpoint,
	paths: &ServicePaths,
) -> Result<String> {
	let base_url = endpoint.base_url();
	let (_, model_name) = model.model_name.namespace_and_name();
	let (_, model_name) = ReasoningEffort::from_model_name(model_name);
	let encoded = urlencode_path_segment(model_name);

	let path = match service_type {
		ServiceType::Chat => paths.chat,
		ServiceType::ChatStream => paths.chat_stream,
		ServiceType::Embed => {
			return Err(Error::AdapterNotSupported {
				adapter_kind: model.adapter_kind,
				feature: "embeddings".to_string(),
			});
		}
	};
	Ok(format!("{base_url}model/{encoded}/{path}"))
}

/// Percent-encodes everything outside RFC 3986's unreserved set. Model IDs contain ':' (e.g.
/// `anthropic.claude-sonnet-4-5-20250929-v1:0`), which must be encoded inside a path segment.
fn urlencode_path_segment(s: &str) -> String {
	let mut out = String::with_capacity(s.len());
	for b in s.bytes() {
		match b {
			b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => out.push(b as char),
			_ => {
				out.push('%');
				out.push_str(&format!("{:02X}", b));
			}
		}
	}
	out
}

// endregion: --- Endpoints & URLs

// region:    --- Model names

/// Curated snapshot of model IDs. Dynamic listing requires the `bedrock` (control plane) API,
/// not `bedrock-runtime`, so we return a hard-coded list here.
pub(super) fn curated_model_names() -> Vec<String> {
	vec![
		"anthropic.claude-sonnet-4-5-20250929-v1:0".to_string(),
		"anthropic.claude-opus-4-1-20250805-v1:0".to_string(),
		"anthropic.claude-haiku-4-5-20251001-v1:0".to_string(),
		"amazon.nova-pro-v1:0".to_string(),
		"amazon.nova-lite-v1:0".to_string(),
		"amazon.nova-micro-v1:0".to_string(),
		"meta.llama3-1-70b-instruct-v1:0".to_string(),
		"mistral.mistral-large-2407-v1:0".to_string(),
	]
}

/// The Anthropic model name inside a Bedrock model or inference-profile ID: everything after
/// `anthropic.` (`us.anthropic.claude-opus-5-5` → `claude-opus-5-5`). Other IDs are returned as is.
pub(super) fn anthropic_model_name(model_id: &str) -> &str {
	model_id.split_once("anthropic.").map_or(model_id, |(_, name)| name)
}

// endregion: --- Model names

// region:    --- Bearer token

/// genai's env var for Bedrock bearer tokens.
pub(super) const API_KEY_DEFAULT_ENV_NAME: &str = "BEDROCK_API_KEY";

/// AWS's documented name for Bedrock bearer tokens; used as a fallback.
const API_KEY_AWS_ENV_NAME: &str = "AWS_BEARER_TOKEN_BEDROCK";

/// Candidate env vars, in priority order.
fn api_key_env_names() -> [&'static str; 2] {
	[API_KEY_DEFAULT_ENV_NAME, API_KEY_AWS_ENV_NAME]
}

/// Resolves the bearer token. `AuthData::FromEnv("BEDROCK_API_KEY")` (the bearer adapters'
/// default auth) tries `BEDROCK_API_KEY`, then `AWS_BEARER_TOKEN_BEDROCK`. Any other `AuthData`
/// (explicit key, custom env name, resolver result) is used as-is.
pub(super) fn resolve_api_key(auth: AuthData, model: &ModelIden) -> Result<String> {
	let uses_adapter_default_env = matches!(
		&auth,
		AuthData::FromEnv(env_name) if env_name.as_str() == API_KEY_DEFAULT_ENV_NAME
	);

	if !uses_adapter_default_env {
		return get_api_key(auth, model);
	}

	if let Some(api_key) = first_set_env_var(|name| std::env::var(name)) {
		return Ok(api_key);
	}

	Err(Error::Resolver {
		model_iden: model.clone(),
		resolver_error: crate::resolver::Error::ApiKeyEnvNotFound {
			env_name: api_key_env_names().join(" or "),
		},
	})
}

/// `Authorization: Bearer` and JSON content-type headers for a bearer-token request.
pub(super) fn bearer_headers(api_key: &str) -> Headers {
	Headers::from(vec![
		("authorization".to_string(), format!("Bearer {api_key}")),
		("content-type".to_string(), "application/json".to_string()),
	])
}

/// Returns the value of the first candidate env var set to a non-empty value.
fn first_set_env_var(lookup: impl Fn(&str) -> std::result::Result<String, std::env::VarError>) -> Option<String> {
	api_key_env_names()
		.into_iter()
		.find_map(|name| lookup(name).ok().filter(|value| !value.is_empty()))
}

// endregion: --- Bearer token

// region:    --- Byte stream

/// Turn a `reqwest::RequestBuilder` into a byte stream for the event-stream frame parser.
/// On HTTP error, yields a single error item so the parser surfaces it through the normal
/// error path.
pub(super) fn async_stream_bytes(
	reqwest_builder: RequestBuilder,
) -> impl futures::Stream<Item = std::result::Result<bytes::Bytes, crate::error::BoxError>> + Send {
	use futures::StreamExt;
	async_stream_once(reqwest_builder).flat_map(|result| match result {
		Ok(stream) => stream.boxed(),
		Err(err) => futures::stream::once(async move { Err(err) }).boxed(),
	})
}

fn async_stream_once(
	reqwest_builder: RequestBuilder,
) -> impl futures::Stream<
	Item = std::result::Result<
		futures::stream::BoxStream<'static, std::result::Result<bytes::Bytes, crate::error::BoxError>>,
		crate::error::BoxError,
	>,
> + Send {
	futures::stream::once(async move {
		let resp = reqwest_builder.send().await?;
		let status = resp.status();
		if !status.is_success() {
			// Capture the headers while the response is still in hand
			// (e.g., `retry-after`, `retry-after-ms`, `x-should-retry` for retry layers)
			let headers = resp.headers().clone();
			let body = resp.text().await.unwrap_or_default();
			let err = crate::Error::HttpError {
				status,
				canonical_reason: status.canonical_reason().unwrap_or("Unknown").to_string(),
				body,
				headers: Box::new(headers),
			};
			return Err(Box::new(err) as crate::error::BoxError);
		}
		let bytes: futures::stream::BoxStream<'static, std::result::Result<bytes::Bytes, crate::error::BoxError>> =
			resp.bytes_stream();
		Ok(bytes)
	})
}

// endregion: --- Byte stream

// region:    --- Tests

#[cfg(test)]
mod tests {
	type Result<T> = core::result::Result<T, Box<dyn std::error::Error>>; // For tests.

	use super::*;
	use crate::adapter::AdapterKind;
	use crate::adapter::adapters::bedrock::converse::CONVERSE_PATHS;

	#[test]
	fn test_bedrock_shared_build_service_url_reasoning_suffix() -> Result<()> {
		// -- Setup & Fixtures
		let base_url = "https://bedrock-runtime.us-east-1.amazonaws.com/";
		let cases = [
			(
				"bedrock_api::us.anthropic.claude-opus-5-5-xhigh",
				"us.anthropic.claude-opus-5-5",
			),
			("amazon.nova-2-lite-v1:0-zero", "amazon.nova-2-lite-v1%3A0"),
			("amazon.nova-2-lite-v1:0", "amazon.nova-2-lite-v1%3A0"),
			("global.openai.gpt-5.6-terra", "global.openai.gpt-5.6-terra"),
		];

		// -- Exec & Check
		for (model_name, encoded_name) in cases {
			let model = ModelIden::new(AdapterKind::BedrockApi, model_name);
			for (service_type, operation) in
				[(ServiceType::Chat, "converse"), (ServiceType::ChatStream, "converse-stream")]
			{
				let url = build_service_url(&model, service_type, Endpoint::from_static(base_url), &CONVERSE_PATHS)?;
				assert_eq!(
					url,
					format!("{base_url}model/{encoded_name}/{operation}"),
					"{model_name}"
				);
			}
		}
		Ok(())
	}

	#[test]
	fn prefers_the_genai_env_var() {
		let key = first_set_env_var(|name| match name {
			"BEDROCK_API_KEY" | "AWS_BEARER_TOKEN_BEDROCK" => Ok(format!("{name}-value")),
			_ => Err(std::env::VarError::NotPresent),
		});
		assert_eq!(key.as_deref(), Some("BEDROCK_API_KEY-value"));
	}

	#[test]
	fn falls_back_to_the_aws_env_var() {
		let key = first_set_env_var(|name| match name {
			"AWS_BEARER_TOKEN_BEDROCK" => Ok("aws-token".to_string()),
			_ => Err(std::env::VarError::NotPresent),
		});
		assert_eq!(key.as_deref(), Some("aws-token"));
	}

	#[test]
	fn no_env_var_set_yields_none() {
		let key = first_set_env_var(|_| Err(std::env::VarError::NotPresent));
		assert_eq!(key, None);
	}

	#[test]
	fn empty_env_var_falls_through_to_the_next_candidate() {
		let key = first_set_env_var(|name| match name {
			"BEDROCK_API_KEY" => Ok(String::new()),
			"AWS_BEARER_TOKEN_BEDROCK" => Ok("aws-token".to_string()),
			_ => Err(std::env::VarError::NotPresent),
		});
		assert_eq!(key.as_deref(), Some("aws-token"));
	}
}

// endregion: --- Tests
