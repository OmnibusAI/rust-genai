//! Anthropic Messages on Bedrock, with SigV4 request signing and the full AWS credential chain.
//!
//! Requires the `bedrock-sigv4` Cargo feature. The credential fetch blocks in
//! `tokio::task::block_in_place`, so it needs a multi-thread Tokio runtime.

use super::invoke::{self, INVOKE_PATHS, InvokeRequest, build_invoke_request};
use crate::adapter::adapters::anthropic::AnthropicAdapter;
use crate::adapter::adapters::bedrock::shared::{build_service_url, endpoint_for_region, resolve_region};
use crate::adapter::adapters::bedrock::sigv4::{resolve_credentials, signed_json_request};
use crate::adapter::{Adapter, AdapterKind, ServiceType, WebRequestData};
use crate::chat::{ChatOptionsSet, ChatRequest, ChatResponse, ChatStreamResponse};
use crate::resolver::{AuthData, Endpoint};
use crate::webc::StreamRequest as RequestBuilder;
use crate::webc::{WebClient, WebResponse};
use crate::{Error, ModelIden, Result, ServiceTarget};
use aws_credential_types::Credentials;

pub struct BedrockAnthropicSigv4Adapter;

impl Adapter for BedrockAnthropicSigv4Adapter {
	const DEFAULT_API_KEY_ENV_NAME: Option<&'static str> = None;

	/// Must stay `endpoint_for_region(resolve_region())`: `override_endpoint_region` only rewrites
	/// that endpoint to the signing region.
	fn default_endpoint(_kind: AdapterKind) -> Endpoint {
		Endpoint::from_owned(endpoint_for_region(&resolve_region()))
	}

	fn default_auth(_kind: AdapterKind) -> AuthData {
		// Credentials come from the AWS chain at request time; a profile can be selected per client
		// via `ProviderConfig`/`AuthData`, which reaches us as `ServiceTarget::auth`.
		AuthData::None
	}

	async fn all_model_names(
		_kind: AdapterKind,
		_endpoint: Endpoint,
		_auth: AuthData,
		_web_client: &WebClient,
	) -> Result<Vec<String>> {
		Ok(invoke::curated_model_names())
	}

	/// The `InvokeModel` URL; `build_service_url` strips any effort suffix.
	fn get_service_url(model: &ModelIden, service_type: ServiceType, endpoint: Endpoint) -> Result<String> {
		build_service_url(model, service_type, endpoint, &INVOKE_PATHS)
	}

	fn to_web_request_data(
		target: ServiceTarget,
		service_type: ServiceType,
		chat_req: ChatRequest,
		options_set: ChatOptionsSet<'_, '_>,
	) -> Result<WebRequestData> {
		let ServiceTarget { endpoint, auth, model } = target;

		let cached = resolve_credentials(model.adapter_kind, &auth)?;
		signed_web_request_data(
			&model,
			service_type,
			endpoint,
			chat_req,
			options_set,
			&cached.creds,
			&cached.region,
		)
	}

	fn to_chat_response(
		model_iden: ModelIden,
		web_response: WebResponse,
		_options_set: ChatOptionsSet<'_, '_>,
	) -> Result<ChatResponse> {
		AnthropicAdapter::build_chat_response(model_iden, web_response)
	}

	fn to_chat_stream(
		model_iden: ModelIden,
		reqwest_builder: RequestBuilder,
		options_set: ChatOptionsSet<'_, '_>,
	) -> Result<ChatStreamResponse> {
		Ok(invoke::to_chat_stream(model_iden, reqwest_builder, options_set))
	}

	fn to_embed_request_data(
		_service_target: ServiceTarget,
		_embed_req: crate::embed::EmbedRequest,
		_options_set: crate::embed::EmbedOptionsSet<'_, '_>,
	) -> Result<WebRequestData> {
		Err(Error::AdapterNotSupported {
			adapter_kind: AdapterKind::BedrockAnthropicSigv4,
			feature: "embeddings".to_string(),
		})
	}

	fn to_embed_response(
		_model_iden: ModelIden,
		_web_response: WebResponse,
		_options_set: crate::embed::EmbedOptionsSet<'_, '_>,
	) -> Result<crate::embed::EmbedResponse> {
		Err(Error::AdapterNotSupported {
			adapter_kind: AdapterKind::BedrockAnthropicSigv4,
			feature: "embeddings".to_string(),
		})
	}
}

/// Builds the request and signs it with `creds` for `region`. Split from `to_web_request_data` so
/// it is testable without the credential chain.
fn signed_web_request_data(
	model: &ModelIden,
	service_type: ServiceType,
	endpoint: Endpoint,
	chat_req: ChatRequest,
	options_set: ChatOptionsSet<'_, '_>,
	creds: &Credentials,
	region: &str,
) -> Result<WebRequestData> {
	signed_json_request(model.adapter_kind, creds, region, endpoint, |endpoint| {
		let InvokeRequest { url, payload } =
			build_invoke_request(model, service_type, endpoint, chat_req, options_set)?;
		Ok((url, payload))
	})
}

// region:    --- Tests

#[cfg(test)]
#[path = "adapter_sigv4_tests.rs"]
mod tests;

// endregion: --- Tests
