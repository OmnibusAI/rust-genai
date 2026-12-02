//! Anthropic Messages on Bedrock, with Bedrock's Bearer-token auth.
//!
//! Reads the token from `BEDROCK_API_KEY`, falling back to `AWS_BEARER_TOKEN_BEDROCK`, the name AWS
//! documents.
//!
//! See: https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html

use super::invoke::{self, INVOKE_PATHS, InvokeRequest, build_invoke_request};
use crate::adapter::adapters::anthropic::AnthropicAdapter;
use crate::adapter::adapters::bedrock::shared::{
	API_KEY_DEFAULT_ENV_NAME, bearer_headers, build_service_url, endpoint_for_region, resolve_api_key, resolve_region,
};
use crate::adapter::{Adapter, AdapterKind, ServiceType, WebRequestData};
use crate::chat::{ChatOptionsSet, ChatRequest, ChatResponse, ChatStreamResponse};
use crate::resolver::{AuthData, Endpoint};
use crate::webc::StreamRequest as RequestBuilder;
use crate::webc::{WebClient, WebResponse};
use crate::{Error, ModelIden, Result, ServiceTarget};

pub struct BedrockAnthropicApiAdapter;

impl BedrockAnthropicApiAdapter {
	pub const API_KEY_DEFAULT_ENV_NAME: &'static str = API_KEY_DEFAULT_ENV_NAME;
}

impl Adapter for BedrockAnthropicApiAdapter {
	const DEFAULT_API_KEY_ENV_NAME: Option<&'static str> = Some(Self::API_KEY_DEFAULT_ENV_NAME);

	fn default_endpoint(_kind: AdapterKind) -> Endpoint {
		Endpoint::from_owned(endpoint_for_region(&resolve_region()))
	}

	fn default_auth(_kind: AdapterKind) -> AuthData {
		// `resolve_api_key` falls back to `AWS_BEARER_TOKEN_BEDROCK` for exactly this value.
		AuthData::from_env(Self::API_KEY_DEFAULT_ENV_NAME)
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

		let api_key = resolve_api_key(auth, &model)?;
		let InvokeRequest { url, payload } =
			build_invoke_request(&model, service_type, endpoint, chat_req, options_set)?;
		let headers = bearer_headers(&api_key);

		Ok(WebRequestData { url, headers, payload })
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
			adapter_kind: AdapterKind::BedrockAnthropicApi,
			feature: "embeddings".to_string(),
		})
	}

	fn to_embed_response(
		_model_iden: ModelIden,
		_web_response: WebResponse,
		_options_set: crate::embed::EmbedOptionsSet<'_, '_>,
	) -> Result<crate::embed::EmbedResponse> {
		Err(Error::AdapterNotSupported {
			adapter_kind: AdapterKind::BedrockAnthropicApi,
			feature: "embeddings".to_string(),
		})
	}
}

// region:    --- Tests

#[cfg(test)]
#[path = "adapter_api_tests.rs"]
mod tests;

// endregion: --- Tests
