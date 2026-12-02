//! Bedrock adapter backed by SigV4 request signing + the full AWS credential chain.
//!
//! Requires the `bedrock-sigv4` Cargo feature.

use crate::adapter::adapters::bedrock::converse::{CONVERSE_PATHS, build_converse_payload, parse_converse_response};
use crate::adapter::adapters::bedrock::shared::{
	self, async_stream_bytes, build_service_url, endpoint_for_region, resolve_region,
};
use crate::adapter::adapters::bedrock::sigv4::{resolve_credentials, signed_json_request};
use crate::adapter::adapters::bedrock::streamer::BedrockStreamer;
use crate::adapter::{Adapter, AdapterKind, ServiceType, WebRequestData};
use crate::chat::{ChatOptionsSet, ChatRequest, ChatResponse, ChatStream, ChatStreamResponse};
use crate::resolver::{AuthData, Endpoint};
use crate::webc::StreamRequest as RequestBuilder;
use crate::webc::{WebClient, WebResponse};
use crate::{Error, ModelIden, Result, ServiceTarget};

pub struct BedrockSigv4Adapter;

impl Adapter for BedrockSigv4Adapter {
	const DEFAULT_API_KEY_ENV_NAME: Option<&'static str> = None;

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
		Ok(shared::curated_model_names())
	}

	fn get_service_url(model: &ModelIden, service_type: ServiceType, endpoint: Endpoint) -> Result<String> {
		build_service_url(model, service_type, endpoint, &CONVERSE_PATHS)
	}

	fn to_web_request_data(
		target: ServiceTarget,
		service_type: ServiceType,
		chat_req: ChatRequest,
		options_set: ChatOptionsSet<'_, '_>,
	) -> Result<WebRequestData> {
		let ServiceTarget { endpoint, auth, model } = target;

		let cached = resolve_credentials(model.adapter_kind, &auth)?;
		signed_json_request(
			model.adapter_kind,
			&cached.creds,
			&cached.region,
			endpoint,
			|endpoint| {
				let payload = build_converse_payload(&model, chat_req, options_set)?;
				let url = Self::get_service_url(&model, service_type, endpoint)?;
				Ok((url, payload))
			},
		)
	}

	fn to_chat_response(
		model_iden: ModelIden,
		web_response: WebResponse,
		_options_set: ChatOptionsSet<'_, '_>,
	) -> Result<ChatResponse> {
		parse_converse_response(model_iden, web_response)
	}

	fn to_chat_stream(
		model_iden: ModelIden,
		reqwest_builder: RequestBuilder,
		options_set: ChatOptionsSet<'_, '_>,
	) -> Result<ChatStreamResponse> {
		let stream = async_stream_bytes(reqwest_builder);
		let bedrock_stream = BedrockStreamer::new(Box::pin(stream), model_iden.clone(), options_set);
		let chat_stream = ChatStream::from_inter_stream(bedrock_stream);
		Ok(ChatStreamResponse {
			model_iden,
			stream: chat_stream,
		})
	}

	fn to_embed_request_data(
		_service_target: ServiceTarget,
		_embed_req: crate::embed::EmbedRequest,
		_options_set: crate::embed::EmbedOptionsSet<'_, '_>,
	) -> Result<WebRequestData> {
		Err(Error::AdapterNotSupported {
			adapter_kind: AdapterKind::BedrockSigv4,
			feature: "embeddings".to_string(),
		})
	}

	fn to_embed_response(
		_model_iden: ModelIden,
		_web_response: WebResponse,
		_options_set: crate::embed::EmbedOptionsSet<'_, '_>,
	) -> Result<crate::embed::EmbedResponse> {
		Err(Error::AdapterNotSupported {
			adapter_kind: AdapterKind::BedrockSigv4,
			feature: "embeddings".to_string(),
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::adapter::adapters::bedrock::shared::override_endpoint_region;

	/// A region that differs from the ambient `AWS_REGION`, to keep the test deterministic.
	fn region_different_from_env() -> &'static str {
		if resolve_region() == "eu-west-1" {
			"us-west-2"
		} else {
			"eu-west-1"
		}
	}

	/// The URL must target the region we sign for, else the signature carries one region while
	/// the Host header points at another (`SignatureDoesNotMatch`).
	#[test]
	fn request_url_targets_the_region_we_sign_for() {
		let signing_region = region_different_from_env();
		let model = ModelIden::new(
			AdapterKind::BedrockSigv4,
			"us.anthropic.claude-sonnet-4-5-20250929-v1:0",
		);

		let endpoint = BedrockSigv4Adapter::default_endpoint(AdapterKind::BedrockSigv4);
		let endpoint = override_endpoint_region(endpoint, signing_region);
		let url = BedrockSigv4Adapter::get_service_url(&model, ServiceType::Chat, endpoint)
			.expect("the Bedrock Converse URL should build");

		assert!(
			url.contains(&format!("bedrock-runtime.{signing_region}.amazonaws.com")),
			"request URL region != signing region; SigV4 would fail with SignatureDoesNotMatch. \
			 signing_region={signing_region} url={url}"
		);
	}

	/// A user-supplied endpoint must not be rewritten.
	#[test]
	fn user_supplied_endpoint_is_left_alone() {
		let custom = Endpoint::from_static("https://vpce-0123.bedrock-runtime.eu-west-1.vpce.amazonaws.com/");
		let endpoint = override_endpoint_region(custom, "us-east-1");

		assert_eq!(
			endpoint.base_url(),
			"https://vpce-0123.bedrock-runtime.eu-west-1.vpce.amazonaws.com/"
		);
	}
}
