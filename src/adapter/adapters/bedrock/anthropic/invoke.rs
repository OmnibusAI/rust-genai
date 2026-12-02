//! Request building and streaming shared by the two Bedrock Anthropic adapters: the Messages body
//! with Bedrock's edits, the `InvokeModel` URLs and the chat stream.

use super::event_source::BedrockAnthropicEventSource;
use crate::adapter::ServiceType;
use crate::adapter::adapters::anthropic::{AnthropicAdapter, AnthropicStreamer};
use crate::adapter::adapters::bedrock::shared::{
	ServicePaths, anthropic_model_name, async_stream_bytes, build_service_url,
};
use crate::chat::{ChatOptionsSet, ChatRequest, ChatStream, ChatStreamResponse};
use crate::resolver::Endpoint;
use crate::webc::StreamRequest as RequestBuilder;
use crate::{ModelIden, Result};
use serde_json::Value;
use value_ext::JsonValueExt;

// region:    --- Constants

/// `InvokeModel` and `InvokeModelWithResponseStream` path suffixes.
pub(super) const INVOKE_PATHS: ServicePaths = ServicePaths {
	chat: "invoke",
	chat_stream: "invoke-with-response-stream",
};

/// The `anthropic_version` Bedrock requires in the body.
const BEDROCK_ANTHROPIC_VERSION: &str = "bedrock-2023-05-31";

/// Current Anthropic inference-profile IDs. Dynamic listing needs the `bedrock` control-plane
/// API, not `bedrock-runtime`, so this is a hard-coded snapshot.
pub(super) fn curated_model_names() -> Vec<String> {
	[
		"us.anthropic.claude-opus-5-5",
		"global.anthropic.claude-opus-5-5",
		"us.anthropic.claude-haiku-5-5",
		"global.anthropic.claude-opus-4-7",
		"us.anthropic.claude-sonnet-4-6",
		"us.anthropic.claude-sonnet-4-5-20250929-v1:0",
		"us.anthropic.claude-haiku-4-5-20251001-v1:0",
		"global.anthropic.claude-haiku-4-5-20251001-v1:0",
	]
	.into_iter()
	.map(String::from)
	.collect()
}

// endregion: --- Constants

// region:    --- Request

/// The URL and body of one `InvokeModel` / `InvokeModelWithResponseStream` request.
pub(super) struct InvokeRequest {
	pub(super) url: String,
	pub(super) payload: Value,
}

/// Builds the request URL and the Messages body with Bedrock's edits.
pub(super) fn build_invoke_request(
	model: &ModelIden,
	service_type: ServiceType,
	endpoint: Endpoint,
	chat_req: ChatRequest,
	options_set: ChatOptionsSet<'_, '_>,
) -> Result<InvokeRequest> {
	let (_, model_id) = model.model_name.namespace_and_name();

	// -- URL: `build_service_url` strips any effort suffix.
	let url = build_service_url(model, service_type, endpoint, &INVOKE_PATHS)?;

	// -- Body: built from the Anthropic name, so capabilities (max tokens, effort, sampling) apply.
	let anthropic_model = model.from_name(anthropic_model_name(model_id));
	let mut payload =
		AnthropicAdapter::build_anthropic_request_payload(&anthropic_model, service_type, chat_req, options_set)?;
	apply_bedrock_payload_edits(&mut payload)?;

	Ok(InvokeRequest { url, payload })
}

/// Turns an Anthropic Messages body into Bedrock's. Runs after the builder's `extra_body` merge.
///
/// - `model` is removed: Bedrock takes it from the URL and rejects it in the body.
/// - `stream` is removed: `InvokeModel` rejects `stream: true`, and the streaming API needs none.
/// - `anthropic_version` is set, overriding any caller value.
fn apply_bedrock_payload_edits(payload: &mut Value) -> Result<()> {
	payload.x_remove::<Value>("model")?;
	// `stream` is only present on streaming requests.
	payload.x_remove::<Value>("stream").ok();
	payload.x_insert("anthropic_version", BEDROCK_ANTHROPIC_VERSION)?;

	Ok(())
}

// endregion: --- Request

// region:    --- Stream

/// Streams the Anthropic events out of Bedrock's event-stream response.
pub(super) fn to_chat_stream(
	model_iden: ModelIden,
	reqwest_builder: RequestBuilder,
	options_set: ChatOptionsSet<'_, '_>,
) -> ChatStreamResponse {
	let event_source = BedrockAnthropicEventSource::new(async_stream_bytes(reqwest_builder));
	let streamer = AnthropicStreamer::new(event_source, model_iden.clone(), options_set);
	let frame_tap = streamer.frame_tap();
	let stream = ChatStream::from_inter_stream(streamer).with_frame_tap(frame_tap);
	ChatStreamResponse { model_iden, stream }
}

// endregion: --- Stream

// region:    --- Tests

#[cfg(test)]
#[path = "invoke_tests.rs"]
mod tests;

// endregion: --- Tests
