type Result<T> = core::result::Result<T, Box<dyn std::error::Error>>; // For tests.

use super::BedrockAnthropicEventSource;
use crate::adapter::AdapterKind;
use crate::adapter::adapters::anthropic::AnthropicStreamer;
use crate::adapter::adapters::bedrock::event_stream::build_frame;
use crate::adapter::inter_stream::InterStreamEvent;
use crate::chat::{ChatOptionsSet, CollectorSink, FrameCtx};
use crate::error::BoxError;
use crate::webc::{Event, FrameTap, FrameTapSource};
use crate::{Error, ModelIden};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use bytes::Bytes;
use futures::StreamExt;
use serde_json::{Value, json};
use std::sync::Arc;

// region:    --- Tests

#[tokio::test]
async fn test_bedrock_anthropic_event_source_decodes_chunks() -> Result<()> {
	// -- Setup & Fixtures
	let events = [
		json!({"type": "message_start", "message": {"input_transformations": []}}),
		json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
		json!({"type": "message_stop"}),
	];
	let frames = events.iter().map(chunk_frame).collect::<Vec<_>>();

	// -- Exec
	let items = collect(source_over(frames)).await;

	// -- Check
	assert!(matches!(items.first(), Some(Item::Open)), "{items:?}");
	let messages = messages(&items)?;
	assert_eq!(messages.len(), events.len());
	for ((event, data), expected) in messages.iter().zip(&events) {
		assert_eq!(Some(event.as_str()), expected["type"].as_str());
		assert_eq!(&serde_json::from_str::<Value>(data)?, expected);
	}
	Ok(())
}

#[tokio::test]
async fn test_bedrock_anthropic_event_source_reassembles_split_frames() -> Result<()> {
	// -- Setup & Fixtures
	let frame = chunk_frame(&json!({"type": "message_stop"}));
	let (first, second) = frame.split_at(frame.len() / 2);
	let chunks = vec![first.to_vec(), second.to_vec()];

	// -- Exec
	let items = collect(source_over(chunks)).await;

	// -- Check
	let messages = messages(&items)?;
	assert_eq!(messages.len(), 1);
	assert_eq!(messages[0].0, "message_stop");
	Ok(())
}

#[tokio::test]
async fn test_bedrock_anthropic_event_source_exception_frame_becomes_error_event() -> Result<()> {
	// -- Setup & Fixtures
	let frame = build_frame(
		&[
			(":message-type", "exception"),
			(":exception-type", "throttlingException"),
			(":content-type", "application/json"),
		],
		br#"{"message":"Too many requests, please wait before trying again."}"#,
	);

	// -- Exec
	let items = collect(source_over(vec![frame])).await;

	// -- Check
	let messages = messages(&items)?;
	assert_eq!(messages.len(), 1);
	assert_eq!(messages[0].0, "error");
	assert_eq!(
		serde_json::from_str::<Value>(&messages[0].1)?,
		json!({
			"type": "error",
			"error": {
				"type": "throttlingException",
				"message": "Too many requests, please wait before trying again.",
			},
		})
	);
	Ok(())
}

#[tokio::test]
async fn test_bedrock_anthropic_event_source_error_frame_becomes_error_event() -> Result<()> {
	// -- Setup & Fixtures
	let frame = build_frame(
		&[
			(":message-type", "error"),
			(":error-code", "InternalFailure"),
			(":error-message", "Something went wrong"),
		],
		b"",
	);

	// -- Exec
	let items = collect(source_over(vec![frame])).await;

	// -- Check
	let messages = messages(&items)?;
	assert_eq!(messages.len(), 1);
	assert_eq!(messages[0].0, "error");
	assert_eq!(
		serde_json::from_str::<Value>(&messages[0].1)?,
		json!({"type": "error", "error": {"type": "InternalFailure", "message": "Something went wrong"}})
	);
	Ok(())
}

#[tokio::test]
async fn test_bedrock_anthropic_event_source_crc_mismatch_errors_once_then_ends() -> Result<()> {
	// -- Setup & Fixtures
	let good = chunk_frame(&json!({"type": "message_start", "message": {}}));
	let mut bad = chunk_frame(&json!({"type": "message_stop"}));
	let last = bad.last_mut().ok_or("empty frame")?;
	*last ^= 0xFF;
	let after = chunk_frame(&json!({"type": "message_stop"}));

	// -- Exec
	let items = collect(source_over(vec![good, bad, after])).await;

	// -- Check
	assert_eq!(items.len(), 3, "Open, one message, one error, then the end: {items:?}");
	assert!(matches!(&items[1], Item::Message(event, _) if event == "message_start"));
	match &items[2] {
		Item::Err(err) => assert!(err.contains("message CRC mismatch"), "{err}"),
		other => return Err(format!("expected an error, got {other:?}").into()),
	}
	Ok(())
}

#[tokio::test]
async fn test_bedrock_anthropic_event_source_invalid_base64_errors_once_then_ends() -> Result<()> {
	// -- Setup & Fixtures
	let bad = build_frame(&chunk_headers(), br#"{"bytes":"not base64!"}"#);
	let after = chunk_frame(&json!({"type": "message_stop"}));

	// -- Exec
	let items = collect(source_over(vec![bad, after])).await;

	// -- Check
	assert_eq!(items.len(), 2, "{items:?}");
	assert!(
		matches!(&items[1], Item::Err(err) if err.contains("base64")),
		"{items:?}"
	);
	Ok(())
}

#[tokio::test]
async fn test_bedrock_anthropic_event_source_byte_stream_error_ends_the_stream() -> Result<()> {
	// -- Setup & Fixtures
	let chunks: Vec<core::result::Result<Bytes, BoxError>> = vec![
		Err("connection reset".into()),
		Ok(Bytes::from(chunk_frame(&json!({"type": "message_stop"})))),
	];
	let source = BedrockAnthropicEventSource::new(futures::stream::iter(chunks));

	// -- Exec
	let items = collect(source).await;

	// -- Check
	assert_eq!(items.len(), 2, "{items:?}");
	assert!(
		matches!(&items[1], Item::Err(err) if err == "connection reset"),
		"{items:?}"
	);
	Ok(())
}

#[tokio::test]
async fn test_bedrock_anthropic_event_source_frame_tap_sees_events_and_errors() -> Result<()> {
	// -- Setup & Fixtures
	let sink = Arc::new(CollectorSink::new());
	let tap = FrameTap::new(
		sink.clone(),
		FrameCtx::new(ModelIden::new(
			AdapterKind::BedrockAnthropicApi,
			"us.anthropic.claude-opus-5-5",
		)),
	);
	let message_start =
		json!({"type": "message_start", "message": {"input_transformations": [{"type": "thinking_dropped"}]}});
	let frames = vec![
		chunk_frame(&message_start),
		build_frame(
			&[(":message-type", "exception"), (":exception-type", "modelStreamErrorException")],
			br#"{"message":"boom"}"#,
		),
	];
	let source = source_over(frames).with_frame_tap(Some(tap));

	// -- Exec
	let _ = collect(source).await;

	// -- Check
	let frames = sink.frames();
	assert_eq!(frames.len(), 2);
	assert_eq!(frames[0].event.as_deref(), Some("message_start"));
	assert_eq!(frames[0].data.as_json(), Some(&message_start));
	assert_eq!(frames[1].event.as_deref(), Some("error"));
	assert_eq!(
		frames[1].data.as_json(),
		Some(&json!({"type": "error", "error": {"type": "modelStreamErrorException", "message": "boom"}}))
	);
	Ok(())
}

#[tokio::test]
async fn test_bedrock_anthropic_event_source_feeds_anthropic_streamer() -> Result<()> {
	// -- Setup & Fixtures
	let frames = vec![
		chunk_frame(&json!({"type": "message_start", "message": {"usage": {"input_tokens": 10, "output_tokens": 1}}})),
		chunk_frame(&json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})),
		chunk_frame(
			&json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}),
		),
		build_frame(
			&[(":message-type", "exception"), (":exception-type", "throttlingException")],
			br#"{"message":"slow down"}"#,
		),
	];
	let model_iden = ModelIden::new(AdapterKind::BedrockAnthropicApi, "us.anthropic.claude-opus-5-5");
	let streamer = AnthropicStreamer::new(source_over(frames), model_iden, ChatOptionsSet::default());

	// -- Exec
	let events = streamer.collect::<Vec<_>>().await;

	// -- Check
	assert!(matches!(events.first(), Some(Ok(InterStreamEvent::Start))));
	assert!(
		events
			.iter()
			.any(|event| matches!(event, Ok(InterStreamEvent::Chunk(text)) if text == "Hello")),
		"{events:?}"
	);
	match events.last() {
		Some(Err(Error::ChatResponse { body, .. })) => {
			assert_eq!(body["error"]["type"], "throttlingException");
			assert_eq!(body["error"]["message"], "slow down");
		}
		other => return Err(format!("expected Error::ChatResponse, got {other:?}").into()),
	}
	Ok(())
}

// endregion: --- Tests

// region:    --- Support

#[derive(Debug)]
enum Item {
	Open,
	Message(String, String),
	Err(String),
}

fn chunk_headers() -> [(&'static str, &'static str); 3] {
	[
		(":message-type", "event"),
		(":event-type", "chunk"),
		(":content-type", "application/json"),
	]
}

/// A `chunk` frame carrying `event`, as Bedrock frames each Anthropic event.
fn chunk_frame(event: &Value) -> Vec<u8> {
	let payload = json!({"bytes": BASE64.encode(event.to_string())});
	build_frame(&chunk_headers(), payload.to_string().as_bytes())
}

fn source_over(chunks: Vec<Vec<u8>>) -> BedrockAnthropicEventSource {
	let chunks = chunks
		.into_iter()
		.map(|chunk| Ok::<_, BoxError>(Bytes::from(chunk)))
		.collect::<Vec<_>>();
	BedrockAnthropicEventSource::new(futures::stream::iter(chunks))
}

async fn collect(source: BedrockAnthropicEventSource) -> Vec<Item> {
	source
		.map(|item| match item {
			Ok(Event::Open) => Item::Open,
			Ok(Event::Message(message)) => Item::Message(message.event, message.data),
			Err(err) => Item::Err(err.to_string()),
		})
		.collect()
		.await
}

/// The `(event, data)` of every message, failing on any error item.
fn messages(items: &[Item]) -> Result<Vec<(String, String)>> {
	items
		.iter()
		.filter_map(|item| match item {
			Item::Open => None,
			Item::Message(event, data) => Some(Ok((event.clone(), data.clone()))),
			Item::Err(err) => Some(Err(format!("unexpected error item: {err}").into())),
		})
		.collect()
}

// endregion: --- Support
