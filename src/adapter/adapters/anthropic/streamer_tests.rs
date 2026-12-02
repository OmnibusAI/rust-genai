type Result<T> = core::result::Result<T, Box<dyn std::error::Error>>;

use super::{AnthropicStreamer, ThinkingBlock, merge_usage_snapshot};
use crate::adapter::AdapterKind;
use crate::adapter::inter_stream::InterStreamEvent;
use crate::adapter::inter_stream::InterStreamThoughtBlock;
use crate::chat::{ChatOptions, ChatOptionsSet, CollectorSink, StopReason, Usage};
use crate::error::BoxError;
use crate::webc::{Event, FrameTap, FrameTapSource, Message};
use crate::{Error, ModelIden};
use futures::{Stream, StreamExt};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

// region:    --- Fake Source

/// An in-memory event source yielding `Event::Open`, then the given messages, tapping each
/// message as `EventSourceStream` does.
struct FakeEventSource {
	events: VecDeque<core::result::Result<Event, BoxError>>,
	frame_tap: Option<FrameTap>,
}

impl FakeEventSource {
	fn new(messages: &[(&str, Value)]) -> Self {
		let mut events: VecDeque<core::result::Result<Event, BoxError>> = VecDeque::from([Ok(Event::Open)]);
		events.extend(messages.iter().map(|(event, data)| {
			Ok(Event::Message(Message {
				event: event.to_string(),
				data: data.to_string(),
			}))
		}));
		Self {
			events,
			frame_tap: None,
		}
	}
}

impl FrameTapSource for FakeEventSource {
	fn with_frame_tap(mut self, tap: Option<FrameTap>) -> Self {
		self.frame_tap = tap;
		self
	}

	fn frame_tap(&self) -> Option<FrameTap> {
		self.frame_tap.clone()
	}
}

impl Stream for FakeEventSource {
	type Item = core::result::Result<Event, BoxError>;

	fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
		let this = self.get_mut();
		let event = this.events.pop_front();
		if let (Some(Ok(Event::Message(message))), Some(tap)) = (&event, this.frame_tap.as_mut()) {
			tap.on_frame(Some(&message.event), &message.data);
		}
		Poll::Ready(event)
	}
}

// endregion: --- Fake Source

// region:    --- Support

fn model_iden() -> ModelIden {
	ModelIden::new(AdapterKind::Anthropic, "claude-opus-5-5")
}

fn text_stream_messages() -> Vec<(&'static str, Value)> {
	vec![
		(
			"message_start",
			json!({"type": "message_start", "message": {"usage": {"input_tokens": 10, "output_tokens": 1}}}),
		),
		(
			"content_block_start",
			json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
		),
		(
			"content_block_delta",
			json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}}),
		),
		(
			"content_block_delta",
			json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " world"}}),
		),
		("content_block_stop", json!({"type": "content_block_stop", "index": 0})),
		(
			"message_delta",
			json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}}),
		),
		("message_stop", json!({"type": "message_stop"})),
	]
}

async fn collect(streamer: AnthropicStreamer<FakeEventSource>) -> Vec<crate::Result<InterStreamEvent>> {
	streamer.collect().await
}

// endregion: --- Support

#[tokio::test]
async fn test_anthropic_streamer_text_stream_ends_with_usage() -> Result<()> {
	// -- Setup & Fixtures
	let options = ChatOptions::default().with_stream_accumulation(true);
	let options_set = ChatOptionsSet::default().with_chat_options(Some(&options));
	let source = FakeEventSource::new(&text_stream_messages());
	let streamer = AnthropicStreamer::new(source, model_iden(), options_set);

	// -- Exec
	let events = collect(streamer).await;

	// -- Check
	let mut events = events.into_iter().collect::<crate::Result<Vec<_>>>()?.into_iter();
	assert!(matches!(events.next(), Some(InterStreamEvent::Start)));
	assert!(matches!(events.next(), Some(InterStreamEvent::Chunk(text)) if text == "Hello"));
	assert!(matches!(events.next(), Some(InterStreamEvent::Chunk(text)) if text == " world"));
	let Some(InterStreamEvent::End(end)) = events.next() else {
		return Err("expected InterStreamEvent::End".into());
	};
	assert!(events.next().is_none(), "nothing after End");

	let usage = end.captured_usage.ok_or("usage should be captured")?;
	assert_eq!(usage.prompt_tokens, Some(10));
	assert_eq!(usage.completion_tokens, Some(5));
	assert_eq!(usage.total_tokens, Some(15));
	assert_eq!(end.captured_text_content.as_deref(), Some("Hello world"));
	assert!(matches!(end.captured_stop_reason, Some(StopReason::Completed(_))));

	Ok(())
}

#[tokio::test]
async fn test_anthropic_streamer_error_event_is_chat_response_then_ends() -> Result<()> {
	// -- Setup & Fixtures
	let error_body = json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}});
	let mut messages = text_stream_messages();
	// The error lands after message_start; the rest of the stream must not be read.
	messages.insert(1, ("error", error_body.clone()));
	let source = FakeEventSource::new(&messages);
	let streamer = AnthropicStreamer::new(source, model_iden(), ChatOptionsSet::default());

	// -- Exec
	let events = collect(streamer).await;

	// -- Check
	assert_eq!(events.len(), 2, "Start, then the error, then the end of the stream");
	assert!(matches!(events[0], Ok(InterStreamEvent::Start)));
	match &events[1] {
		Err(Error::ChatResponse { model_iden, body }) => {
			assert_eq!(model_iden.model_name.as_str(), "claude-opus-5-5");
			assert_eq!(body, &error_body);
		}
		other => return Err(format!("expected Error::ChatResponse, got {other:?}").into()),
	}

	Ok(())
}

#[tokio::test]
async fn test_anthropic_streamer_frame_tap_sees_source_frames() -> Result<()> {
	// -- Setup & Fixtures
	let sink = Arc::new(CollectorSink::new());
	let options = ChatOptions::default().with_raw_frame_sink_arc(sink.clone());
	let options_set = ChatOptionsSet::default().with_chat_options(Some(&options));
	let source = FakeEventSource::new(&text_stream_messages());
	let streamer = AnthropicStreamer::new(source, model_iden(), options_set);

	// -- Exec
	let has_tap = streamer.frame_tap().is_some();
	let _ = collect(streamer).await;

	// -- Check
	assert!(has_tap, "a configured sink should give the streamer a tap");
	let frames = sink.frames();
	let event_names = frames.iter().map(|frame| frame.event.as_deref()).collect::<Vec<_>>();
	assert_eq!(event_names.first(), Some(&Some("message_start")));
	assert_eq!(event_names.last(), Some(&Some("message_stop")));
	assert_eq!(frames.len(), text_stream_messages().len());
	assert_eq!(
		frames[0]
			.data
			.as_json()
			.and_then(|data| data.pointer("/message/usage/input_tokens")),
		Some(&json!(10))
	);

	Ok(())
}

// region:    --- Signature and Usage

fn signature(start: &str, deltas: &[&str]) -> Option<String> {
	let mut block = ThinkingBlock::new(None, Some(start.to_string()));
	for delta in deltas {
		block.append_signature_delta(delta);
	}
	match block.into_thought_block()? {
		InterStreamThoughtBlock::Signed { signature, .. } => Some(signature),
		InterStreamThoughtBlock::Custom(_) => None,
	}
}

#[test]
fn test_anthropic_streamer_split_signature_deltas_form_one_logical_block_signature() {
	assert_eq!(
		signature("", &["signed-", "fragmented"]).as_deref(),
		Some("signed-fragmented")
	);
}

#[test]
fn test_anthropic_streamer_start_and_delta_signature_variants_form_one_logical_signature() {
	// A start-only signature is kept as-is.
	assert_eq!(signature("start-only", &[]).as_deref(), Some("start-only"));
	// A non-empty start seeds the buffer and later deltas append to it.
	assert_eq!(signature("signed-", &["suffix"]).as_deref(), Some("signed-suffix"));
	// Chunks concatenate verbatim, including when a chunk repeats earlier bytes.
	// Signatures are opaque base64, so no resend/overlap collapsing is applied.
	assert_eq!(signature("ab", &["ab"]).as_deref(), Some("abab"));
	assert_eq!(signature("", &["QUJD", "QUJD"]).as_deref(), Some("QUJDQUJD"));
}

#[test]
fn test_anthropic_streamer_usage_captures_thinking_tokens_as_reasoning_tokens() -> Result<()> {
	let mut usage: Option<Usage> = None;
	merge_usage_snapshot(&mut usage, json!({"input_tokens": 25, "output_tokens": 1}));
	merge_usage_snapshot(
		&mut usage,
		json!({"output_tokens": 120, "output_tokens_details": {"thinking_tokens": 80}}),
	);

	let usage = usage.ok_or("usage should be set")?;
	assert_eq!(usage.prompt_tokens, Some(25));
	assert_eq!(usage.completion_tokens, Some(120));
	assert_eq!(
		usage.completion_tokens_details.and_then(|details| details.reasoning_tokens),
		Some(80)
	);

	Ok(())
}

#[test]
fn test_anthropic_streamer_usage_without_thinking_tokens_has_no_completion_details() -> Result<()> {
	let mut usage: Option<Usage> = None;
	merge_usage_snapshot(&mut usage, json!({"input_tokens": 25, "output_tokens": 10}));
	merge_usage_snapshot(
		&mut usage,
		json!({"output_tokens": 12, "output_tokens_details": {"thinking_tokens": 0}}),
	);

	let usage = usage.ok_or("usage should be set")?;
	assert!(usage.completion_tokens_details.is_none());

	Ok(())
}

// endregion: --- Signature and Usage
