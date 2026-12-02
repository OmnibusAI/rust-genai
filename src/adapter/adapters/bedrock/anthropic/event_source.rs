//! Turns Bedrock's `InvokeModelWithResponseStream` event stream into the `Event`s that
//! `EventSourceStream` yields for Anthropic's SSE, so `AnthropicStreamer` reads both alike.

use crate::adapter::adapters::bedrock::event_stream::{DecodedFrame, try_parse_frame};
use crate::error::BoxError;
use crate::webc::{Event, FrameTap, FrameTapSource, Message};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use bytes::{Bytes, BytesMut};
use futures::Stream;
use serde_json::{Value, json};
use std::pin::Pin;
use std::task::{Context, Poll};

type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, BoxError>> + Send>>;

/// Yields `Event::Open`, then one `Event::Message` per Anthropic event in the response.
///
/// - A `chunk` frame's payload is `{"bytes": "<base64>"}`; decoded, it is one Anthropic event's
///   JSON, yielded with that event's `type` as the event name.
/// - `exception` and `error` frames become an Anthropic-shaped `error` event:
///   `{"type": "error", "error": {"type": …, "message": …}}`.
/// - The frame tap sees every yielded event as `on_frame(Some(<type>), <JSON>)`.
/// - A byte-stream error, or a frame that fails to decode, is yielded once as `Err`, then the
///   stream ends.
pub(super) struct BedrockAnthropicEventSource {
	inner: ByteStream,
	buf: BytesMut,
	opened: bool,
	done: bool,
	frame_tap: Option<FrameTap>,
}

impl BedrockAnthropicEventSource {
	pub(super) fn new(inner: impl Stream<Item = Result<Bytes, BoxError>> + Send + 'static) -> Self {
		Self {
			inner: Box::pin(inner),
			buf: BytesMut::new(),
			opened: false,
			done: false,
			frame_tap: None,
		}
	}

	/// The next decoded event in the buffer, `Ok(None)` when it holds no complete frame yet.
	fn next_buffered_message(&mut self) -> Result<Option<Message>, String> {
		while let Some(frame) = try_parse_frame(&mut self.buf)? {
			if let Some(message) = frame_to_message(frame)? {
				return Ok(Some(message));
			}
		}
		Ok(None)
	}

	/// Ends the stream with one error.
	fn fail(&mut self, err: BoxError) -> Poll<Option<Result<Event, BoxError>>> {
		self.done = true;
		Poll::Ready(Some(Err(err)))
	}
}

impl FrameTapSource for BedrockAnthropicEventSource {
	fn with_frame_tap(mut self, tap: Option<FrameTap>) -> Self {
		self.frame_tap = tap;
		self
	}

	fn frame_tap(&self) -> Option<FrameTap> {
		self.frame_tap.clone()
	}
}

impl Stream for BedrockAnthropicEventSource {
	type Item = Result<Event, BoxError>;

	fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
		let this = self.get_mut();

		if !this.opened {
			this.opened = true;
			return Poll::Ready(Some(Ok(Event::Open)));
		}

		loop {
			if this.done {
				return Poll::Ready(None);
			}

			// -- Drain the frames already buffered
			match this.next_buffered_message() {
				Ok(Some(message)) => {
					if let Some(frame_tap) = this.frame_tap.as_mut() {
						frame_tap.on_frame(Some(&message.event), &message.data);
					}
					return Poll::Ready(Some(Ok(Event::Message(message))));
				}
				Ok(None) => {}
				Err(err) => return this.fail(format!("Bedrock event-stream decode error: {err}").into()),
			}

			// -- Read more bytes
			match this.inner.as_mut().poll_next(cx) {
				Poll::Ready(Some(Ok(bytes))) => this.buf.extend_from_slice(&bytes),
				Poll::Ready(Some(Err(err))) => return this.fail(err),
				Poll::Ready(None) => {
					this.done = true;
					if !this.buf.is_empty() {
						let len = this.buf.len();
						return this
							.fail(format!("Bedrock event stream ended inside a frame ({len} bytes left)").into());
					}
				}
				Poll::Pending => return Poll::Pending,
			}
		}
	}
}

// region:    --- Frame decoding

/// The Anthropic event a frame carries, `None` for a frame with nothing to yield.
fn frame_to_message(frame: DecodedFrame) -> Result<Option<Message>, String> {
	let header = |name: &str| frame.headers.get(name).map(String::as_str);

	match header(":message-type") {
		Some("event") => match header(":event-type") {
			Some("chunk") => chunk_to_message(&frame.payload).map(Some),
			other => {
				tracing::debug!("Bedrock Anthropic stream: skipping event frame of type {other:?}");
				Ok(None)
			}
		},
		Some("exception") => {
			let error_type = header(":exception-type").unwrap_or("exception");
			let message = serde_json::from_slice::<Value>(&frame.payload)
				.ok()
				.and_then(|payload| payload.get("message").and_then(Value::as_str).map(str::to_string))
				.unwrap_or_else(|| String::from_utf8_lossy(&frame.payload).into_owned());
			Ok(Some(error_message(error_type, &message)))
		}
		Some("error") => {
			let error_type = header(":error-code").unwrap_or("error");
			let message = header(":error-message").unwrap_or_default();
			Ok(Some(error_message(error_type, message)))
		}
		other => {
			tracing::debug!("Bedrock Anthropic stream: skipping frame with message type {other:?}");
			Ok(None)
		}
	}
}

/// Decodes a `chunk` payload, `{"bytes": "<base64>"}`, into the Anthropic event it carries.
fn chunk_to_message(payload: &[u8]) -> Result<Message, String> {
	let chunk: Value = serde_json::from_slice(payload).map_err(|err| format!("chunk payload is not JSON: {err}"))?;
	let encoded = chunk
		.get("bytes")
		.and_then(Value::as_str)
		.ok_or("chunk payload has no 'bytes' string")?;
	let decoded = BASE64
		.decode(encoded)
		.map_err(|err| format!("chunk 'bytes' is not base64: {err}"))?;
	let data = String::from_utf8(decoded).map_err(|err| format!("chunk event is not UTF-8: {err}"))?;
	let event: Value = serde_json::from_str(&data).map_err(|err| format!("chunk event is not JSON: {err}"))?;
	let event_type = event
		.get("type")
		.and_then(Value::as_str)
		.ok_or("chunk event has no 'type' string")?
		.to_string();

	Ok(Message {
		event: event_type,
		data,
	})
}

/// An Anthropic `error` event, as Anthropic's API streams one.
fn error_message(error_type: &str, message: &str) -> Message {
	let data = json!({
		"type": "error",
		"error": {"type": error_type, "message": message},
	});
	Message {
		event: "error".to_string(),
		data: data.to_string(),
	}
}

// endregion: --- Frame decoding

// region:    --- Tests

#[cfg(test)]
#[path = "event_source_tests.rs"]
mod tests;

// endregion: --- Tests
