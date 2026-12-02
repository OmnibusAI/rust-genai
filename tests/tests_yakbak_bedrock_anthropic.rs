//! Replay integration tests for the Bedrock Anthropic adapters (Anthropic Messages through
//! `InvokeModel` / `InvokeModelWithResponseStream`).
//!
//! These tests use pre-recorded cassettes from `tests/data/yakbak/bedrock_anthropic/`, recorded
//! against Claude Opus 5.5 in us-west-2 with the bearer adapter (`record_bedrock_anthropic_*` in
//! `tests_yakbak_record.rs`). Streaming cassettes are raw AWS event-stream bytes (binary), each
//! frame carrying one base64-encoded Anthropic event. A `.status` sidecar replays a non-200 status.

mod support;

use genai::Error;
use genai::chat::*;
use serde_json::{Value, json};
use std::sync::Arc;
use support::common_tests::FrameSpy;
use support::yakbak::replay_client;
use support::{TestResult, extract_stream_end, get_big_content};
use tokio_stream::StreamExt;

const MODEL: &str = "bedrock_anthropic_api::us.anthropic.claude-opus-5-5";

const BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

const BINDING_QUESTION: &str =
	"My favorite number is 7. What is the sum of the first 12 prime numbers? Check your arithmetic.";
const BINDING_QUESTION_EDITED: &str =
	"My favorite number is 9. What is the sum of the first 12 prime numbers? Check your arithmetic.";
const BINDING_FOLLOW_UP: &str = "Now multiply that sum by my favorite number.";

// region:    --- Fixtures

fn reasoning_options() -> ChatOptions {
	ChatOptions::default()
		.with_stream_accumulation(true)
		.with_include_reasoning(true)
		.with_reasoning_effort(ReasoningEffort::Medium)
}

/// The picnic tool request behind a system prompt over the prompt-cache minimum, marked for caching.
fn cache_tool_request() -> TestResult<ChatRequest> {
	Ok(ChatRequest::new(vec![
		ChatMessage::system(get_big_content()?.repeat(3)).with_options(CacheControl::Ephemeral),
		ChatMessage::user(
			"Ignore the code above. I'm planning a picnic and can't decide between Paris and Lyon, France. \
			 Think it through step by step, then check the weather (in C) for the city you'd consider first.",
		),
	])
	.append_tool(Tool::new("get_weather").with_schema(json!({
		"type": "object",
		"properties": {
			"city": { "type": "string" },
			"country": { "type": "string" },
			"unit": { "type": "string", "enum": ["C", "F"] }
		},
		"required": ["city", "country", "unit"],
	}))))
}

fn binding_options(prefix_mismatch_behavior: &str) -> ChatOptions {
	reasoning_options()
		.with_reasoning_effort(ReasoningEffort::High)
		.with_extra_body(json!({
			"anthropic_beta": [BINDING_BETA],
			"thinking": {
				"type": "adaptive",
				"display": "summarized",
				"block_binding": { "prefix_mismatch_behavior": prefix_mismatch_behavior },
			},
		}))
}

/// Streams the binding probe's first turn and returns the request replaying its signed thinking
/// after the earlier user message is edited.
async fn binding_second_request(client: &genai::Client, options: &ChatOptions) -> TestResult<ChatRequest> {
	let first_request = ChatRequest::new(vec![ChatMessage::user(BINDING_QUESTION)]);
	let stream_res = client.exec_chat_stream(MODEL, first_request, Some(options)).await?;
	let first = extract_stream_end(stream_res.stream).await?;
	assert_eq!(first.thought_signature_chunks.len(), 1);
	let content = first.stream_end.captured_content.ok_or("captured content")?;
	assert!(matches!(&content.parts()[0], ContentPart::ThoughtSignature(_)));

	Ok(ChatRequest::new(vec![
		ChatMessage::user(BINDING_QUESTION_EDITED),
		ChatMessage::assistant(content),
		ChatMessage::user(BINDING_FOLLOW_UP),
	]))
}

/// Bedrock's edits to the Anthropic body: no `model` or `stream`, `anthropic_version` set.
fn assert_bedrock_body(request: &Value) {
	assert!(request.get("model").is_none(), "request: {request}");
	assert!(request.get("stream").is_none(), "request: {request}");
	assert_eq!(request["anthropic_version"], "bedrock-2023-05-31");
}

// endregion: --- Fixtures

/// Adaptive thinking with a tool, behind a cached system prompt. Round 1 streams summarized
/// thinking, its signature and a tool call, and writes the cache; round 2 replays the thinking
/// ahead of the tool call and reads the cache.
#[tokio::test]
async fn test_yakbak_bedrock_anthropic_cache_thinking_tool_stream_round_trip() -> TestResult<()> {
	// -- Setup & Fixtures
	let (client, server) = replay_client("bedrock_anthropic", "cache_thinking_tool_stream").await?;
	let options = reasoning_options();
	let initial_request = cache_tool_request()?;

	// -- Exec: round 1
	let stream_res = client.exec_chat_stream(MODEL, initial_request.clone(), Some(&options)).await?;
	let first = extract_stream_end(stream_res.stream).await?;

	// -- Check: thinking text and signature captured, in order, before the tool call
	let reasoning = first.reasoning_content.clone().ok_or("streamed reasoning")?;
	assert!(!reasoning.is_empty());
	assert_eq!(first.thought_signature_chunks.len(), 1);
	let signature = first.thought_signature_chunks[0].clone();
	let parts = first.stream_end.captured_content.as_ref().ok_or("captured content")?.parts();
	assert!(matches!(&parts[0], ContentPart::ThoughtSignature(sig) if *sig == signature));
	assert!(matches!(&parts[1], ContentPart::ReasoningContent(text) if *text == reasoning));
	assert!(matches!(parts.last(), Some(ContentPart::ToolCall(_))));

	let tool_calls = first.stream_end.captured_tool_calls().ok_or("tool calls")?;
	assert_eq!(tool_calls.len(), 1);
	assert_eq!(tool_calls[0].fn_name, "get_weather");
	assert!(tool_calls[0].call_id.starts_with("toolu_bdrk_"));
	assert!(matches!(
		first.stream_end.captured_stop_reason,
		Some(StopReason::ToolCall(_))
	));

	let usage = first.stream_end.captured_usage.as_ref().ok_or("round 1 usage")?;
	let prompt_details = usage.prompt_tokens_details.as_ref().ok_or("round 1 prompt details")?;
	assert!(prompt_details.cache_creation_tokens.unwrap_or_default() > 0);
	assert_eq!(prompt_details.cached_tokens.unwrap_or_default(), 0);
	let completion_details = usage.completion_tokens_details.as_ref().ok_or("round 1 completion details")?;
	assert!(completion_details.reasoning_tokens.unwrap_or_default() > 0);

	// -- Exec: round 2
	let tool_call = tool_calls[0].clone();
	let continuation_request = initial_request.append_tool_use_from_stream_end(
		&first.stream_end,
		ToolResponse::from_tool_call(&tool_call, r#"{"weather": "Sunny", "temperature": "24C"}"#),
	);
	let continuation_res = client.exec_chat_stream(MODEL, continuation_request, Some(&options)).await?;
	let continuation = extract_stream_end(continuation_res.stream).await?;

	// -- Check: the answer reads the cache
	assert!(!continuation.content.as_deref().unwrap_or_default().is_empty());
	assert!(matches!(
		continuation.stream_end.captured_stop_reason,
		Some(StopReason::Completed(_))
	));
	let usage = continuation.stream_end.captured_usage.as_ref().ok_or("round 2 usage")?;
	let prompt_details = usage.prompt_tokens_details.as_ref().ok_or("round 2 prompt details")?;
	assert!(prompt_details.cached_tokens.unwrap_or_default() > 0);

	// -- Check: the outgoing bodies
	let requests = server.replay_requests().await;
	assert_eq!(requests.len(), 2);
	for request in &requests {
		assert_bedrock_body(request);
		assert_eq!(request["system"][0]["cache_control"], json!({"type": "ephemeral"}));
		assert_eq!(
			request["thinking"],
			json!({"type": "adaptive", "display": "summarized"})
		);
		assert_eq!(request["output_config"]["effort"], "medium");
	}
	let assistant = &requests[1]["messages"][1];
	assert_eq!(assistant["role"], "assistant");
	let blocks = assistant["content"].as_array().ok_or("assistant content blocks")?;
	assert_eq!(blocks[0]["type"], "thinking");
	assert_eq!(blocks[0]["signature"], signature.as_str());
	assert_eq!(blocks[0]["thinking"], reasoning.as_str());
	assert_eq!(blocks.last().ok_or("last block")?["type"], "tool_use");

	Ok(())
}

/// `thinking.block_binding` with `drop_block`: thinking replayed after an edited earlier message
/// is dropped, and the frame sink sees `input_transformations` in `message_start`.
#[tokio::test]
async fn test_yakbak_bedrock_anthropic_binding_drop_block_stream() -> TestResult<()> {
	// -- Setup & Fixtures
	let (client, server) = replay_client("bedrock_anthropic", "binding_drop_block_stream").await?;
	let spy = Arc::new(FrameSpy::default());
	let sink: Arc<dyn ChatFrameSink> = spy.clone();
	let options = binding_options("drop_block");
	let second_request = binding_second_request(&client, &options).await?;

	// -- Exec
	let second_options = options.with_raw_frame_sink_arc(sink);
	let stream_res = client.exec_chat_stream(MODEL, second_request, Some(&second_options)).await?;
	let second = extract_stream_end(stream_res.stream).await?;

	// -- Check: the answer streams, and message_start reports the dropped block
	assert!(!second.content.as_deref().unwrap_or_default().is_empty());
	assert_eq!(spy.stream_end_count(), 1);
	assert_eq!(spy.error_count(), 0);
	let frames = spy.frames();
	let message_start = frames
		.iter()
		.find(|frame| frame.event.as_deref() == Some("message_start"))
		.and_then(|frame| frame.data.as_json())
		.ok_or("message_start frame")?;
	assert_eq!(
		message_start["message"]["input_transformations"],
		json!([{
			"type": "thinking_dropped",
			"path": "messages.1.content.0",
			"reason": "prefix_binding_mismatch",
		}])
	);

	// -- Check: the outgoing bodies carry the beta and the binding, and the replayed thinking
	let requests = server.replay_requests().await;
	assert_eq!(requests.len(), 2);
	for request in &requests {
		assert_bedrock_body(request);
		assert_eq!(request["anthropic_beta"], json!([BINDING_BETA]));
		assert_eq!(
			request["thinking"]["block_binding"],
			json!({"prefix_mismatch_behavior": "drop_block"})
		);
	}
	assert!(requests[1]["messages"][0].to_string().contains("favorite number is 9"));
	assert_eq!(requests[1]["messages"][1]["content"][0]["type"], "thinking");

	Ok(())
}

/// `thinking.block_binding` with `error`: Bedrock rejects the edited conversation with a 400 before
/// the stream starts, which ends the stream with `Error::WebStream` wrapping the `HttpError`.
#[tokio::test]
async fn test_yakbak_bedrock_anthropic_binding_error_stream_400() -> TestResult<()> {
	// -- Setup & Fixtures
	let (client, server) = replay_client("bedrock_anthropic", "binding_error_stream").await?;
	let options = binding_options("error");
	let second_request = binding_second_request(&client, &options).await?;

	// -- Exec
	let stream_res = client.exec_chat_stream(MODEL, second_request, Some(&options)).await?;
	let events: Vec<_> = stream_res.stream.collect().await;

	// -- Check
	assert!(
		!events.iter().any(|event| matches!(event, Ok(ChatStreamEvent::End(_)))),
		"a rejected request has no end"
	);
	let error = events
		.into_iter()
		.find_map(|event| event.err())
		.ok_or("the stream should end with an error")?;
	let Error::WebStream { error, .. } = error else {
		return Err(format!("expected Error::WebStream, got: {error}").into());
	};
	let Some(Error::HttpError { status, body, .. }) = error.downcast_ref::<Error>() else {
		return Err(format!("expected Error::HttpError, got: {error}").into());
	};
	assert_eq!(status.as_u16(), 400);
	assert!(body.contains("bound to a different conversation"), "body: {body}");
	assert!(body.contains("messages.1.content.0"), "body: {body}");

	let requests = server.replay_requests().await;
	assert_eq!(requests.len(), 2);
	assert_eq!(
		requests[1]["thinking"]["block_binding"],
		json!({"prefix_mismatch_behavior": "error"})
	);

	Ok(())
}

/// A non-streamed call with a JSON-schema `response_format`, sent as `output_config.format`.
#[tokio::test]
async fn test_yakbak_bedrock_anthropic_json_schema_non_stream() -> TestResult<()> {
	// -- Setup & Fixtures
	let (client, server) = replay_client("bedrock_anthropic", "json_schema_non_stream").await?;
	let schema = json!({
		"type": "object",
		"additionalProperties": false,
		"properties": {
			"all_models": {
				"type": "array",
				"items": {
					"type": "object",
					"additionalProperties": false,
					"properties": {
						"maker": { "type": "string" },
						"model_name": { "type": "string" }
					},
					"required": ["maker", "model_name"]
				}
			}
		},
		"required": ["all_models"]
	});
	let options = ChatOptions::default().with_response_format(JsonSpec::new("models", schema.clone()));
	let chat_req = ChatRequest::new(vec![
		ChatMessage::system("Turn the user content into the most probable JSON content."),
		ChatMessage::user(
			"| Model          | Maker\n| gpt-4o         | OpenAI\n| gpt-4o-mini    | OpenAI\n| llama-3.1-70B  | Meta\n",
		),
	]);

	// -- Exec
	let res = client.exec_chat(MODEL, chat_req, Some(&options)).await?;

	// -- Check
	let content = res.first_text().ok_or("text content")?;
	let parsed: Value = serde_json::from_str(content).map_err(|err| format!("not valid JSON: {err}"))?;
	let models = parsed["all_models"].as_array().ok_or("all_models")?;
	assert_eq!(models.len(), 3);
	assert_eq!(models[0]["maker"], "OpenAI");
	assert!(res.usage.prompt_tokens.unwrap_or_default() > 0);
	assert!(matches!(res.stop_reason, Some(StopReason::Completed(_))));

	let requests = server.replay_requests().await;
	assert_eq!(requests.len(), 1);
	assert_bedrock_body(&requests[0]);
	assert_eq!(
		requests[0]["output_config"]["format"],
		json!({"type": "json_schema", "schema": schema})
	);

	Ok(())
}
