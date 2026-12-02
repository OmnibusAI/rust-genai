type Result<T> = core::result::Result<T, Box<dyn std::error::Error>>; // For tests.

use super::*;

#[test]
fn test_event_stream_round_trip_frame() -> Result<()> {
	// -- Setup & Fixtures
	let payload = br#"{"bytes":"eyJ0eXBlIjoibWVzc2FnZV9zdG9wIn0="}"#;
	let headers = [
		(":message-type", "event"),
		(":event-type", "chunk"),
		(":content-type", "application/json"),
	];
	let mut buf = BytesMut::from(&build_frame(&headers, payload)[..]);
	buf.extend_from_slice(b"next");

	// -- Exec
	let frame = try_parse_frame(&mut buf)?.ok_or("Should decode a frame")?;

	// -- Check
	for (name, value) in headers {
		assert_eq!(frame.headers.get(name).map(String::as_str), Some(value));
	}
	assert_eq!(frame.headers.len(), headers.len());
	assert_eq!(frame.payload, payload);
	assert_eq!(&buf[..], b"next", "Should advance past exactly one frame");
	Ok(())
}

#[test]
fn test_event_stream_partial_frame_returns_none() -> Result<()> {
	// -- Setup & Fixtures
	let frame = build_frame(&[(":event-type", "chunk")], b"{}");
	let partial = frame.get(..frame.len() - 1).ok_or("frame too short")?;
	let mut buf = BytesMut::from(partial);

	// -- Exec
	let decoded = try_parse_frame(&mut buf)?;

	// -- Check
	assert!(decoded.is_none());
	assert_eq!(buf.len(), partial.len(), "Should not consume a partial frame");
	Ok(())
}

#[test]
fn test_event_stream_crc_mismatch_is_an_error() -> Result<()> {
	// -- Setup & Fixtures
	let mut frame = build_frame(&[(":event-type", "chunk")], b"{}");
	let last = frame.last_mut().ok_or("empty frame")?;
	*last ^= 0xFF;
	let mut buf = BytesMut::from(&frame[..]);

	// -- Exec
	let err = try_parse_frame(&mut buf).err().ok_or("Should fail on a bad CRC")?;

	// -- Check
	assert!(err.contains("message CRC mismatch"), "{err}");
	assert_eq!(buf.len(), frame.len(), "Should not advance on error");
	Ok(())
}

#[test]
fn test_event_stream_byte_at_a_time_decodes_each_frame_once() -> Result<()> {
	// -- Setup & Fixtures
	// One byte per read splits inside the 12-byte prelude, the headers, the payload and between frames.
	let first = build_frame(&[(":event-type", "chunk")], b"first");
	let second = build_frame(&[(":event-type", "chunk")], b"second");
	let bytes = [first, second].concat();
	let mut buf = BytesMut::new();
	let mut payloads = Vec::new();

	// -- Exec
	for byte in bytes {
		buf.extend_from_slice(&[byte]);
		while let Some(frame) = try_parse_frame(&mut buf)? {
			payloads.push(frame.payload);
		}
	}

	// -- Check
	assert_eq!(payloads, [&b"first"[..], &b"second"[..]]);
	assert!(buf.is_empty(), "Should consume both frames exactly");
	Ok(())
}
