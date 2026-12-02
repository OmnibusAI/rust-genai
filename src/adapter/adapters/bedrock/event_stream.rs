//! AWS event-stream (`application/vnd.amazon.eventstream`) frame decoder, shared by Bedrock's
//! streaming APIs. Each message has:
//!
//!   [0..4)   total_len (big-endian u32)
//!   [4..8)   headers_len (big-endian u32)
//!   [8..12)  prelude_crc (CRC32 of bytes 0..8)
//!   [12..12+headers_len)  headers
//!   [12+headers_len..total_len-4)  payload
//!   [total_len-4..total_len)  message_crc (CRC32 of bytes 0..total_len-4)
//!
//! Headers are a series of { name_len u8, name utf8, value_type u8, value_len u16, value bytes }.
//!
//! See: https://docs.aws.amazon.com/transcribe/latest/dg/event-stream.html

use bytes::{Buf, BytesMut};
use std::collections::HashMap;

/// Pulls one complete frame off the front of `buf`, or returns `None` if `buf` doesn't yet hold
/// one. On error the buffer is not advanced.
pub(super) fn try_parse_frame(buf: &mut BytesMut) -> Result<Option<DecodedFrame>, String> {
	// -- Check prelude buffer length
	if buf.len() < 12 {
		return Ok(None);
	}

	// -- Parse frame lengths
	let total_len = u32::from_be_bytes(
		buf.get(0..4)
			.and_then(|s| <[u8; 4]>::try_from(s).ok())
			.ok_or_else(|| "failed to read frame total_len".to_string())?,
	) as usize;

	let headers_len = u32::from_be_bytes(
		buf.get(4..8)
			.and_then(|s| <[u8; 4]>::try_from(s).ok())
			.ok_or_else(|| "failed to read frame headers_len".to_string())?,
	) as usize;

	// -- Validate lengths and buffer bounds
	if !(16..=16 * 1024 * 1024).contains(&total_len) {
		return Err(format!("invalid event-stream total_len: {total_len}"));
	}

	if headers_len > total_len.saturating_sub(16) {
		return Err(format!(
			"invalid event-stream headers_len: {headers_len} exceeds maximum allowed for total_len {total_len}"
		));
	}

	if buf.len() < total_len {
		return Ok(None);
	}

	// -- Validate prelude CRC
	let prelude_crc = u32::from_be_bytes(
		buf.get(8..12)
			.and_then(|s| <[u8; 4]>::try_from(s).ok())
			.ok_or_else(|| "failed to read prelude CRC".to_string())?,
	);

	let prelude_slice = buf
		.get(0..8)
		.ok_or_else(|| "failed to read prelude slice for CRC".to_string())?;
	let prelude_actual = crc32(prelude_slice);
	if prelude_crc != prelude_actual {
		return Err(format!("prelude CRC mismatch: {prelude_crc} != {prelude_actual}"));
	}

	// -- Validate message CRC
	let msg_crc_start = total_len.saturating_sub(4);
	let msg_crc = u32::from_be_bytes(
		buf.get(msg_crc_start..total_len)
			.and_then(|s| <[u8; 4]>::try_from(s).ok())
			.ok_or_else(|| "failed to read message CRC".to_string())?,
	);
	let msg_slice = buf
		.get(0..msg_crc_start)
		.ok_or_else(|| "failed to read message slice for CRC".to_string())?;
	let msg_actual = crc32(msg_slice);
	if msg_crc != msg_actual {
		return Err(format!("message CRC mismatch: {msg_crc} != {msg_actual}"));
	}

	// -- Extract headers and payload
	let headers_start = 12;
	let headers_end = headers_start + headers_len;
	let payload_end = total_len - 4;

	let headers_slice = buf
		.get(headers_start..headers_end)
		.ok_or_else(|| "failed to slice frame headers".to_string())?;
	let payload_slice = buf
		.get(headers_end..payload_end)
		.ok_or_else(|| "failed to slice frame payload".to_string())?;

	let headers = parse_headers(headers_slice).map_err(|e| format!("header parse: {e}"))?;
	let payload = payload_slice.to_vec();

	// -- Advance buffer past frame
	buf.advance(total_len);

	Ok(Some(DecodedFrame { headers, payload }))
}

/// One decoded frame: its string headers (`:event-type`, `:message-type`, ...) and raw payload.
pub(super) struct DecodedFrame {
	pub(super) headers: HashMap<String, String>,
	pub(super) payload: Vec<u8>,
}

/// CRC32 (IEEE 802.3, poly 0xEDB88320) used by AWS event-stream framing.
///
/// Hand-rolled to avoid pulling in `crc32fast` for the `bedrock-api` feature. Table is computed
/// once at first use. This runs on small byte ranges (prelude: 8 bytes; message: up to the
/// frame size), so the per-byte loop is fine.
pub(super) fn crc32(bytes: &[u8]) -> u32 {
	use std::sync::OnceLock;
	static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
	let table = TABLE.get_or_init(|| {
		let mut t = [0u32; 256];
		for (i, slot) in t.iter_mut().enumerate() {
			let mut c = i as u32;
			for _ in 0..8 {
				c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
			}
			*slot = c;
		}
		t
	});
	let mut c: u32 = 0xFFFF_FFFF;
	for &b in bytes {
		let idx = ((c ^ b as u32) & 0xFF) as usize;
		let entry = table.get(idx).copied().unwrap_or_default();
		c = entry ^ (c >> 8);
	}
	c ^ 0xFFFF_FFFF
}

/// Parses string headers, stopping at the first non-string one (Bedrock sends only strings).
fn parse_headers(mut raw: &[u8]) -> Result<HashMap<String, String>, String> {
	let mut out = HashMap::new();
	while !raw.is_empty() {
		if raw.is_empty() {
			break;
		}

		// -- Parse header name
		let name_len = *raw.first().ok_or("header name length missing")? as usize;
		let after_name_len = raw.get(1..).ok_or("header name truncated")?;
		raw = after_name_len;
		if raw.len() < name_len + 1 {
			return Err("header name truncated".into());
		}
		let name_slice = raw.get(..name_len).ok_or("header name slice truncated")?;
		let name = std::str::from_utf8(name_slice)
			.map_err(|e| format!("header name utf8: {e}"))?
			.to_string();
		let after_name = raw.get(name_len..).ok_or("header value missing")?;
		raw = after_name;

		// -- Parse header value type
		let value_type = *raw.first().ok_or("header value type missing")?;
		let after_type = raw.get(1..).ok_or("header value payload missing")?;
		raw = after_type;

		// -- Parse header value
		// type 7 = string (value_len u16 + bytes). Others we skip.
		if value_type == 7 {
			if raw.len() < 2 {
				return Err("header value length truncated".into());
			}
			let value_len_bytes = raw
				.get(0..2)
				.and_then(|s| <[u8; 2]>::try_from(s).ok())
				.ok_or("header value length truncated")?;
			let value_len = u16::from_be_bytes(value_len_bytes) as usize;
			let after_val_len = raw.get(2..).ok_or("header value truncated")?;
			raw = after_val_len;
			if raw.len() < value_len {
				return Err("header value truncated".into());
			}
			let value_slice = raw.get(..value_len).ok_or("header value slice truncated")?;
			let value = std::str::from_utf8(value_slice)
				.map_err(|e| format!("header value utf8: {e}"))?
				.to_string();
			let after_val = raw.get(value_len..).ok_or("header payload advance failed")?;
			raw = after_val;
			out.insert(name, value);
		} else {
			// For simplicity, skip non-string headers by consuming the rest (not strictly correct
			// but Bedrock only emits string headers for the fields we care about).
			break;
		}
	}
	Ok(out)
}

// region:    --- Test Support

/// Builds an event-stream frame with string headers, for decoder tests across `bedrock/`.
#[cfg(test)]
pub(super) fn build_frame(headers: &[(&str, &str)], payload: &[u8]) -> Vec<u8> {
	let mut header_bytes = Vec::new();
	for (name, value) in headers {
		header_bytes.push(name.len() as u8);
		header_bytes.extend_from_slice(name.as_bytes());
		header_bytes.push(7);
		header_bytes.extend_from_slice(&(value.len() as u16).to_be_bytes());
		header_bytes.extend_from_slice(value.as_bytes());
	}

	let headers_len = header_bytes.len() as u32;
	let total_len = 12 + headers_len + payload.len() as u32 + 4;

	let mut frame = Vec::new();
	frame.extend_from_slice(&total_len.to_be_bytes());
	frame.extend_from_slice(&headers_len.to_be_bytes());
	let prelude_crc = crc32(&frame);
	frame.extend_from_slice(&prelude_crc.to_be_bytes());
	frame.extend_from_slice(&header_bytes);
	frame.extend_from_slice(payload);
	let msg_crc = crc32(&frame);
	frame.extend_from_slice(&msg_crc.to_be_bytes());
	frame
}

// endregion: --- Test Support

// region:    --- Tests

#[cfg(test)]
#[path = "event_stream_tests.rs"]
mod tests;

// endregion: --- Tests
