//! SigV4 signing + credential resolution for Bedrock.
//!
//! Credentials come from `aws-config`'s default chain (env → profile → SSO → IMDS → AssumeRole) and
//! are cached per AWS profile until shortly before they expire; signing is per-request via
//! `aws-sigv4`. The profile is selected per client as `AuthData::Key("<profile>")` (see
//! [`profile_from_auth`]); `AuthData::None` follows `AWS_PROFILE`, else `default`.
//!
//! The cache mirrors the AWS SDK's identity cache: expire `REFRESH_BUFFER` early, fall back to
//! `DEFAULT_EXPIRATION` when no expiry is reported, jitter to avoid lockstep, and fail a fetch
//! that outlasts its retries (see [`load_timeout`]).
//!
//! Unlike the SDK, concurrent refreshes for the same profile are not deduplicated;
//! the lock is never held across a fetch, so one profile's slow fetch does not block another.
//! Without the cache, a long-lived process would keep signing with credentials that expired an hour after start-up
//! (`provide_credentials()` returns a frozen snapshot).

use super::shared::{override_endpoint_region, resolve_region};
use crate::Headers;
use crate::adapter::WebRequestData;
use crate::resolver::{self, AuthData, Endpoint};
use crate::{Error, ModelIden, Result};
use aws_config::SdkConfig;
use aws_config::retry::RetryConfig;
use aws_config::timeout::TimeoutConfig;
use aws_credential_types::Credentials;
use aws_credential_types::provider::error::CredentialsError;
use aws_credential_types::provider::{ProvideCredentials, SharedCredentialsProvider};
use aws_sigv4::http_request::{SignableBody, SignableRequest, SigningSettings, sign};
use aws_sigv4::sign::v4;
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, SystemTime};

/// Service name for SigV4 scope; matches the service expected by `bedrock-runtime`.
pub(super) const BEDROCK_SERVICE: &str = "bedrock";

/// `AuthData::MultiKeys` entry naming the AWS profile.
const PROFILE_AUTH_KEY: &str = "profile";

/// Treat credentials as expired this long before their real expiration.
/// Mirrors `DEFAULT_BUFFER_TIME` in the AWS SDK's identity cache.
const REFRESH_BUFFER: Duration = Duration::from_secs(10);

/// TTL when the provider reports no expiration (e.g. static env credentials).
/// Mirrors `DEFAULT_EXPIRATION` in the AWS SDK's identity cache.
const DEFAULT_EXPIRATION: Duration = Duration::from_secs(15 * 60);

/// Floor for the connect timeout in [`load_timeout`].
/// Mirrors `DEFAULT_CONNECT_TIMEOUT` in the AWS SDK's runtime defaults.
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_millis(3_100);

/// AWS profile selector: a named profile, or `None` for the ambient chain.
type ProfileKey = Option<String>;

/// Credentials cached per AWS profile, refreshed in place when they expire.
///
/// The cache is keyed by profile name alone, so every client that selects one profile also shares
/// its region (the profile's `region` setting, else `AWS_REGION`).
static CREDS_CACHE: LazyLock<Mutex<HashMap<ProfileKey, CachedCreds>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Credentials for one AWS profile: what to sign with, the region they are valid for, and the
/// provider + deadline that keep them fresh.
#[derive(Clone)]
pub(super) struct CachedCreds {
	pub(super) creds: Credentials,
	pub(super) region: String,
	/// Refreshes these credentials; cache plumbing, not for callers.
	provider: SharedCredentialsProvider,
	/// Longest a refresh may take; see [`load_timeout`].
	load_timeout: Duration,
	/// Expiration (or default TTL) plus jitter; cache bookkeeping only.
	deadline: SystemTime,
}

/// Returns `profile`'s credentials and region, refreshing them when they are close to expiring.
///
/// `profile` is an AWS named profile; `None` follows the ambient chain (`AWS_PROFILE`, else
/// `default`). A failed refresh keeps the previous entry, so the next call retries.
async fn get_credentials(model: &ModelIden, profile: Option<&str>) -> Result<CachedCreds> {
	let key = normalize_profile(profile);
	let now = SystemTime::now();

	// Fast path: a fresh entry is served without waiting for any fetch in flight.
	if let Some(cached) = cached_for(&key)
		&& !expired(cached.deadline, now)
	{
		return Ok(cached);
	}

	// Slow path, resolved outside the lock: reuse this profile's provider if one is cached, else
	// load its config. Re-fetching from that provider is what refreshes temporary credentials
	// (SSO, AssumeRole, `credential_process`, IMDS).
	let (provider, region, load_timeout) = match cached_for(&key) {
		Some(cached) => (cached.provider.clone(), cached.region.clone(), cached.load_timeout),
		None => load_aws_config(model, key.as_deref()).await?,
	};

	let creds = fetch_credentials(&provider, load_timeout)
		.await
		.map_err(|err| creds_err(model, key.as_deref(), &err))?;

	let cached = CachedCreds {
		deadline: deadline(creds.expiry(), now, jitter_fraction()),
		creds,
		region,
		provider,
		load_timeout,
	};
	store(key, cached.clone());

	Ok(cached)
}

/// Fetches credentials from `provider`, failing once `timeout` elapses. The chain's providers don't
/// all bound their own work (`credential_process` has no timeout, and its child process outlives
/// this one), and a fetch blocks a worker thread (see [`tokio_block_on`]).
///
/// There is no `fallback_on_interrupt` step: `SharedCredentialsProvider` doesn't forward it to the
/// provider it wraps, so it always returns `None`. The SDK's identity cache resolves through the
/// same wrapper, so it gets `None` too.
async fn fetch_credentials(
	provider: &SharedCredentialsProvider,
	timeout: Duration,
) -> std::result::Result<Credentials, CredentialsError> {
	tokio::time::timeout(timeout, provider.provide_credentials())
		.await
		.unwrap_or_else(|_elapsed| Err(CredentialsError::provider_timed_out(timeout)))
}

/// How long a credential fetch may take under `config`: room for every retry attempt plus the
/// backoff between them, so a timeout never cuts the providers' own retries short. Mirrors the AWS
/// SDK identity cache's private `pessimistic_load_timeout` (about 21.6s under default config).
///
/// `backoff + attempts × max(2 × connect, attempt_timeout)`, where `backoff` sums
/// `min(initial × 2^i, max_backoff)` over the retries and `connect` is floored at
/// `DEFAULT_CONNECT_TIMEOUT`; at least one attempt's worth.
fn load_timeout(config: &SdkConfig) -> Duration {
	let retry = config.retry_config().cloned().unwrap_or_else(RetryConfig::standard);
	let timeouts = config.timeout_config().cloned().unwrap_or_else(TimeoutConfig::disabled);

	let attempts = retry.max_attempts();
	let backoff: Duration = (0..attempts.saturating_sub(1))
		.map(|i| {
			retry
				.initial_backoff()
				.saturating_mul(2_u32.saturating_pow(i))
				.min(retry.max_backoff())
		})
		.fold(Duration::ZERO, Duration::saturating_add);

	let connect = timeouts
		.connect_timeout()
		.unwrap_or(DEFAULT_CONNECT_TIMEOUT)
		.max(DEFAULT_CONNECT_TIMEOUT);
	let attempt_timeout = timeouts.operation_attempt_timeout().unwrap_or(Duration::ZERO);
	let per_attempt = connect.saturating_mul(2).max(attempt_timeout);

	backoff.saturating_add(per_attempt.saturating_mul(attempts)).max(per_attempt)
}

/// The cached credentials for a profile, if any.
fn cached_for(key: &ProfileKey) -> Option<CachedCreds> {
	CREDS_CACHE.lock().unwrap_or_else(|err| err.into_inner()).get(key).cloned()
}

/// Caches a profile's credentials.
fn store(key: ProfileKey, cached: CachedCreds) {
	CREDS_CACHE.lock().unwrap_or_else(|err| err.into_inner()).insert(key, cached);
}

/// Normalizes a profile selector: blank means the ambient chain, like an empty `AWS_PROFILE`.
fn normalize_profile(profile: Option<&str>) -> ProfileKey {
	profile.map(str::trim).filter(|profile| !profile.is_empty()).map(str::to_owned)
}

/// Extracts the AWS profile a caller selected, from the auth data resolved into `ServiceTarget`:
///
/// - `AuthData::None` → ambient chain (`AWS_PROFILE`, else `default`)
/// - `AuthData::Key("dev")` → profile `dev`
/// - `AuthData::FromEnv("MY_PROFILE")` → the profile named by that environment variable
/// - `AuthData::MultiKeys({ "profile": "dev" })` → profile `dev`, and a missing `profile` entry is
///   an error, since `MultiKeys` is the explicit form
///
/// A blank value means "no profile", like an empty `AWS_PROFILE`. `RequestOverride` keeps the
/// ambient chain, since the client applies that override to the final request itself.
fn profile_from_auth(model: &ModelIden, auth: &AuthData) -> Result<ProfileKey> {
	let profile = match auth {
		AuthData::None | AuthData::RequestOverride { .. } => None,
		AuthData::MultiKeys(keys) => Some(
			keys.get(PROFILE_AUTH_KEY)
				.ok_or_else(|| {
					resolver_err(
						model,
						resolver::Error::Custom(format!("AuthData::MultiKeys requires a '{PROFILE_AUTH_KEY}' entry")),
					)
				})?
				.to_owned(),
		),
		// The single-valued forms (`Key`, `FromEnv`).
		single => Some(single.single_key_value().map_err(|err| resolver_err(model, err))?),
	};

	Ok(normalize_profile(profile.as_deref()))
}

/// Loads `aws-config`'s chain for `profile`, returning `(provider, region, load_timeout)`.
async fn load_aws_config(
	model: &ModelIden,
	profile: Option<&str>,
) -> Result<(SharedCredentialsProvider, String, Duration)> {
	use aws_config::BehaviorVersion;

	let mut loader = aws_config::defaults(BehaviorVersion::latest());
	if let Some(profile) = profile {
		loader = loader.profile_name(profile);
	}
	let config = loader.load().await;

	let (provider, region) = provider_and_region(model, &config)?;
	Ok((provider, region, load_timeout(&config)))
}

/// The credentials provider and region from a loaded AWS config, falling back to
/// [`resolve_region`] when the config names no region.
fn provider_and_region(model: &ModelIden, config: &SdkConfig) -> Result<(SharedCredentialsProvider, String)> {
	let region = config.region().map(|r| r.as_ref().to_string()).unwrap_or_else(resolve_region);

	let provider = config.credentials_provider().ok_or_else(|| {
		resolver_err(
			model,
			resolver::Error::CredentialsUnavailable {
				cause: "no AWS credentials provider is configured".to_string(),
				transient: false,
			},
		)
	})?;

	Ok((provider, region))
}

/// `true` once `now` is within `REFRESH_BUFFER` of the deadline.
/// Mirrors the AWS SDK's expiration check.
fn expired(deadline: SystemTime, now: SystemTime) -> bool {
	deadline.checked_sub(REFRESH_BUFFER).is_none_or(|refresh_at| now >= refresh_at)
}

/// Provider expiration, or a default TTL, plus jitter.
/// Mirrors how the AWS SDK stores `expiration + jitter`.
fn deadline(expiry: Option<SystemTime>, now: SystemTime, jitter_fraction: f64) -> SystemTime {
	let base = expiry.unwrap_or(now + DEFAULT_EXPIRATION);
	base + REFRESH_BUFFER.mul_f64(jitter_fraction)
}

/// A random fraction in `[0.0, 0.5)`, the range the AWS SDK multiplies into its buffer.
fn jitter_fraction() -> f64 {
	// `RandomState` is seeded from OS entropy, so no `rand` dependency is needed.
	let mut hasher = RandomState::new().build_hasher();
	hasher.write_u64(0);
	// Top 53 bits give a uniform value in [0, 1).
	((hasher.finish() >> 11) as f64 / (1_u64 << 53) as f64) * 0.5
}

/// Resolves the AWS profile `auth` selects and its credentials, refreshing them if needed. Blocks
/// on the credential chain (see [`tokio_block_on`]).
pub(super) fn resolve_credentials(model: &ModelIden, auth: &AuthData) -> Result<CachedCreds> {
	let profile = profile_from_auth(model, auth)?;
	tokio_block_on(get_credentials(model, profile.as_deref()))
}

/// Builds a SigV4-signed JSON request for `region`. The default `endpoint` is first aligned with
/// `region` (a user-supplied one is left alone), then `build` returns the URL and payload for it,
/// and the payload is signed as reqwest's `.json()` will serialize it.
pub(super) fn signed_json_request(
	model: &ModelIden,
	creds: &Credentials,
	region: &str,
	endpoint: Endpoint,
	build: impl FnOnce(Endpoint) -> Result<(String, serde_json::Value)>,
) -> Result<WebRequestData> {
	let endpoint = override_endpoint_region(endpoint, region);
	let (url, payload) = build(endpoint)?;

	let body_bytes = serde_json::to_vec(&payload)?;
	let headers = sign_request(model, creds, region, &url, &body_bytes)?;

	Ok(WebRequestData { url, headers, payload })
}

/// Sign a POST request (url + JSON body) for Bedrock Runtime and return the resulting
/// headers ready to be merged into [`Headers`]. The body is passed by reference so we don't
/// double-copy.
fn sign_request(model: &ModelIden, creds: &Credentials, region: &str, url: &str, body: &[u8]) -> Result<Headers> {
	let identity = creds.clone().into();

	let signing_params = v4::SigningParams::builder()
		.identity(&identity)
		.region(region)
		.name(BEDROCK_SERVICE)
		.time(SystemTime::now())
		.settings(SigningSettings::default())
		.build()
		.map_err(|err| sign_err(model, format!("signing params: {err}")))?
		.into();

	// Minimum headers SigV4 needs to hash: Host + Content-Type. We pass the full body as a
	// `SignableBody::Bytes` so the signer computes x-amz-content-sha256 for us.
	let host = url_host(url).ok_or_else(|| endpoint_err(model, url, "no host"))?;

	// The sig headers to include at signing time. We pass the ones we intend to send.
	let signing_headers: Vec<(&str, &str)> = vec![("host", host), ("content-type", "application/json")];

	let signable = SignableRequest::new("POST", url, signing_headers.into_iter(), SignableBody::Bytes(body))
		.map_err(|err| endpoint_err(model, url, err))?;

	let (signing_instructions, _sig) = sign(signable, &signing_params)
		.map_err(|err| sign_err(model, err))?
		.into_parts();

	// SigningInstructions carries headers (and possibly query params) to attach to the
	// outgoing request.
	let mut genai_headers_vec: Vec<(String, String)> =
		vec![("content-type".to_string(), "application/json".to_string())];
	for (name, value) in signing_instructions.headers() {
		genai_headers_vec.push((name.to_string(), value.to_string()));
	}

	Ok(Headers::from(genai_headers_vec))
}

// region:    --- Errors

fn resolver_err(model: &ModelIden, resolver_error: resolver::Error) -> Error {
	Error::Resolver {
		model_iden: model.clone(),
		resolver_error,
	}
}

/// Credential-fetch failure, naming the profile when the caller selected one. Only a provider
/// timeout is transient: `ProviderError` also covers expired SSO tokens, denied AssumeRole calls,
/// and failing `credential_process` commands, which retrying won't fix.
fn creds_err(model: &ModelIden, profile: Option<&str>, err: &CredentialsError) -> Error {
	let for_profile = profile.map(|profile| format!(" for profile '{profile}'")).unwrap_or_default();
	let transient = matches!(err, CredentialsError::ProviderTimedOut(_));
	resolver_err(
		model,
		resolver::Error::CredentialsUnavailable {
			cause: format!("AWS credential resolution failed{for_profile}: {}", error_chain(err)),
			transient,
		},
	)
}

/// `err` followed by its sources. `CredentialsError`'s own message omits the underlying reason
/// (e.g. "an error occurred while loading credentials"), which lives in the source chain. Errors
/// that also print their source in their own message repeat it; harmless in a diagnostic string.
fn error_chain(err: &dyn std::error::Error) -> String {
	let mut message = err.to_string();
	let mut source = err.source();
	while let Some(err) = source {
		message.push_str(": ");
		message.push_str(&err.to_string());
		source = err.source();
	}
	message
}

/// The endpoint URL can't be signed. It comes from `ProviderConfig` or a `ServiceTargetResolver`,
/// so this is a configuration error.
fn endpoint_err(model: &ModelIden, url: &str, detail: impl std::fmt::Display) -> Error {
	resolver_err(
		model,
		resolver::Error::Custom(format!("invalid Bedrock endpoint URL '{url}': {detail}")),
	)
}

/// Signing failed on valid inputs, which only a bug reaches.
fn sign_err(model: &ModelIden, detail: impl std::fmt::Display) -> Error {
	Error::Internal(format!("Bedrock SigV4 signing failed for model '{model}': {detail}"))
}

// endregion: --- Errors

/// Run a future to completion on the current Tokio runtime; the adapter trait is sync, so this
/// blocks the calling worker thread. Panics on a `current_thread` runtime (`block_in_place`).
fn tokio_block_on<F: std::future::Future>(fut: F) -> F::Output {
	tokio::task::block_in_place(|| tokio::runtime::Handle::current().block_on(fut))
}

fn url_host(url: &str) -> Option<&str> {
	// Minimal host extraction: strip scheme, take up to first '/' or ':' or end.
	let without_scheme = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
	let end = without_scheme.find(['/', ':', '?']).unwrap_or(without_scheme.len());
	let host = &without_scheme[..end];
	if host.is_empty() { None } else { Some(host) }
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::adapter::AdapterKind;
	use aws_credential_types::provider;
	use std::sync::Arc;
	use std::sync::atomic::{AtomicUsize, Ordering};
	use tokio::sync::Notify;

	fn model() -> ModelIden {
		ModelIden::new(AdapterKind::BedrockSigv4, "amazon.nova-pro-v1:0")
	}

	fn epoch_secs(secs: u64) -> SystemTime {
		SystemTime::UNIX_EPOCH + Duration::from_secs(secs)
	}

	#[test]
	fn extracts_host_from_url() {
		assert_eq!(
			url_host("https://bedrock-runtime.us-east-1.amazonaws.com/model/foo/converse"),
			Some("bedrock-runtime.us-east-1.amazonaws.com")
		);
		assert_eq!(
			url_host("https://bedrock-runtime.us-east-1.amazonaws.com"),
			Some("bedrock-runtime.us-east-1.amazonaws.com")
		);
		assert_eq!(url_host("http://localhost:4566/model/x/converse"), Some("localhost"));
	}

	#[test]
	fn expired_only_within_the_buffer() {
		let now = epoch_secs(1_000);

		// Still outside the buffer: reuse the cached credentials.
		assert!(!expired(epoch_secs(1_060), now));
		// Inside the buffer: refresh before they actually expire.
		assert!(expired(epoch_secs(1_010), now));
		// Exactly at the buffer boundary.
		assert!(expired(epoch_secs(1_000), now));
		// Already past the real expiration.
		assert!(expired(epoch_secs(999), now));
	}

	#[test]
	fn deadline_uses_default_expiration_when_provider_reports_none() {
		let now = epoch_secs(1_000);
		// Static env credentials have no expiry, so they still get a TTL.
		assert_eq!(deadline(None, now, 0.0), now + DEFAULT_EXPIRATION);
	}

	#[test]
	fn deadline_uses_provider_expiration_when_present() {
		let now = epoch_secs(1_000);
		let expiry = epoch_secs(4_600);
		assert_eq!(deadline(Some(expiry), now, 0.0), expiry);
	}

	#[test]
	fn deadline_jitter_never_exceeds_half_the_buffer() {
		let now = epoch_secs(1_000);
		let expiry = epoch_secs(4_600);
		let upper = expiry + REFRESH_BUFFER.div_f64(2.0);

		for _ in 0..1_000 {
			let with_jitter = deadline(Some(expiry), now, jitter_fraction());
			assert!(with_jitter >= expiry, "jitter must not shorten the deadline");
			assert!(with_jitter < upper, "jitter must stay below half the buffer");
		}
	}

	#[test]
	fn jitter_fraction_is_in_the_aws_sdk_range() {
		for _ in 0..1_000 {
			let fraction = jitter_fraction();
			assert!(
				(0.0..0.5).contains(&fraction),
				"jitter fraction out of range: {fraction}"
			);
		}
	}

	#[test]
	fn blank_profile_selects_the_ambient_chain() {
		assert_eq!(normalize_profile(None), None);
		// An empty `AWS_PROFILE` is ignored by the AWS CLI and aws-config, so a blank value here
		// must not become a profile named "".
		assert_eq!(normalize_profile(Some("")), None);
		assert_eq!(normalize_profile(Some("   ")), None);
		assert_eq!(normalize_profile(Some(" dev ")), Some("dev".to_string()));
	}

	#[test]
	fn profile_comes_from_the_auth_data() {
		assert_eq!(profile_from_auth(&model(), &AuthData::None).unwrap(), None);
		assert_eq!(
			profile_from_auth(&model(), &AuthData::Key("dev".to_string())).unwrap(),
			Some("dev".to_string())
		);
		assert_eq!(
			profile_from_auth(&model(), &AuthData::Key(" ".to_string())).unwrap(),
			None
		);
		assert_eq!(
			profile_from_auth(
				&model(),
				&AuthData::from_multi(HashMap::from([(PROFILE_AUTH_KEY.to_string(), "prod".to_string())]))
			)
			.unwrap(),
			Some("prod".to_string())
		);
	}

	#[test]
	fn request_override_keeps_the_ambient_chain() {
		// The client applies `RequestOverride` to the final request, so it selects no profile here.
		let auth = AuthData::RequestOverride {
			url: String::new(),
			headers: Headers::default(),
		};
		assert_eq!(profile_from_auth(&model(), &auth).unwrap(), None);
	}

	#[test]
	fn env_auth_reads_the_profile_from_the_named_variable() {
		// `PATH` is set in every environment, so this covers the env-name path without mutating the
		// process environment (which the crate's `unsafe_code = "forbid"` lint rules out).
		let value = std::env::var("PATH").expect("PATH must be set");

		let profile = profile_from_auth(&model(), &AuthData::from_env("PATH")).expect("PATH is set");

		let expected = value.trim();
		let expected = (!expected.is_empty()).then(|| expected.to_owned());
		assert_eq!(profile, expected);
	}

	// region:    --- Errors

	/// The resolver error inside `err`, failing the test for any other `Error`.
	fn resolver_error(err: Error) -> resolver::Error {
		match err {
			Error::Resolver { resolver_error, .. } => resolver_error,
			other => panic!("expected Error::Resolver, got {other:?}"),
		}
	}

	/// The `(cause, transient)` of a `CredentialsUnavailable` error.
	fn unavailable(err: Error) -> (String, bool) {
		match resolver_error(err) {
			resolver::Error::CredentialsUnavailable { cause, transient } => (cause, transient),
			other => panic!("expected CredentialsUnavailable, got {other:?}"),
		}
	}

	#[test]
	fn multi_keys_without_a_profile_is_a_resolver_error() {
		let auth = AuthData::from_multi(HashMap::new());
		let err = profile_from_auth(&model(), &auth).expect_err("a profile key is required");
		assert!(
			matches!(resolver_error(err), resolver::Error::Custom(msg) if msg.contains(PROFILE_AUTH_KEY)),
			"the error must name the missing key"
		);
	}

	#[test]
	fn env_auth_for_a_missing_variable_keeps_the_resolver_error() {
		let auth = AuthData::from_env("GENAI_TEST_NO_SUCH_PROFILE_ENV");
		let err = profile_from_auth(&model(), &auth).expect_err("the variable is unset");
		assert!(
			matches!(
				resolver_error(err),
				resolver::Error::ApiKeyEnvNotFound { env_name } if env_name == "GENAI_TEST_NO_SUCH_PROFILE_ENV"
			),
			"the env lookup error must pass through"
		);
	}

	#[test]
	fn credential_errors_name_the_profile() {
		let (cause, _) = unavailable(creds_err(
			&model(),
			Some("dev"),
			&CredentialsError::provider_error("boom"),
		));
		assert!(cause.contains("profile 'dev'"), "{cause}");
		assert!(cause.contains("boom"), "the source must be kept: {cause}");

		// Nothing to name when the ambient chain was used.
		let (cause, _) = unavailable(creds_err(&model(), None, &CredentialsError::provider_error("boom")));
		assert!(!cause.contains("profile"), "{cause}");
	}

	/// Fails every fetch with the error `make` builds.
	#[derive(Debug)]
	struct FailingProvider {
		make: fn() -> CredentialsError,
	}

	impl ProvideCredentials for FailingProvider {
		fn provide_credentials<'a>(&'a self) -> provider::future::ProvideCredentials<'a>
		where
			Self: 'a,
		{
			provider::future::ProvideCredentials::ready(Err((self.make)()))
		}
	}

	/// Refreshes an expired entry for `profile` whose provider fails with `make`, returning the
	/// `(cause, transient)` of the error.
	async fn failed_refresh(profile: &'static str, make: fn() -> CredentialsError) -> (String, bool) {
		let key = seed_entry(
			Some(profile),
			"AKIASTALE",
			"eu-west-1",
			SharedCredentialsProvider::new(FailingProvider { make }),
		);
		expire(&key);

		let Err(err) = get_credentials(&model(), Some(profile)).await else {
			panic!("the provider fails");
		};

		let kept = cached_for(&key).expect("a failed refresh keeps the entry");
		assert_eq!(kept.creds.access_key_id(), "AKIASTALE");

		unavailable(err)
	}

	#[tokio::test]
	async fn a_provider_error_is_not_transient() {
		let (cause, transient) = failed_refresh("test-provider-error", || {
			CredentialsError::provider_error("the SSO session has expired")
		})
		.await;

		assert!(!transient, "a provider error may need a human to fix");
		assert!(cause.contains("profile 'test-provider-error'"), "{cause}");
		assert!(cause.contains("the SSO session has expired"), "{cause}");
	}

	#[test]
	fn a_config_without_a_provider_is_unavailable() {
		let err = provider_and_region(&model(), &SdkConfig::builder().build()).expect_err("no provider");
		let (_, transient) = unavailable(err);
		assert!(!transient);
	}

	fn sign_url(url: &str) -> Result<Headers> {
		let creds = Credentials::new("AKIATEST", "secret", None, None, "genai-test");
		sign_request(&model(), &creds, "us-east-1", url, b"{}")
	}

	#[test]
	fn a_url_without_a_host_is_an_endpoint_error() {
		let err = sign_url("https:///model/x/converse").expect_err("no host");
		assert!(matches!(resolver_error(err), resolver::Error::Custom(msg)
				if msg.contains("invalid Bedrock endpoint URL") && msg.ends_with(": no host")),);
	}

	#[test]
	fn an_unparseable_url_is_an_endpoint_error() {
		// `url_host` accepts "bad host", so this reaches `SignableRequest::new`.
		let err = sign_url("https://bad host/model/x/converse").expect_err("unparseable");
		assert!(matches!(resolver_error(err), resolver::Error::Custom(msg)
				if msg.contains("invalid Bedrock endpoint URL") && !msg.ends_with(": no host")),);
	}

	// endregion: --- Errors

	// region:    --- Load timeout

	fn config(retry: RetryConfig, timeouts: TimeoutConfig) -> SdkConfig {
		SdkConfig::builder().retry_config(retry).timeout_config(timeouts).build()
	}

	/// Cases mirror the AWS SDK's own `pessimistic_load_timeout` tests.
	#[test]
	fn load_timeout_matches_the_sdk_default() {
		// Backoff 1s + 2s, plus 3 attempts × 2 × 3.1s.
		let expected = Duration::from_millis(21_600);
		assert_eq!(load_timeout(&SdkConfig::builder().build()), expected);
		assert_eq!(
			load_timeout(&config(
				RetryConfig::standard(),
				TimeoutConfig::builder().connect_timeout(DEFAULT_CONNECT_TIMEOUT).build()
			)),
			expected
		);
	}

	#[test]
	fn load_timeout_grows_with_retry_attempts() {
		// Backoff 1 + 2 + 4 + 8s, plus 5 attempts × 6.2s.
		let retry = RetryConfig::standard().with_max_attempts(5);
		assert_eq!(
			load_timeout(&config(retry, TimeoutConfig::disabled())),
			Duration::from_secs(46)
		);
	}

	#[test]
	fn load_timeout_allows_at_least_one_attempt() {
		let retry = RetryConfig::standard().with_max_attempts(0);
		assert_eq!(
			load_timeout(&config(retry, TimeoutConfig::disabled())),
			Duration::from_millis(6_200)
		);
	}

	#[test]
	fn load_timeout_floors_a_low_connect_timeout() {
		let timeouts = TimeoutConfig::builder().connect_timeout(Duration::from_millis(100)).build();
		assert_eq!(
			load_timeout(&config(RetryConfig::standard(), timeouts)),
			Duration::from_millis(21_600)
		);
	}

	#[test]
	fn load_timeout_honors_a_longer_attempt_timeout() {
		// Backoff 3s, plus 3 attempts × 10s.
		let timeouts = TimeoutConfig::builder()
			.operation_attempt_timeout(Duration::from_secs(10))
			.build();
		assert_eq!(
			load_timeout(&config(RetryConfig::standard(), timeouts)),
			Duration::from_secs(33)
		);
	}

	// endregion: --- Load timeout

	// region:    --- Cache behavior

	/// Hands out fixed credentials and counts how often it was asked, so a test can tell a cached
	/// credential from a freshly fetched one.
	#[derive(Debug)]
	struct CountingProvider {
		access_key: &'static str,
		calls: Arc<AtomicUsize>,
	}

	impl ProvideCredentials for CountingProvider {
		fn provide_credentials<'a>(&'a self) -> provider::future::ProvideCredentials<'a>
		where
			Self: 'a,
		{
			self.calls.fetch_add(1, Ordering::SeqCst);
			let creds = Credentials::new(self.access_key, "secret", None, None, "genai-test");
			provider::future::ProvideCredentials::ready(Ok(creds))
		}
	}

	/// Inserts a fresh cache entry, so cache behavior is testable without touching AWS.
	fn seed(
		profile: Option<&str>,
		access_key: &'static str,
		region: &'static str,
		calls: &Arc<AtomicUsize>,
	) -> ProfileKey {
		let provider = SharedCredentialsProvider::new(CountingProvider {
			access_key,
			calls: calls.clone(),
		});

		seed_entry(profile, access_key, region, provider)
	}

	/// Inserts a fresh cache entry backed by `provider`.
	fn seed_entry(
		profile: Option<&str>,
		access_key: &'static str,
		region: &'static str,
		provider: SharedCredentialsProvider,
	) -> ProfileKey {
		let key = normalize_profile(profile);
		store(
			key.clone(),
			CachedCreds {
				creds: Credentials::new(access_key, "secret", None, None, "genai-test"),
				region: region.to_string(),
				provider,
				load_timeout: load_timeout(&SdkConfig::builder().build()),
				deadline: deadline(None, SystemTime::now(), 0.0),
			},
		);

		key
	}

	/// Expires an entry, instead of waiting out its TTL.
	fn expire(key: &ProfileKey) {
		let mut cached = cached_for(key).expect("the entry was just seeded");
		cached.deadline = SystemTime::UNIX_EPOCH;
		store(key.clone(), cached);
	}

	#[tokio::test]
	async fn fresh_credentials_are_served_from_the_cache() {
		let calls = Arc::new(AtomicUsize::new(0));
		seed(Some("test-fresh"), "AKIACACHED", "eu-west-1", &calls);

		let cached = get_credentials(&model(), Some("test-fresh")).await.expect("cached credentials");

		assert_eq!(cached.creds.access_key_id(), "AKIACACHED");
		assert_eq!(cached.region, "eu-west-1");
		assert_eq!(calls.load(Ordering::SeqCst), 0, "a fresh entry must not re-fetch");
	}

	#[tokio::test]
	async fn expired_credentials_are_refreshed_in_place() {
		let calls = Arc::new(AtomicUsize::new(0));
		let key = seed(Some("test-refresh"), "AKIAOLD", "eu-west-1", &calls);
		expire(&key);

		let refreshed = get_credentials(&model(), Some("test-refresh"))
			.await
			.expect("refreshed credentials");

		assert_eq!(calls.load(Ordering::SeqCst), 1, "an expired entry must re-fetch");
		assert_eq!(
			refreshed.creds.access_key_id(),
			"AKIAOLD",
			"the cached provider is reused"
		);
		assert_eq!(refreshed.region, "eu-west-1", "the profile's region survives a refresh");
	}

	#[tokio::test]
	async fn each_profile_keeps_its_own_credentials() {
		let calls = Arc::new(AtomicUsize::new(0));
		seed(Some("test-dev"), "AKIADEV", "eu-west-1", &calls);
		seed(Some("test-prod"), "AKIAPROD", "us-east-1", &calls);

		let dev = get_credentials(&model(), Some("test-dev")).await.expect("dev credentials");
		let prod = get_credentials(&model(), Some("test-prod")).await.expect("prod credentials");

		assert_eq!(dev.creds.access_key_id(), "AKIADEV");
		assert_eq!(prod.creds.access_key_id(), "AKIAPROD");
		assert_ne!(dev.region, prod.region, "profiles must not share a region");
		assert_eq!(calls.load(Ordering::SeqCst), 0, "seeded entries need no fetch");
	}

	/// Parks inside `provide_credentials` until released, to hold one fetch in flight.
	#[derive(Debug)]
	struct BlockingProvider {
		entered: Arc<Notify>,
		release: Arc<Notify>,
	}

	impl ProvideCredentials for BlockingProvider {
		fn provide_credentials<'a>(&'a self) -> provider::future::ProvideCredentials<'a>
		where
			Self: 'a,
		{
			let entered = self.entered.clone();
			let release = self.release.clone();

			provider::future::ProvideCredentials::new(async move {
				entered.notify_one();
				release.notified().await;
				Ok(Credentials::new("AKIASLOW", "secret", None, None, "genai-test"))
			})
		}
	}

	/// The lock is never held across a fetch, so a fetch in flight must not stall another profile.
	#[tokio::test]
	async fn a_slow_fetch_does_not_block_another_profile() {
		let entered = Arc::new(Notify::new());
		let release = Arc::new(Notify::new());

		let slow_key = seed_entry(
			Some("test-slow"),
			"AKIASLOW",
			"eu-west-1",
			SharedCredentialsProvider::new(BlockingProvider {
				entered: entered.clone(),
				release: release.clone(),
			}),
		);
		expire(&slow_key);

		let calls = Arc::new(AtomicUsize::new(0));
		seed(Some("test-other"), "AKIAFAST", "us-east-1", &calls);

		let slow = tokio::spawn(async move { get_credentials(&model(), Some("test-slow")).await });
		entered.notified().await;

		let other = tokio::time::timeout(Duration::from_secs(5), get_credentials(&model(), Some("test-other")))
			.await
			.expect("another profile must resolve while a fetch is in flight")
			.expect("the cached credentials should be usable");
		assert_eq!(other.creds.access_key_id(), "AKIAFAST");

		release.notify_one();
		slow.await.expect("task should not panic").expect("slow profile should resolve");
	}

	/// Never finishes a fetch, standing in for a hung `credential_process` or STS call.
	#[derive(Debug)]
	struct HangingProvider;

	impl ProvideCredentials for HangingProvider {
		fn provide_credentials<'a>(&'a self) -> provider::future::ProvideCredentials<'a>
		where
			Self: 'a,
		{
			provider::future::ProvideCredentials::new(std::future::pending())
		}
	}

	/// The paused clock auto-advances past the load timeout, so this runs instantly.
	#[tokio::test(start_paused = true)]
	async fn a_hung_fetch_times_out() {
		let key = seed_entry(
			Some("test-hung"),
			"AKIASTALE",
			"eu-west-1",
			SharedCredentialsProvider::new(HangingProvider),
		);
		// A budget unlike the default, to show the entry's own timeout is the one applied.
		let mut cached = cached_for(&key).expect("the entry was just seeded");
		cached.load_timeout = Duration::from_secs(1);
		store(key.clone(), cached);
		expire(&key);
		let started = tokio::time::Instant::now();

		let Err(err) = get_credentials(&model(), Some("test-hung")).await else {
			panic!("a hung fetch must fail");
		};
		let (cause, transient) = unavailable(err);
		assert!(transient, "a timeout may succeed on retry");
		assert!(cause.contains("timed out"), "{cause}");
		assert!(cause.contains("profile 'test-hung'"), "{cause}");

		let kept = cached_for(&key).expect("a failed refresh keeps the entry");
		assert_eq!(kept.creds.access_key_id(), "AKIASTALE");

		let elapsed = started.elapsed();
		assert!(
			(Duration::from_secs(1)..Duration::from_secs(2)).contains(&elapsed),
			"the entry's own timeout applies: {elapsed:?}"
		);
	}

	// endregion: --- Cache behavior
}
