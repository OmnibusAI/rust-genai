/// Generates the 1:1 string-mapping methods (`as_str`, `as_lower_str`,
/// `from_lower_str`) and the variant list (`all`) from a single canonical
/// table of `Variant => "Name", "lower", AdapterType`.
///
/// Each row may carry outer attributes (e.g. `#[cfg(feature = "...")]`), which
/// are emitted on every item generated for that row.
///
/// This keeps them impossible to desync (the same `"lower"` literal drives
/// both `as_lower_str` and `from_lower_str`, and the same variant drives
/// `all`), and reduces adding a new adapter to a single line in the table
/// below.
///
/// NOTE: `Custom(_)` and the `genai_` parsing are handled inside the macro since
///       they are constant across all variants.
macro_rules! adapter_kind_str_maps {
	(
		$(
			$(#[$meta:meta])*
			$variant:ident => $name:literal , $lower:literal , $adapter:ty
		);* $(;)?
	) => {
		impl AdapterKind {
			/// Serialize to a static str
			/// NOTE: Must match case of variant (genai)
			pub fn as_str(&self) -> &'static str {
				match self {
					$( $(#[$meta])* AdapterKind::$variant => $name, )*
					AdapterKind::Custom(_) => "Custom",
				}
			}

			/// Serialize to a lowercase static str
			pub fn as_lower_str(&self) -> &'static str {
				match self {
					$( $(#[$meta])* AdapterKind::$variant => $lower, )*
					AdapterKind::Custom(_) => "custom",
				}
			}

			/// All built-in adapter kinds, in table order.
			///
			/// `Custom(_)` is excluded: it is parameterized by an index
			/// rather than a fixed variant, so it cannot be enumerated.
			///
			/// Useful for building a provider list at runtime — validating
			/// configuration against the known set, or offering a choice —
			/// which `from_lower_str` alone cannot do.
			pub fn all() -> &'static [AdapterKind] {
				&[
					$( $(#[$meta])* AdapterKind::$variant, )*
				]
			}

			pub fn from_lower_str(name: &str) -> Option<Self> {
				match name {
					$( $(#[$meta])* $lower => Some(AdapterKind::$variant), )*
					name => {
						// Note for now the `genai_` prefix is the way to match to the Custom adapter
						//      This way, namespace, `genai_` ... maps better to the environment variable `GENAI_1_API_KEY`
						if name.starts_with("genai_") {
							name.strip_prefix("genai_")
								.and_then(|n| n.parse::<u8>().ok())
								.map(AdapterKind::Custom)
						} else {
							None
						}
					}
				}
			}

			/// Get the default key environment variable name for the adapter kind (when static)
			pub fn default_key_env_name(&self) -> Option<&'static str> {
				match self {
					$( $(#[$meta])* AdapterKind::$variant => <$adapter>::DEFAULT_API_KEY_ENV_NAME, )*
					AdapterKind::Custom(_n) => None,
				}
			}
		}
	};
}

pub(crate) use adapter_kind_str_maps;
