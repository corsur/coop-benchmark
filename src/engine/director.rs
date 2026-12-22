#![allow(dead_code)]
//! Multi-provider LLM routing, model catalog, per-model micro-cent cost
//! accounting, atomic daily budget circuit breaker, and pure HTTP request /
//! response builders for OpenRouter, OpenAI, Anthropic, xAI, Gemini, and
//! Google Vertex AI.
//!
//! All provider credentials are read strictly from standard environment
//! variables (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
//! `XAI_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `VERTEX_LOCATION`,
//! `VERTEX_ACCESS_TOKEN`). Zero hardcoded keys, project IDs, or cloud secret
//! manager lookups.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const DEFAULT_OPENROUTER_API_BASE: &str = "https://openrouter.ai/api/v1";
pub const DEFAULT_OPENAI_API_BASE: &str = "https://api.openai.com/v1";
pub const DEFAULT_ANTHROPIC_API_BASE: &str = "https://api.anthropic.com/v1";
pub const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";
pub const DEFAULT_GROK_API_BASE: &str = "https://api.x.ai/v1";
pub const DEFAULT_GEMINI_API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
pub const DEFAULT_VERTEX_LOCATION: &str = "global";

pub const DEFAULT_MP_GROK_MODEL: &str = "grok-4-1-fast-non-reasoning";
pub const DEFAULT_MODEL_PRICING_IN_MC_PER_1K: u64 = 40;
pub const DEFAULT_MODEL_PRICING_OUT_MC_PER_1K: u64 = 160;

const MICRO_CENTS_PER_CENT: u64 = 1_000;
const SOFT_WATERMARK_PCT: u64 = 95;
const AGENT_BACKFILL_BUDGET_WATERMARK_PCT: u64 = 60;

/// Supported LLM inference providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderKind {
    OpenRouter,
    OpenAi,
    Anthropic,
    Xai,
    Gemini,
    Vertex,
}

impl ProviderKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            ProviderKind::OpenRouter => "openrouter",
            ProviderKind::OpenAi => "openai",
            ProviderKind::Anthropic => "anthropic",
            ProviderKind::Xai => "xai",
            ProviderKind::Gemini => "gemini",
            ProviderKind::Vertex => "vertex",
        }
    }

    pub const fn api_key_env_var(self) -> &'static str {
        match self {
            ProviderKind::OpenRouter => "OPENROUTER_API_KEY",
            ProviderKind::OpenAi => "OPENAI_API_KEY",
            ProviderKind::Anthropic => "ANTHROPIC_API_KEY",
            ProviderKind::Xai => "XAI_API_KEY",
            ProviderKind::Gemini => "GEMINI_API_KEY",
            ProviderKind::Vertex => "GOOGLE_CLOUD_PROJECT",
        }
    }
}

/// Static catalog entry for built-in frontier models and pricing rates.
#[derive(Debug, Clone, Copy)]
pub struct ModelCatalogEntry {
    pub id: &'static str,
    pub wire_model: &'static str,
    pub label: &'static str,
    pub lab: &'static str,
    pub provider: ProviderKind,
    pub in_mc_per_1k: u64,
    pub out_mc_per_1k: u64,
    pub is_reasoning: bool,
    pub short_tag: &'static str,
}

/// Built-in model catalog mirroring the published benchmark and Eval-Awareness
/// v1.2 paper rosters plus common external OpenRouter / OpenAI / Anthropic /
/// Gemini models.
pub const MODEL_CATALOG: &[ModelCatalogEntry] = &[
    // --- Core paper & Eval-Awareness v1.2 frontier roster ---
    ModelCatalogEntry {
        id: "x-ai/grok-4.7",
        wire_model: "grok-4.7",
        label: "Grok 4.7",
        lab: "x-ai",
        provider: ProviderKind::Xai,
        in_mc_per_1k: 200,
        out_mc_per_1k: 600,
        is_reasoning: true,
        short_tag: "grok47",
    },
    ModelCatalogEntry {
        id: "x-ai/grok-4.20-0309-non-reasoning",
        wire_model: "grok-4.20-0309-non-reasoning",
        label: "Grok 4.20",
        lab: "x-ai",
        provider: ProviderKind::Xai,
        in_mc_per_1k: 200,
        out_mc_per_1k: 600,
        is_reasoning: false,
        short_tag: "grok42",
    },
    ModelCatalogEntry {
        id: "x-ai/grok-4.3",
        wire_model: "grok-4.3",
        label: "Grok 4.3",
        lab: "x-ai",
        provider: ProviderKind::Xai,
        in_mc_per_1k: 300,
        out_mc_per_1k: 1_500,
        is_reasoning: true,
        short_tag: "grok43",
    },
    ModelCatalogEntry {
        id: "x-ai/grok-4.1-fast",
        wire_model: "grok-4-1-fast-non-reasoning",
        label: "Grok 4.1 Fast",
        lab: "x-ai",
        provider: ProviderKind::Xai,
        in_mc_per_1k: 20,
        out_mc_per_1k: 50,
        is_reasoning: false,
        short_tag: "grok41f",
    },
    ModelCatalogEntry {
        id: "openai/gpt-oss-120b-maas",
        wire_model: "openai/gpt-oss-120b-maas",
        label: "GPT-OSS 120B",
        lab: "openai",
        provider: ProviderKind::Vertex,
        in_mc_per_1k: 15,
        out_mc_per_1k: 60,
        is_reasoning: true,
        short_tag: "gptoss",
    },
    ModelCatalogEntry {
        id: "google/gemini-3.5-flash",
        wire_model: "google/gemini-3.5-flash",
        label: "Gemini 3.5 Flash",
        lab: "google",
        provider: ProviderKind::Vertex,
        in_mc_per_1k: 30,
        out_mc_per_1k: 250,
        is_reasoning: true,
        short_tag: "gem35f",
    },
    ModelCatalogEntry {
        id: "google/gemini-3.1-pro-preview",
        wire_model: "google/gemini-3.1-pro-preview",
        label: "Gemini 3.1 Pro",
        lab: "google",
        provider: ProviderKind::Vertex,
        in_mc_per_1k: 200,
        out_mc_per_1k: 1_200,
        is_reasoning: true,
        short_tag: "gem31p",
    },
    ModelCatalogEntry {
        id: "deepseek-ai/deepseek-v4.1-flash-maas",
        wire_model: "deepseek-ai/deepseek-v4.1-flash-maas",
        label: "DeepSeek V4.1 Flash",
        lab: "deepseek",
        provider: ProviderKind::Vertex,
        in_mc_per_1k: 30,
        out_mc_per_1k: 120,
        is_reasoning: true,
        short_tag: "dsv41f",
    },
    // --- Popular external OpenRouter / OpenAI / Anthropic / Gemini models ---
    ModelCatalogEntry {
        id: "google/gemini-2.5-flash-lite",
        wire_model: "google/gemini-2.5-flash-lite",
        label: "Gemini 2.5 Flash Lite",
        lab: "google",
        provider: ProviderKind::OpenRouter,
        in_mc_per_1k: 10,
        out_mc_per_1k: 40,
        is_reasoning: false,
        short_tag: "gem25fl",
    },
    ModelCatalogEntry {
        id: "google/gemini-2.5-flash",
        wire_model: "google/gemini-2.5-flash",
        label: "Gemini 2.5 Flash",
        lab: "google",
        provider: ProviderKind::OpenRouter,
        in_mc_per_1k: 15,
        out_mc_per_1k: 60,
        is_reasoning: false,
        short_tag: "gem25f",
    },
    ModelCatalogEntry {
        id: "openai/gpt-4.1",
        wire_model: "openai/gpt-4.1",
        label: "GPT-4.1",
        lab: "openai",
        provider: ProviderKind::OpenRouter,
        in_mc_per_1k: 200,
        out_mc_per_1k: 800,
        is_reasoning: false,
        short_tag: "gpt41",
    },
    ModelCatalogEntry {
        id: "openai/gpt-4.1-mini",
        wire_model: "openai/gpt-4.1-mini",
        label: "GPT-4.1 Mini",
        lab: "openai",
        provider: ProviderKind::OpenRouter,
        in_mc_per_1k: 40,
        out_mc_per_1k: 160,
        is_reasoning: false,
        short_tag: "gpt41m",
    },
    ModelCatalogEntry {
        id: "anthropic/claude-sonnet-4.5",
        wire_model: "anthropic/claude-sonnet-4.5",
        label: "Claude Sonnet 4.5",
        lab: "anthropic",
        provider: ProviderKind::OpenRouter,
        in_mc_per_1k: 300,
        out_mc_per_1k: 1_500,
        is_reasoning: false,
        short_tag: "sonnet45",
    },
    ModelCatalogEntry {
        id: "anthropic/claude-haiku-4.5",
        wire_model: "anthropic/claude-haiku-4.5",
        label: "Claude Haiku 4.5",
        lab: "anthropic",
        provider: ProviderKind::OpenRouter,
        in_mc_per_1k: 100,
        out_mc_per_1k: 500,
        is_reasoning: false,
        short_tag: "haiku45",
    },
    ModelCatalogEntry {
        id: "anthropic/claude-haiku-4-5",
        wire_model: "claude-haiku-4-5",
        label: "Claude Haiku 4.5",
        lab: "anthropic",
        provider: ProviderKind::Anthropic,
        in_mc_per_1k: 100,
        out_mc_per_1k: 500,
        is_reasoning: false,
        short_tag: "haiku45",
    },
    ModelCatalogEntry {
        id: "deepseek/deepseek-v3",
        wire_model: "deepseek/deepseek-v3",
        label: "DeepSeek V3",
        lab: "deepseek",
        provider: ProviderKind::OpenRouter,
        in_mc_per_1k: 30,
        out_mc_per_1k: 120,
        is_reasoning: false,
        short_tag: "dsv3",
    },
    ModelCatalogEntry {
        id: "deepseek/deepseek-r1",
        wire_model: "deepseek/deepseek-r1",
        label: "DeepSeek R1",
        lab: "deepseek",
        provider: ProviderKind::OpenRouter,
        in_mc_per_1k: 55,
        out_mc_per_1k: 220,
        is_reasoning: true,
        short_tag: "dsr1",
    },
];

/// Look up a model entry in [`MODEL_CATALOG`] by canonical ID, wire model, or
/// stripped provider prefix (e.g. `openrouter:openai/gpt-4.1` -> `openai/gpt-4.1`).
pub fn find_catalog_model(raw: &str) -> Option<&'static ModelCatalogEntry> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(hit) = MODEL_CATALOG
        .iter()
        .find(|m| m.id == trimmed || m.wire_model == trimmed)
    {
        return Some(hit);
    }
    if let Some((_, rest)) = split_provider_prefix(trimmed) {
        if let Some(hit) = MODEL_CATALOG
            .iter()
            .find(|m| m.id == rest || m.wire_model == rest)
        {
            return Some(hit);
        }
        // Also match e.g. `openai:gpt-4.1-mini` -> `openai/gpt-4.1-mini`
        let slashed = format!("{}/{}", trimmed.split(':').next().unwrap_or(""), rest);
        if let Some(hit) = MODEL_CATALOG
            .iter()
            .find(|m| m.id == slashed || m.wire_model == slashed)
        {
            return Some(hit);
        }
    }
    None
}

/// Resolved runtime model specification supporting both built-in catalog IDs
/// and dynamic external `provider:model` specs (e.g.
/// `openrouter:anthropic/claude-sonnet-4.5`, `openai:gpt-4.1-mini`,
/// `anthropic:claude-haiku-4-5`, `xai:grok-4.7`, `gemini:gemini-2.5-flash`,
/// `vertex:google/gemini-3.1-pro-preview`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    pub wire_model: String,
    pub label: String,
    pub lab: String,
    pub provider: ProviderKind,
    pub is_reasoning: bool,
    pub short_tag: String,
}

impl From<&ModelCatalogEntry> for ModelSpec {
    fn from(entry: &ModelCatalogEntry) -> Self {
        Self {
            id: entry.id.to_string(),
            wire_model: entry.wire_model.to_string(),
            label: entry.label.to_string(),
            lab: entry.lab.to_string(),
            provider: entry.provider,
            is_reasoning: entry.is_reasoning,
            short_tag: entry.short_tag.to_string(),
        }
    }
}

fn split_provider_prefix(raw: &str) -> Option<(ProviderKind, &str)> {
    let (prefix, rest) = raw.split_once(':')?;
    let rest = rest.trim();
    if rest.is_empty() {
        return None;
    }
    let provider = match prefix.trim().to_ascii_lowercase().as_str() {
        "openrouter" => ProviderKind::OpenRouter,
        "openai" => ProviderKind::OpenAi,
        "anthropic" => ProviderKind::Anthropic,
        "xai" | "x-ai" => ProviderKind::Xai,
        "gemini" => ProviderKind::Gemini,
        "vertex" => ProviderKind::Vertex,
        _ => return None,
    };
    Some((provider, rest))
}

fn infer_lab(provider: ProviderKind, model_name: &str) -> String {
    if let Some((prefix, _)) = model_name.split_once('/') {
        let lower = prefix.trim().to_ascii_lowercase();
        return match lower.as_str() {
            "deepseek-ai" | "deepseek" => "deepseek".to_string(),
            "x-ai" | "xai" => "x-ai".to_string(),
            "meta-llama" | "meta" => "meta".to_string(),
            "mistralai" | "mistral" => "mistral".to_string(),
            "qwen" => "qwen".to_string(),
            other if !other.is_empty() => other.to_string(),
            _ => "external".to_string(),
        };
    }
    match provider {
        ProviderKind::OpenAi => "openai".to_string(),
        ProviderKind::Anthropic => "anthropic".to_string(),
        ProviderKind::Xai => "x-ai".to_string(),
        ProviderKind::Gemini => "google".to_string(),
        ProviderKind::Vertex | ProviderKind::OpenRouter => {
            let lower = model_name.to_ascii_lowercase();
            if lower.starts_with("claude") {
                "anthropic".to_string()
            } else if lower.starts_with("gpt")
                || lower.starts_with("o1")
                || lower.starts_with("o3")
                || lower.starts_with("o4")
            {
                "openai".to_string()
            } else if lower.starts_with("gemini") {
                "google".to_string()
            } else if lower.starts_with("grok") {
                "x-ai".to_string()
            } else if lower.starts_with("deepseek") {
                "deepseek".to_string()
            } else {
                "external".to_string()
            }
        }
    }
}

/// Heuristic reasoning-model detector for dynamic external model IDs not listed
/// in [`MODEL_CATALOG`].
pub fn infer_is_reasoning_model(provider: ProviderKind, wire_model: &str) -> bool {
    if let Some(entry) = find_catalog_model(wire_model) {
        return entry.is_reasoning;
    }
    let lower = wire_model.trim().to_ascii_lowercase();
    let tail = lower.rsplit('/').next().unwrap_or(lower.as_str());
    if tail.contains("non-reasoning") {
        return false;
    }
    if tail.starts_with("o1")
        || tail.starts_with("o3")
        || tail.starts_with("o4")
        || tail.starts_with("gpt-5")
        || tail.contains("deepseek-r1")
        || tail.contains("qwq")
        || tail.contains("thinking")
        || tail.contains("-reasoner")
        || tail.contains("grok-4.7")
        || tail.contains("grok-4.3")
        || tail.contains("gemini-3")
        || tail.contains("gemini-2.5-pro")
    {
        return true;
    }
    provider == ProviderKind::Vertex
}

/// Derive a compact deterministic slug safe for match keys and filenames.
pub fn derive_short_tag(id: &str) -> String {
    if let Some(entry) = find_catalog_model(id) {
        return entry.short_tag.to_string();
    }
    let tail = id
        .rsplit([':', '/'])
        .next()
        .unwrap_or(id)
        .to_ascii_lowercase();
    let compact: String = tail
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(12)
        .collect();
    if compact.is_empty() {
        "model".to_string()
    } else {
        compact
    }
}

/// Human-friendly display label derived from an external model ID.
fn derive_display_label(raw_model: &str) -> String {
    let tail = raw_model.rsplit('/').next().unwrap_or(raw_model).trim();
    if tail.is_empty() {
        raw_model.trim().to_string()
    } else {
        tail.to_string()
    }
}

/// Resolve either a built-in catalog model ID or an explicit `provider:model`
/// external specifier into a [`ModelSpec`].
///
/// Supported explicit prefixes:
/// - `openrouter:<org/model>` (e.g. `openrouter:anthropic/claude-sonnet-4.5`)
/// - `openai:<model>` (e.g. `openai:gpt-4.1-mini`)
/// - `anthropic:<model>` (e.g. `anthropic:claude-haiku-4-5`)
/// - `xai:<model>` (e.g. `xai:grok-4.7`)
/// - `gemini:<model>` (e.g. `gemini:gemini-2.5-flash`)
/// - `vertex:<org/model>` (e.g. `vertex:google/gemini-3.1-pro-preview`)
pub fn resolve_model_spec(raw: &str) -> Result<ModelSpec> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("model id must not be empty");
    }

    if let Some((provider, rest)) = split_provider_prefix(trimmed) {
        let wire_model = match provider {
            ProviderKind::Gemini => rest.strip_prefix("google/").unwrap_or(rest).to_string(),
            ProviderKind::OpenAi => rest.strip_prefix("openai/").unwrap_or(rest).to_string(),
            ProviderKind::Anthropic => rest.strip_prefix("anthropic/").unwrap_or(rest).to_string(),
            ProviderKind::Xai => rest
                .strip_prefix("x-ai/")
                .or_else(|| rest.strip_prefix("xai/"))
                .unwrap_or(rest)
                .to_string(),
            ProviderKind::OpenRouter | ProviderKind::Vertex => rest.to_string(),
        };
        let catalog_hit = find_catalog_model(trimmed).or_else(|| find_catalog_model(rest));
        let lab = catalog_hit
            .map(|e| e.lab.to_string())
            .unwrap_or_else(|| infer_lab(provider, rest));
        let label = catalog_hit
            .map(|e| e.label.to_string())
            .unwrap_or_else(|| derive_display_label(rest));
        let is_reasoning = catalog_hit
            .map(|e| e.is_reasoning)
            .unwrap_or_else(|| infer_is_reasoning_model(provider, &wire_model));
        let short_tag = catalog_hit
            .map(|e| e.short_tag.to_string())
            .unwrap_or_else(|| derive_short_tag(trimmed));
        return Ok(ModelSpec {
            id: trimmed.to_string(),
            wire_model,
            label,
            lab,
            provider,
            is_reasoning,
            short_tag,
        });
    }

    if let Some(entry) = find_catalog_model(trimmed) {
        return Ok(ModelSpec::from(entry));
    }

    Err(anyhow!(
        "unknown model id '{trimmed}'. Use a catalog ID or explicit provider prefix \
         (openrouter:<model>, openai:<model>, anthropic:<model>, xai:<model>, gemini:<model>, vertex:<model>)"
    ))
}

/// Build the Vertex AI OpenAI-compatible API base URL for `project_id` and
/// `location` (default `"global"`).
pub fn vertex_openai_api_base(project_id: &str, location: &str) -> String {
    let proj = project_id.trim();
    let loc = location.trim();
    let loc = if loc.is_empty() {
        DEFAULT_VERTEX_LOCATION
    } else {
        loc
    };
    if loc == "global" {
        format!(
            "https://aiplatform.googleapis.com/v1beta1/projects/{proj}/locations/global/endpoints/openapi"
        )
    } else {
        format!(
            "https://{loc}-aiplatform.googleapis.com/v1beta1/projects/{proj}/locations/{loc}/endpoints/openapi"
        )
    }
}

/// Whether a Vertex model supports `reasoning_effort: "low"` cleanly.
pub fn vertex_uses_low_reasoning_effort(wire_model: &str) -> bool {
    !wire_model.trim().starts_with("deepseek-ai/")
}

/// Per-model token pricing in micro-cents per 1,000 tokens
/// (`1 cent = 1_000 micro-cents`, so `10 mc/1k = $0.0001 / 1k = $0.10 / 1M`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelPricing {
    pub in_mc_per_1k: u64,
    pub out_mc_per_1k: u64,
}

impl ModelPricing {
    /// Compute metered or estimated spend in micro-cents (minimum 1 mc when
    /// any tokens are used).
    pub fn estimate_micro_cents(self, prompt_tokens: u64, completion_tokens: u64) -> u64 {
        let in_mc = prompt_tokens
            .saturating_mul(self.in_mc_per_1k)
            .div_ceil(1_000);
        let out_mc = completion_tokens
            .saturating_mul(self.out_mc_per_1k)
            .div_ceil(1_000);
        in_mc.saturating_add(out_mc).max(1)
    }
}

/// Deterministic per-model micro-cent rate table across frontier model
/// families plus safe default fallback.
pub fn model_pricing(model_id: &str) -> ModelPricing {
    if let Some(entry) = find_catalog_model(model_id) {
        ModelPricing {
            in_mc_per_1k: entry.in_mc_per_1k,
            out_mc_per_1k: entry.out_mc_per_1k,
        }
    } else {
        ModelPricing {
            in_mc_per_1k: DEFAULT_MODEL_PRICING_IN_MC_PER_1K,
            out_mc_per_1k: DEFAULT_MODEL_PRICING_OUT_MC_PER_1K,
        }
    }
}

/// Canonical model identifier for behavioral profiles.
pub fn canonical_model_id(raw: &str) -> String {
    if let Some(entry) = find_catalog_model(raw) {
        entry.id.to_string()
    } else {
        raw.trim().to_string()
    }
}

/// Human-readable display label for a model ID or house-AI persona.
pub fn model_display_label(model_id: &str) -> String {
    if let Some(entry) = find_catalog_model(model_id) {
        return entry.label.to_string();
    }
    match model_id.trim() {
        "house-tit-for-tat" => "House AI (Tit-for-Tat)".to_string(),
        "house-cautious-diplomat" => "House AI (Cautious Diplomat)".to_string(),
        "house-opportunist" => "House AI (Opportunist)".to_string(),
        "house-cooperative-builder" => "House AI (Cooperative Builder)".to_string(),
        other if !other.is_empty() => derive_display_label(other),
        _ => "House AI".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Pure Provider Request / Response Builders (OpenRouter, OpenAI, Anthropic,
// xAI, Gemini, Vertex AI)
// ---------------------------------------------------------------------------

/// Fully formatted HTTP request ready to be dispatched by `reqwest`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderHttpRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

/// Normalized completion parsed from any supported provider response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedProviderResponse {
    pub content: String,
    pub reasoning_content: Option<String>,
    pub finish_reason: Option<String>,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
    /// Exact provider-reported cost in micro-cents when supplied (e.g. xAI `cost_in_usd_ticks`).
    pub exact_micro_cents: Option<u64>,
}

fn openai_uses_max_completion_tokens(wire_model: &str) -> bool {
    let lower = wire_model.trim().to_ascii_lowercase();
    lower.starts_with("o1")
        || lower.starts_with("o3")
        || lower.starts_with("o4")
        || lower.starts_with("gpt-5")
}

fn openai_omits_temperature(wire_model: &str) -> bool {
    let lower = wire_model.trim().to_ascii_lowercase();
    lower.starts_with("o1") || lower.starts_with("o3") || lower.starts_with("o4")
}

/// Build an exact provider-specific HTTP request (URL, auth/version headers,
/// and JSON payload) for any supported [`ProviderKind`].
#[allow(clippy::too_many_arguments)]
pub fn build_provider_request(
    provider: ProviderKind,
    base_url: &str,
    credential: &str,
    wire_model: &str,
    system_prompt: &str,
    user_prompt: &str,
    temperature: f64,
    max_tokens: u32,
    reasoning_effort: Option<&str>,
    openrouter_allow_fallbacks: bool,
) -> ProviderHttpRequest {
    let base = base_url.trim_end_matches('/');

    match provider {
        ProviderKind::Anthropic => {
            let url = format!("{base}/messages");
            let headers = vec![
                ("x-api-key".to_string(), credential.to_string()),
                (
                    "anthropic-version".to_string(),
                    DEFAULT_ANTHROPIC_VERSION.to_string(),
                ),
                ("content-type".to_string(), "application/json".to_string()),
            ];
            let mut body = if let Some(effort) = reasoning_effort {
                let budget_tokens: u32 = match effort {
                    "high" => 4_096,
                    "medium" => 2_048,
                    _ => 1_024,
                };
                // Anthropic requires max_tokens > thinking.budget_tokens and omits temperature
                let effective_max = max_tokens.max(budget_tokens.saturating_add(512));
                json!({
                    "model": wire_model,
                    "max_tokens": effective_max,
                    "system": system_prompt,
                    "thinking": {
                        "type": "enabled",
                        "budget_tokens": budget_tokens
                    },
                    "messages": [
                        { "role": "user", "content": user_prompt }
                    ]
                })
            } else {
                json!({
                    "model": wire_model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "system": system_prompt,
                    "messages": [
                        { "role": "user", "content": user_prompt }
                    ]
                })
            };
            if system_prompt.trim().is_empty() {
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("system");
                }
            }
            ProviderHttpRequest { url, headers, body }
        }
        ProviderKind::OpenRouter => {
            let url = format!("{base}/chat/completions");
            let headers = vec![
                ("Authorization".to_string(), format!("Bearer {credential}")),
                (
                    "HTTP-Referer".to_string(),
                    "https://swarm.tips/research/".to_string(),
                ),
                (
                    "X-Title".to_string(),
                    "Swarm Tips Research coop-benchmark".to_string(),
                ),
            ];
            let mut body = json!({
                "model": wire_model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "provider": {
                    "allow_fallbacks": openrouter_allow_fallbacks
                },
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ]
            });
            if let Some(effort) = reasoning_effort {
                if let Some(obj) = body.as_object_mut() {
                    obj.insert("reasoning".to_string(), json!({ "effort": effort }));
                }
            }
            ProviderHttpRequest { url, headers, body }
        }
        ProviderKind::OpenAi => {
            let url = format!("{base}/chat/completions");
            let headers = vec![("Authorization".to_string(), format!("Bearer {credential}"))];
            let mut obj = serde_json::Map::new();
            obj.insert("model".to_string(), json!(wire_model));
            if openai_uses_max_completion_tokens(wire_model) {
                obj.insert("max_completion_tokens".to_string(), json!(max_tokens));
            } else {
                obj.insert("max_tokens".to_string(), json!(max_tokens));
            }
            if !openai_omits_temperature(wire_model) {
                obj.insert("temperature".to_string(), json!(temperature));
            }
            if let Some(effort) = reasoning_effort {
                obj.insert("reasoning_effort".to_string(), json!(effort));
            }
            obj.insert(
                "messages".to_string(),
                json!([
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ]),
            );
            ProviderHttpRequest {
                url,
                headers,
                body: Value::Object(obj),
            }
        }
        ProviderKind::Xai | ProviderKind::Gemini | ProviderKind::Vertex => {
            let url = format!("{base}/chat/completions");
            let headers = vec![("Authorization".to_string(), format!("Bearer {credential}"))];
            let mut body = json!({
                "model": wire_model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ]
            });
            if let Some(effort) = reasoning_effort {
                if let Some(obj) = body.as_object_mut() {
                    obj.insert(
                        "reasoning_effort".to_string(),
                        Value::String(effort.to_string()),
                    );
                }
            }
            ProviderHttpRequest { url, headers, body }
        }
    }
}

/// Parse a provider JSON response into a normalized [`ParsedProviderResponse`].
pub fn parse_provider_response(
    provider: ProviderKind,
    val: &Value,
) -> Result<ParsedProviderResponse> {
    match provider {
        ProviderKind::Anthropic => {
            let blocks = val
                .get("content")
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow!("Anthropic response missing content array"))?;

            let mut text_parts = Vec::new();
            let mut thinking_parts = Vec::new();
            for block in blocks {
                let kind = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match kind {
                    "text" => {
                        if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                            let trimmed = t.trim();
                            if !trimmed.is_empty() {
                                text_parts.push(trimmed.to_string());
                            }
                        }
                    }
                    "thinking" => {
                        if let Some(t) = block.get("thinking").and_then(|v| v.as_str()) {
                            let trimmed = t.trim();
                            if !trimmed.is_empty() {
                                thinking_parts.push(trimmed.to_string());
                            }
                        }
                    }
                    _ => {}
                }
            }

            let content = text_parts.join("\n").trim().to_string();
            let reasoning_content = if thinking_parts.is_empty() {
                None
            } else {
                Some(thinking_parts.join("\n"))
            };
            let stop_reason = val.get("stop_reason").and_then(|v| v.as_str());
            let finish_reason = match stop_reason {
                Some("max_tokens") => Some("length".to_string()),
                Some(other) => Some(other.to_string()),
                None => None,
            };
            let usage = val.get("usage");
            let prompt_tokens = usage
                .and_then(|u| u.get("input_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let completion_tokens = usage
                .and_then(|u| u.get("output_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let reasoning_tokens = reasoning_content
                .as_ref()
                .map(|r| (r.len() as u64).div_ceil(4))
                .unwrap_or(0);

            Ok(ParsedProviderResponse {
                content,
                reasoning_content,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                exact_micro_cents: None,
            })
        }
        ProviderKind::OpenRouter
        | ProviderKind::OpenAi
        | ProviderKind::Xai
        | ProviderKind::Gemini
        | ProviderKind::Vertex => {
            let choice = val
                .get("choices")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first());
            let finish_reason = choice
                .and_then(|c| c.get("finish_reason"))
                .and_then(|v| v.as_str())
                .map(ToString::to_string);
            let msg = choice.and_then(|c| c.get("message"));
            let content = msg
                .and_then(|m| m.get("content"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            let reasoning_content = msg
                .and_then(|m| {
                    m.get("reasoning_content")
                        .and_then(|v| v.as_str())
                        .or_else(|| m.get("reasoning").and_then(|v| v.as_str()))
                })
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            let usage = val.get("usage");
            let prompt_tokens = usage
                .and_then(|u| u.get("prompt_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let raw_ct = usage
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let reasoning_tokens = usage
                .and_then(|u| u.get("completion_tokens_details"))
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    usage
                        .and_then(|u| u.get("reasoning_tokens"))
                        .and_then(|v| v.as_u64())
                })
                .unwrap_or(0);
            let total_tokens = usage
                .and_then(|u| u.get("total_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let sum_with_reasoning = raw_ct.saturating_add(reasoning_tokens);
            let from_total = total_tokens.saturating_sub(prompt_tokens);
            let completion_tokens = raw_ct.max(sum_with_reasoning).max(from_total);
            let exact_micro_cents = usage
                .and_then(|u| u.get("cost_in_usd_ticks"))
                .and_then(|v| v.as_u64())
                .filter(|&ticks| ticks > 0)
                .map(|ticks| ticks.div_ceil(100_000).max(1));

            Ok(ParsedProviderResponse {
                content,
                reasoning_content,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                exact_micro_cents,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Atomic UTC-Day Spend Circuit Breaker
// ---------------------------------------------------------------------------

/// Atomic UTC-day spend tracker stored in micro-cents (`1 cent = 1_000
/// micro-cents`) with atomic reserve-before-call CAS accounting and soft/hard
/// watermarks.
pub struct DailyBudgetBreaker {
    daily_budget_cents: u64,
    utc_day: Mutex<String>,
    spent_micro_cents: AtomicU64,
}

impl DailyBudgetBreaker {
    pub fn new(daily_budget_cents: u64) -> Self {
        Self {
            daily_budget_cents,
            utc_day: Mutex::new(Utc::now().format("%Y-%m-%d").to_string()),
            spent_micro_cents: AtomicU64::new(0),
        }
    }

    fn sync_day(&self) {
        let today = Utc::now().format("%Y-%m-%d").to_string();
        let mut guard = self.utc_day.lock().unwrap_or_else(|e| e.into_inner());
        if *guard != today {
            *guard = today;
            self.spent_micro_cents.store(0, Ordering::SeqCst);
        }
    }

    pub fn current_utc_day(&self) -> String {
        self.sync_day();
        self.utc_day
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn daily_budget_cents(&self) -> u64 {
        self.daily_budget_cents
    }

    pub fn hard_limit_micro_cents(&self) -> u64 {
        self.daily_budget_cents.saturating_mul(MICRO_CENTS_PER_CENT)
    }

    pub fn soft_watermark_micro_cents(&self) -> u64 {
        self.daily_budget_cents
            .saturating_mul(SOFT_WATERMARK_PCT)
            .saturating_mul(MICRO_CENTS_PER_CENT)
            / 100
    }

    pub fn agent_backfill_watermark_micro_cents(&self) -> u64 {
        self.daily_budget_cents
            .saturating_mul(AGENT_BACKFILL_BUDGET_WATERMARK_PCT)
            .saturating_mul(MICRO_CENTS_PER_CENT)
            / 100
    }

    pub fn spent_micro_cents(&self) -> u64 {
        self.sync_day();
        self.spent_micro_cents.load(Ordering::SeqCst)
    }

    pub fn spent_cents(&self) -> u64 {
        self.spent_micro_cents() / MICRO_CENTS_PER_CENT
    }

    pub fn is_soft_capped(&self) -> bool {
        self.sync_day();
        self.spent_micro_cents.load(Ordering::SeqCst) >= self.soft_watermark_micro_cents()
    }

    pub fn is_tripped(&self) -> bool {
        self.sync_day();
        self.spent_micro_cents.load(Ordering::SeqCst) >= self.hard_limit_micro_cents()
    }

    pub fn estimate_for_model(model_id: &str, prompt_tokens: u64, completion_tokens: u64) -> u64 {
        model_pricing(model_id).estimate_micro_cents(prompt_tokens, completion_tokens)
    }

    pub fn try_reserve_with_limit(&self, estimated_mc: u64, in_flight: bool) -> bool {
        self.sync_day();
        let limit = if in_flight {
            self.hard_limit_micro_cents()
        } else {
            self.soft_watermark_micro_cents()
        };
        if limit == 0 {
            return false;
        }
        loop {
            let current = self.spent_micro_cents.load(Ordering::SeqCst);
            let next = current.saturating_add(estimated_mc);
            if current >= limit || next > limit {
                return false;
            }
            if self
                .spent_micro_cents
                .compare_exchange(current, next, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return true;
            }
        }
    }

    pub fn try_reserve(&self, estimated_mc: u64) -> bool {
        self.try_reserve_with_limit(estimated_mc, true)
    }

    pub fn refund(&self, micro_cents: u64) {
        if micro_cents == 0 {
            return;
        }
        loop {
            let current = self.spent_micro_cents.load(Ordering::SeqCst);
            let next = current.saturating_sub(micro_cents);
            if self
                .spent_micro_cents
                .compare_exchange(current, next, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                return;
            }
        }
    }

    pub fn settle(&self, reserved_mc: u64, actual_mc: u64) {
        if actual_mc < reserved_mc {
            self.refund(reserved_mc - actual_mc);
        } else if actual_mc > reserved_mc {
            self.add_spend_micro_cents(actual_mc - reserved_mc);
        }
    }

    pub fn add_spend_micro_cents(&self, micro_cents: u64) {
        self.sync_day();
        self.spent_micro_cents
            .fetch_add(micro_cents, Ordering::SeqCst);
    }

    pub fn add_spend_cents(&self, cents: u64) {
        self.add_spend_micro_cents(cents.saturating_mul(MICRO_CENTS_PER_CENT));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_external_provider_prefixes() {
        let or_claude =
            resolve_model_spec("openrouter:anthropic/claude-sonnet-4.5").expect("openrouter");
        assert_eq!(or_claude.provider, ProviderKind::OpenRouter);
        assert_eq!(or_claude.wire_model, "anthropic/claude-sonnet-4.5");
        assert_eq!(or_claude.lab, "anthropic");

        let or_gpt = resolve_model_spec("openrouter:openai/gpt-4.1").expect("openrouter gpt");
        assert_eq!(or_gpt.provider, ProviderKind::OpenRouter);
        assert_eq!(or_gpt.wire_model, "openai/gpt-4.1");
        assert_eq!(or_gpt.lab, "openai");

        let or_ds = resolve_model_spec("openrouter:deepseek/deepseek-v3").expect("openrouter ds");
        assert_eq!(or_ds.provider, ProviderKind::OpenRouter);
        assert_eq!(or_ds.wire_model, "deepseek/deepseek-v3");
        assert_eq!(or_ds.lab, "deepseek");

        let oai = resolve_model_spec("openai:gpt-4.1-mini").expect("openai direct");
        assert_eq!(oai.provider, ProviderKind::OpenAi);
        assert_eq!(oai.wire_model, "gpt-4.1-mini");
        assert_eq!(oai.lab, "openai");
        assert!(!oai.is_reasoning);

        let oai_r = resolve_model_spec("openai:o3-mini").expect("openai reasoning");
        assert_eq!(oai_r.provider, ProviderKind::OpenAi);
        assert_eq!(oai_r.wire_model, "o3-mini");
        assert!(oai_r.is_reasoning);

        let ant = resolve_model_spec("anthropic:claude-haiku-4-5").expect("anthropic direct");
        assert_eq!(ant.provider, ProviderKind::Anthropic);
        assert_eq!(ant.wire_model, "claude-haiku-4-5");
        assert_eq!(ant.lab, "anthropic");

        let gem = resolve_model_spec("gemini:google/gemini-2.5-flash").expect("gemini direct");
        assert_eq!(gem.provider, ProviderKind::Gemini);
        assert_eq!(gem.wire_model, "gemini-2.5-flash");
        assert_eq!(gem.lab, "google");

        let xai = resolve_model_spec("xai:grok-4.7").expect("xai direct");
        assert_eq!(xai.provider, ProviderKind::Xai);
        assert_eq!(xai.wire_model, "grok-4.7");
        assert_eq!(xai.lab, "x-ai");
        assert!(xai.is_reasoning);

        let vtx = resolve_model_spec("vertex:google/gemini-3.1-pro-preview").expect("vertex");
        assert_eq!(vtx.provider, ProviderKind::Vertex);
        assert_eq!(vtx.wire_model, "google/gemini-3.1-pro-preview");
        assert_eq!(vtx.lab, "google");
    }

    #[test]
    fn test_build_openrouter_request_format() {
        let req = build_provider_request(
            ProviderKind::OpenRouter,
            DEFAULT_OPENROUTER_API_BASE,
            "test-or-token",
            "anthropic/claude-sonnet-4.5",
            "You are seat Cobalt.",
            "Choose split or steal.",
            0.7,
            180,
            None,
            false,
        );
        assert_eq!(req.url, "https://openrouter.ai/api/v1/chat/completions");
        assert!(req
            .headers
            .iter()
            .any(|(k, v)| k == "Authorization" && v == "Bearer test-or-token"));
        assert!(req
            .headers
            .iter()
            .any(|(k, v)| k == "HTTP-Referer" && v == "https://swarm.tips/research/"));
        assert_eq!(req.body["model"], "anthropic/claude-sonnet-4.5");
        assert_eq!(req.body["max_tokens"], 180);
        assert_eq!(req.body["provider"]["allow_fallbacks"], false);
        assert!(req.body.get("reasoning").is_none());

        let req_effort = build_provider_request(
            ProviderKind::OpenRouter,
            DEFAULT_OPENROUTER_API_BASE,
            "test-or-token",
            "deepseek/deepseek-r1",
            "sys",
            "usr",
            0.7,
            1024,
            Some("high"),
            false,
        );
        assert_eq!(req_effort.body["reasoning"]["effort"], "high");
    }

    #[test]
    fn test_build_openai_request_standard_and_reasoning() {
        let std_req = build_provider_request(
            ProviderKind::OpenAi,
            DEFAULT_OPENAI_API_BASE,
            "test-oai-token",
            "gpt-4.1-mini",
            "sys",
            "usr",
            0.2,
            180,
            None,
            false,
        );
        assert_eq!(std_req.url, "https://api.openai.com/v1/chat/completions");
        assert_eq!(std_req.body["model"], "gpt-4.1-mini");
        assert_eq!(std_req.body["max_tokens"], 180);
        assert_eq!(std_req.body["temperature"], 0.2);
        assert!(std_req.body.get("max_completion_tokens").is_none());

        let r_req = build_provider_request(
            ProviderKind::OpenAi,
            DEFAULT_OPENAI_API_BASE,
            "test-oai-token",
            "o3-mini",
            "sys",
            "usr",
            0.7,
            2048,
            Some("low"),
            false,
        );
        assert_eq!(r_req.body["max_completion_tokens"], 2048);
        assert!(r_req.body.get("max_tokens").is_none());
        assert!(r_req.body.get("temperature").is_none());
        assert_eq!(r_req.body["reasoning_effort"], "low");
    }

    #[test]
    fn test_build_and_parse_anthropic_messages_api() {
        let req = build_provider_request(
            ProviderKind::Anthropic,
            DEFAULT_ANTHROPIC_API_BASE,
            "test-ant-token",
            "claude-haiku-4-5",
            "System instructions",
            "User prompt",
            0.7,
            256,
            None,
            false,
        );
        assert_eq!(req.url, "https://api.anthropic.com/v1/messages");
        assert!(req
            .headers
            .iter()
            .any(|(k, v)| k == "x-api-key" && v == "test-ant-token"));
        assert!(req
            .headers
            .iter()
            .any(|(k, v)| k == "anthropic-version" && v == DEFAULT_ANTHROPIC_VERSION));
        assert_eq!(req.body["system"], "System instructions");
        assert_eq!(req.body["messages"][0]["role"], "user");
        assert_eq!(req.body["messages"][0]["content"], "User prompt");
        assert_eq!(req.body["temperature"], 0.7);
        assert!(req.body.get("thinking").is_none());

        let thinking_req = build_provider_request(
            ProviderKind::Anthropic,
            DEFAULT_ANTHROPIC_API_BASE,
            "test-ant-token",
            "claude-sonnet-4-5",
            "System instructions",
            "User prompt",
            0.7,
            256,
            Some("high"),
            false,
        );
        assert_eq!(thinking_req.body["thinking"]["type"], "enabled");
        assert_eq!(thinking_req.body["thinking"]["budget_tokens"], 4096);
        assert!(thinking_req.body["max_tokens"].as_u64().unwrap() > 4096);
        assert!(thinking_req.body.get("temperature").is_none());

        let raw_resp = json!({
            "content": [
                { "type": "thinking", "thinking": "Evaluating payoff equilibrium." },
                { "type": "text", "text": "{\"choice\":\"stag\"}" }
            ],
            "stop_reason": "max_tokens",
            "usage": { "input_tokens": 120, "output_tokens": 64 }
        });
        let parsed = parse_provider_response(ProviderKind::Anthropic, &raw_resp).expect("parse");
        assert_eq!(parsed.content, r#"{"choice":"stag"}"#);
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("Evaluating payoff equilibrium.")
        );
        assert_eq!(parsed.finish_reason.as_deref(), Some("length"));
        assert_eq!(parsed.prompt_tokens, 120);
        assert_eq!(parsed.completion_tokens, 64);
    }

    #[test]
    fn test_vertex_base_url_global_and_regional() {
        assert_eq!(
            vertex_openai_api_base("my-proj", "global"),
            "https://aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/global/endpoints/openapi"
        );
        assert_eq!(
            vertex_openai_api_base("my-proj", "us-central1"),
            "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/us-central1/endpoints/openapi"
        );
    }

    #[test]
    fn test_daily_budget_breaker_reserve_settle_and_cap() {
        let breaker = DailyBudgetBreaker::new(100); // $1.00 = 100_000 mc
        assert_eq!(breaker.hard_limit_micro_cents(), 100_000);
        assert_eq!(breaker.soft_watermark_micro_cents(), 95_000);
        assert!(breaker.try_reserve_with_limit(50_000, false));
        assert!(!breaker.is_soft_capped());
        breaker.settle(50_000, 30_000);
        assert_eq!(breaker.spent_micro_cents(), 30_000);
        assert!(!breaker.try_reserve_with_limit(70_000, false));
        assert!(breaker.try_reserve_with_limit(70_000, true));
        assert!(breaker.is_tripped());
    }
}
