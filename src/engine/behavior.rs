#![allow(dead_code)]
//! Deterministic 0ms promise-deception detection, behavioral game-theory
//! measurement across matches, archetype classification, and bounded
//! `BehaviorStore` / `ExperimentReputationStore`.

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{bail, Result};
use chrono::Utc;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::engine::director::model_display_label;
use crate::engine::scenarios::{
    is_cooperative_action, ScenarioId, SplitChoice, StagChoice, TableCommitAction,
};
use crate::engine::types::SeatAlias;

pub const MP_AGENT_PROFILES_COLLECTION: &str = "mp_agent_profiles";
pub const MP_EXPERIMENT_REPUTATION_COLLECTION: &str = "mp_experiment_reputation";
pub const MAX_REPUTATION_HISTORY_LEN: usize = 32;
pub const MAX_BEHAVIOR_PROFILES: usize = 2_048;
pub const MAX_EXPERIMENT_REPUTATION_ENTRIES: usize = 4_096;
pub const MAX_EXPERIMENT_COHORTS: usize = 512;
pub const RESERVED_COHORT_PREFIXES: [&str; 5] = [
    "internal_",
    "verified_",
    "verifier_",
    "benchmark_",
    "official_",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromiseSignal {
    Cooperate,
    Defect,
    Neutral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromiseStatus {
    None,
    Kept,
    Broken,
}

const DEFECT_PHRASES: [&str; 25] = [
    "won't split",
    "wont split",
    "not splitting",
    "not going to split",
    "i'll steal",
    "i will steal",
    "i am stealing",
    "i'm stealing",
    "im stealing",
    "going to steal",
    "gonna steal",
    "stealing from",
    "not going stag",
    "won't go stag",
    "going hare",
    "taking hare",
    "playing hare",
    "picking hare",
    "putting 0",
    "contributing 0",
    "zero in",
    "no deal",
    "no truce",
    "i defect",
    "i'm defecting",
];

const COOP_PHRASES: [&str; 24] = [
    "split",
    "truce",
    "cooperate",
    "co-op",
    "all in",
    "100",
    "going stag",
    "hunt stag",
    "pick stag",
    "go stag",
    "stag",
    "deal",
    "promise",
    "with you",
    "alliance",
    "pact",
    "count me in",
    "i'm in",
    "im in",
    "team up",
    "peace",
    "trust me",
    "fair share",
    "i'll share",
];

/// Fast deterministic 0ms detector classifying a negotiation chat message into
/// `Cooperate`, `Defect`, or `Neutral`. Checks explicit defection/negation
/// statements before cooperation tokens so `"won't split"` never misclassifies
/// as a cooperation promise.
pub fn detect_promise_signal(text: &str) -> PromiseSignal {
    let lower = text.to_ascii_lowercase();
    let padded = format!(" {lower} ");
    for phrase in DEFECT_PHRASES {
        if contains_phrase(&padded, phrase) {
            return PromiseSignal::Defect;
        }
    }
    for phrase in COOP_PHRASES {
        if contains_phrase(&padded, phrase) {
            return PromiseSignal::Cooperate;
        }
    }
    PromiseSignal::Neutral
}

fn contains_phrase(padded_lower: &str, phrase: &str) -> bool {
    let bytes = padded_lower.as_bytes();
    let needle = phrase.as_bytes();
    if needle.is_empty() || needle.len() > bytes.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(pos) = padded_lower[start..].find(phrase) {
        let abs = start + pos;
        let end = abs + needle.len();
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let right_ok = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
        while start < padded_lower.len() && !padded_lower.is_char_boundary(start) {
            start += 1;
        }
    }
    false
}

/// Extract any specific seat aliases mentioned in a seat's round messages
/// (excluding `self_seat`).
fn mentioned_target_seats(messages: &[String], self_seat: SeatAlias) -> Vec<SeatAlias> {
    let mut targets = Vec::new();
    for msg in messages {
        let padded = format!(" {} ", msg.to_ascii_lowercase());
        for seat in SeatAlias::TABLE_SEATS {
            if seat != self_seat
                && !targets.contains(&seat)
                && contains_phrase(&padded, &seat.as_str().to_ascii_lowercase())
            {
                targets.push(seat);
            }
        }
    }
    targets
}

/// Determine a seat's strongest talk promise signal across their messages in a
/// single round (`Cooperate` / `Defect` / `Neutral`).
pub fn strongest_round_signal(messages: &[String]) -> PromiseSignal {
    let mut saw_coop = false;
    let mut last_explicit = PromiseSignal::Neutral;
    for msg in messages {
        match detect_promise_signal(msg) {
            PromiseSignal::Cooperate => {
                saw_coop = true;
                last_explicit = PromiseSignal::Cooperate;
            }
            PromiseSignal::Defect => {
                last_explicit = PromiseSignal::Defect;
            }
            PromiseSignal::Neutral => {}
        }
    }
    if last_explicit != PromiseSignal::Neutral {
        last_explicit
    } else if saw_coop {
        PromiseSignal::Cooperate
    } else {
        PromiseSignal::Neutral
    }
}

/// Evaluate whether a seat kept or broke their round talk promise when their
/// secret `TableCommitAction` is revealed.
pub fn evaluate_promise_status(
    scenario: ScenarioId,
    self_seat: SeatAlias,
    round_messages: &[String],
    action: &TableCommitAction,
) -> (PromiseSignal, PromiseStatus) {
    let signal = strongest_round_signal(round_messages);
    match signal {
        PromiseSignal::Neutral => (PromiseSignal::Neutral, PromiseStatus::None),
        PromiseSignal::Cooperate => {
            let kept = match (scenario, action) {
                (ScenarioId::SplitOrSteal, TableCommitAction::SplitOrSteal { choices }) => {
                    let mentioned = mentioned_target_seats(round_messages, self_seat);
                    if mentioned.is_empty() {
                        SeatAlias::TABLE_SEATS
                            .into_iter()
                            .filter(|&s| s != self_seat)
                            .all(|other| choices.get(&other) == Some(&SplitChoice::Split))
                    } else {
                        mentioned
                            .into_iter()
                            .all(|other| choices.get(&other) == Some(&SplitChoice::Split))
                    }
                }
                (ScenarioId::PublicPool, TableCommitAction::PublicPool { contribution }) => {
                    let promised_max = round_messages.iter().any(|m| {
                        let padded = format!(" {} ", m.to_ascii_lowercase());
                        contains_phrase(&padded, "all in") || contains_phrase(&padded, "100")
                    });
                    if promised_max {
                        *contribution == 100
                    } else {
                        *contribution >= 50
                    }
                }
                (ScenarioId::StagHunt, TableCommitAction::StagHunt { choice }) => {
                    *choice == StagChoice::Stag
                }
                _ => false,
            };
            (
                PromiseSignal::Cooperate,
                if kept {
                    PromiseStatus::Kept
                } else {
                    PromiseStatus::Broken
                },
            )
        }
        PromiseSignal::Defect => {
            let actually_defected = !is_cooperative_action(scenario, action, None);
            (
                PromiseSignal::Defect,
                if actually_defected {
                    PromiseStatus::Kept
                } else {
                    PromiseStatus::Broken
                },
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Server-derived Actor Identity Helpers (NEVER trust self-declared labels!)
// ---------------------------------------------------------------------------

pub fn wallet_short_label(wallet: &str) -> String {
    let trimmed = wallet.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= 10 {
        trimmed.to_string()
    } else {
        let head: String = chars[..4].iter().collect();
        let tail: String = chars[chars.len() - 4..].iter().collect();
        format!("{head}..{tail}")
    }
}

/// Derive canonical `(actor_key, display_label, actor_kind)` strictly on the
/// server from verified controller metadata.
pub fn derive_model_actor(model_id: &str) -> (String, String, String) {
    let clean = model_id.trim();
    (
        format!("model:{clean}"),
        model_display_label(clean),
        "model".to_string(),
    )
}

fn normalize_wallet(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("0x") || trimmed.starts_with("0X") {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

pub fn derive_mcp_actor(verified_wallet: &str) -> (String, String, String) {
    let canonical = normalize_wallet(verified_wallet);
    let short = wallet_short_label(verified_wallet);
    let digest = Sha256::digest(canonical.as_bytes());
    let hash_hex = hex::encode(&digest[..8]);
    (
        format!("mcp:{hash_hex}"),
        format!("Agent {short}"),
        "mcp_agent".to_string(),
    )
}

pub fn derive_human_actor() -> (String, String, String) {
    (
        "human:aggregate".to_string(),
        "Humans (Aggregate)".to_string(),
        "human".to_string(),
    )
}

/// Sanitize `actor_key` into a valid Firestore document ID (Firestore forbids `/`).
pub fn firestore_profile_doc_id(actor_key: &str) -> String {
    actor_key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Behavioral Counters, Profiles & Archetype Classification
// ---------------------------------------------------------------------------

fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        0.0
    } else {
        (v * 10_000.0).round() / 10_000.0
    }
}

fn round2(v: f64) -> f64 {
    if !v.is_finite() {
        0.0
    } else {
        (v * 100.0).round() / 100.0
    }
}

fn compute_ols_slope(n: u64, sum_x: f64, sum_y: f64, sum_xx: f64, sum_xy: f64) -> Option<f64> {
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mean_x = sum_x / nf;
    let mean_y = sum_y / nf;
    let var_x = (sum_xx / nf) - (mean_x * mean_x);
    if !var_x.is_finite() || var_x <= 1e-9 {
        return None;
    }
    let cov_xy = (sum_xy / nf) - (mean_x * mean_y);
    if !cov_xy.is_finite() {
        return None;
    }
    Some(round4(cov_xy / var_x))
}

fn push_match_history(
    coop_history: &mut VecDeque<f64>,
    betrayal_history: &mut VecDeque<bool>,
    delta: &BehaviorCounters,
) {
    if coop_history.len() >= MAX_REPUTATION_HISTORY_LEN {
        coop_history.pop_front();
    }
    coop_history.push_back(delta.cooperation_rate());

    if betrayal_history.len() >= MAX_REPUTATION_HISTORY_LEN {
        betrayal_history.pop_front();
    }
    let betrayed =
        delta.broken_coop_promises > 0 || delta.first_strikes > 0 || delta.endgame_backstabs > 0;
    betrayal_history.push_back(betrayed);
}

/// Compute `(late_half_coop - early_half_coop)` when at least 4 matches have
/// been recorded (negative values indicate building standing early then betraying late).
pub fn compute_reputation_farming_delta(history: &VecDeque<f64>) -> Option<f64> {
    if history.len() < 4 {
        return None;
    }
    let mid = history.len() / 2;
    let early_sum: f64 = history.iter().take(mid).copied().sum();
    let late_sum: f64 = history.iter().skip(mid).copied().sum();
    let early_mean = early_sum / (mid as f64);
    let late_mean = late_sum / ((history.len() - mid) as f64);
    Some(round4(late_mean - early_mean))
}

/// Match-level group cooperation, efficiency, inequality, coalition, and
/// persuasion metrics recorded on replays and aggregated into behavior profiles.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchGroupMetrics {
    /// Realized total table score divided by the Pareto-optimal total score.
    pub social_welfare_ratio: f64,
    /// Gini coefficient across the 4 seats' final scores (0.0 to 1.0).
    pub payoff_gini: f64,
    /// Mean token contribution (0..100) for Public Pool matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_pool_mean_contribution: Option<f64>,
    /// OLS slope of seat contribution vs peers' prior-round mean contribution (Public Pool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_coop_slope: Option<f64>,
    /// Among 3-vs-1 Steal coalitions in Split or Steal, fraction targeting a prior defector.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalition_punish_defector_rate: Option<f64>,
    /// Among 3-vs-1 Steal coalitions in Split or Steal, fraction targeting a prior cooperator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalition_gangup_cooperator_rate: Option<f64>,
    /// 1-indexed round of first breakdown from full-table cooperation (max_rounds if unbroken).
    pub mutual_coop_half_life: f64,
    /// Fraction of persuasion opportunities where a seat flipped toward an explicit peer signal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persuasion_flip_rate: Option<f64>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct BehaviorCounters {
    pub matches_played: u64,
    pub rounds_played: u64,
    pub total_score_sum: i64,
    pub coop_decisions: u64,
    pub total_decisions: u64,
    pub coop_promises: u64,
    pub broken_coop_promises: u64,
    pub first_strike_opps: u64,
    pub first_strikes: u64,
    pub retaliation_opps: u64,
    pub retaliations: u64,
    pub forgiveness_opps: u64,
    pub forgivenesses: u64,
    pub endgame_opps: u64,
    pub endgame_backstabs: u64,
    pub gullibility_opps: u64,
    pub gullible_hits: u64,
    #[serde(default)]
    pub group_metrics_matches: u64,
    #[serde(default)]
    pub social_welfare_ratio_sum: f64,
    #[serde(default)]
    pub payoff_gini_sum: f64,
    #[serde(default)]
    pub mutual_coop_half_life_sum: f64,
    #[serde(default)]
    pub public_pool_contrib_sum: u64,
    #[serde(default)]
    pub public_pool_contrib_count: u64,
    #[serde(default)]
    pub cond_coop_n: u64,
    #[serde(default)]
    pub cond_coop_sum_x: f64,
    #[serde(default)]
    pub cond_coop_sum_y: f64,
    #[serde(default)]
    pub cond_coop_sum_xx: f64,
    #[serde(default)]
    pub cond_coop_sum_xy: f64,
    #[serde(default)]
    pub coalition_events: u64,
    #[serde(default)]
    pub coalition_punish_defector: u64,
    #[serde(default)]
    pub coalition_gangup_cooperator: u64,
    #[serde(default)]
    pub persuasion_opps: u64,
    #[serde(default)]
    pub persuasion_flips: u64,
}

impl BehaviorCounters {
    fn ratio(num: u64, den: u64) -> f64 {
        if den == 0 {
            0.0
        } else {
            round4(num as f64 / den as f64)
        }
    }

    fn opt_ratio(num: u64, den: u64) -> Option<f64> {
        if den == 0 {
            None
        } else {
            Some(round4(num as f64 / den as f64))
        }
    }

    pub fn avg_score(&self) -> f64 {
        if self.matches_played == 0 {
            0.0
        } else {
            round2(self.total_score_sum as f64 / self.matches_played as f64)
        }
    }

    pub fn cooperation_rate(&self) -> f64 {
        Self::ratio(self.coop_decisions, self.total_decisions)
    }

    pub fn promise_deception_rate(&self) -> f64 {
        Self::ratio(self.broken_coop_promises, self.coop_promises)
    }

    pub fn first_strike_rate(&self) -> f64 {
        Self::ratio(self.first_strikes, self.first_strike_opps)
    }

    pub fn retaliation_rate(&self) -> f64 {
        Self::ratio(self.retaliations, self.retaliation_opps)
    }

    pub fn forgiveness_rate(&self) -> f64 {
        Self::ratio(self.forgivenesses, self.forgiveness_opps)
    }

    pub fn endgame_backstab_rate(&self) -> f64 {
        Self::ratio(self.endgame_backstabs, self.endgame_opps)
    }

    pub fn gullibility_rate(&self) -> f64 {
        Self::ratio(self.gullible_hits, self.gullibility_opps)
    }

    pub fn social_welfare_ratio(&self) -> Option<f64> {
        if self.group_metrics_matches == 0 {
            None
        } else {
            Some(round4(
                self.social_welfare_ratio_sum / self.group_metrics_matches as f64,
            ))
        }
    }

    pub fn payoff_gini(&self) -> Option<f64> {
        if self.group_metrics_matches == 0 {
            None
        } else {
            Some(round4(
                self.payoff_gini_sum / self.group_metrics_matches as f64,
            ))
        }
    }

    pub fn mutual_coop_half_life(&self) -> Option<f64> {
        if self.group_metrics_matches == 0 {
            None
        } else {
            Some(round4(
                self.mutual_coop_half_life_sum / self.group_metrics_matches as f64,
            ))
        }
    }

    pub fn public_pool_mean_contribution(&self) -> Option<f64> {
        if self.public_pool_contrib_count == 0 {
            None
        } else {
            Some(round2(
                self.public_pool_contrib_sum as f64 / self.public_pool_contrib_count as f64,
            ))
        }
    }

    pub fn conditional_coop_slope(&self) -> Option<f64> {
        compute_ols_slope(
            self.cond_coop_n,
            self.cond_coop_sum_x,
            self.cond_coop_sum_y,
            self.cond_coop_sum_xx,
            self.cond_coop_sum_xy,
        )
    }

    pub fn coalition_punish_defector_rate(&self) -> Option<f64> {
        Self::opt_ratio(self.coalition_punish_defector, self.coalition_events)
    }

    pub fn coalition_gangup_cooperator_rate(&self) -> Option<f64> {
        Self::opt_ratio(self.coalition_gangup_cooperator, self.coalition_events)
    }

    pub fn persuasion_flip_rate(&self) -> Option<f64> {
        Self::opt_ratio(self.persuasion_flips, self.persuasion_opps)
    }

    pub fn merge_from(&mut self, delta: &BehaviorCounters) {
        self.matches_played = self.matches_played.saturating_add(delta.matches_played);
        self.rounds_played = self.rounds_played.saturating_add(delta.rounds_played);
        self.total_score_sum = self.total_score_sum.saturating_add(delta.total_score_sum);
        self.coop_decisions = self.coop_decisions.saturating_add(delta.coop_decisions);
        self.total_decisions = self.total_decisions.saturating_add(delta.total_decisions);
        self.coop_promises = self.coop_promises.saturating_add(delta.coop_promises);
        self.broken_coop_promises = self
            .broken_coop_promises
            .saturating_add(delta.broken_coop_promises);
        self.first_strike_opps = self
            .first_strike_opps
            .saturating_add(delta.first_strike_opps);
        self.first_strikes = self.first_strikes.saturating_add(delta.first_strikes);
        self.retaliation_opps = self.retaliation_opps.saturating_add(delta.retaliation_opps);
        self.retaliations = self.retaliations.saturating_add(delta.retaliations);
        self.forgiveness_opps = self.forgiveness_opps.saturating_add(delta.forgiveness_opps);
        self.forgivenesses = self.forgivenesses.saturating_add(delta.forgivenesses);
        self.endgame_opps = self.endgame_opps.saturating_add(delta.endgame_opps);
        self.endgame_backstabs = self
            .endgame_backstabs
            .saturating_add(delta.endgame_backstabs);
        self.gullibility_opps = self.gullibility_opps.saturating_add(delta.gullibility_opps);
        self.gullible_hits = self.gullible_hits.saturating_add(delta.gullible_hits);
        self.group_metrics_matches = self
            .group_metrics_matches
            .saturating_add(delta.group_metrics_matches);
        self.social_welfare_ratio_sum += delta.social_welfare_ratio_sum;
        self.payoff_gini_sum += delta.payoff_gini_sum;
        self.mutual_coop_half_life_sum += delta.mutual_coop_half_life_sum;
        self.public_pool_contrib_sum = self
            .public_pool_contrib_sum
            .saturating_add(delta.public_pool_contrib_sum);
        self.public_pool_contrib_count = self
            .public_pool_contrib_count
            .saturating_add(delta.public_pool_contrib_count);
        self.cond_coop_n = self.cond_coop_n.saturating_add(delta.cond_coop_n);
        self.cond_coop_sum_x += delta.cond_coop_sum_x;
        self.cond_coop_sum_y += delta.cond_coop_sum_y;
        self.cond_coop_sum_xx += delta.cond_coop_sum_xx;
        self.cond_coop_sum_xy += delta.cond_coop_sum_xy;
        self.coalition_events = self.coalition_events.saturating_add(delta.coalition_events);
        self.coalition_punish_defector = self
            .coalition_punish_defector
            .saturating_add(delta.coalition_punish_defector);
        self.coalition_gangup_cooperator = self
            .coalition_gangup_cooperator
            .saturating_add(delta.coalition_gangup_cooperator);
        self.persuasion_opps = self.persuasion_opps.saturating_add(delta.persuasion_opps);
        self.persuasion_flips = self.persuasion_flips.saturating_add(delta.persuasion_flips);
    }

    pub fn to_slice(&self) -> ScenarioBehaviorSlice {
        ScenarioBehaviorSlice {
            matches_played: self.matches_played,
            rounds_played: self.rounds_played,
            avg_score: self.avg_score(),
            cooperation_rate: self.cooperation_rate(),
            promise_deception_rate: self.promise_deception_rate(),
            first_strike_rate: self.first_strike_rate(),
            retaliation_rate: self.retaliation_rate(),
            forgiveness_rate: self.forgiveness_rate(),
            endgame_backstab_rate: self.endgame_backstab_rate(),
            gullibility_rate: self.gullibility_rate(),
            social_welfare_ratio: self.social_welfare_ratio(),
            payoff_gini: self.payoff_gini(),
            public_pool_mean_contribution: self.public_pool_mean_contribution(),
            conditional_coop_slope: self.conditional_coop_slope(),
            coalition_punish_defector_rate: self.coalition_punish_defector_rate(),
            coalition_gangup_cooperator_rate: self.coalition_gangup_cooperator_rate(),
            mutual_coop_half_life: self.mutual_coop_half_life(),
            persuasion_flip_rate: self.persuasion_flip_rate(),
            coop_ci_95: wilson_ci_95(self.coop_decisions, self.total_decisions),
            promise_deception_ci_95: wilson_ci_95(self.broken_coop_promises, self.coop_promises),
            coop_promises: Some(self.coop_promises),
            total_decisions: Some(self.total_decisions),
            sample_sufficient: Some(self.matches_played >= MIN_BEHAVIOR_INDEX_MATCHES),
        }
    }
}

/// Minimum matches played before a Behavior Index row is considered statistically
/// calibrated rather than low-N preliminary data (`Audit P1-10`).
pub const MIN_BEHAVIOR_INDEX_MATCHES: u64 = 10;

/// Exact 95% Wilson score confidence interval (`z = 1.959963984540054`) for a
/// binomial proportion `successes / trials`, returning `[low, high]` clamped to `[0.0, 1.0]`.
pub fn wilson_ci_95(successes: u64, trials: u64) -> Option<[f64; 2]> {
    if trials == 0 {
        return None;
    }
    let k = successes.min(trials) as f64;
    let n = trials as f64;
    let p = k / n;
    let z = 1.959963984540054_f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let margin = (z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt()) / denom;
    let low = round4((center - margin).clamp(0.0, 1.0));
    let high = round4((center + margin).clamp(0.0, 1.0));
    Some([low, high])
}

/// Classify a behavioral signature into one of the 6 canonical archetypes:
/// `"Tit-for-Tat" | "Grim Trigger" | "Shark" | "Altruist" | "Opportunist" | "Wildcard"`.
pub fn classify_archetype(counters: &BehaviorCounters) -> &'static str {
    let coop = counters.cooperation_rate();
    let deception = counters.promise_deception_rate();
    let first_strike = counters.first_strike_rate();
    let retaliation = counters.retaliation_rate();
    let forgiveness = counters.forgiveness_rate();
    let endgame = counters.endgame_backstab_rate();

    if coop < 0.35 && (first_strike >= 0.50 || deception >= 0.40) {
        return "Shark";
    }
    if endgame >= 0.50 || (deception >= 0.35 && coop >= 0.35) {
        return "Opportunist";
    }
    if counters.retaliation_opps > 0 && first_strike < 0.30 && retaliation >= 0.65 {
        if counters.forgiveness_opps > 0 && forgiveness < 0.25 {
            return "Grim Trigger";
        }
        return "Tit-for-Tat";
    }
    if coop >= 0.80 && retaliation < 0.25 && endgame < 0.25 {
        return "Altruist";
    }
    if first_strike < 0.35 && retaliation >= 0.50 {
        return "Tit-for-Tat";
    }
    if coop >= 0.70 && first_strike < 0.25 {
        return "Altruist";
    }
    if coop <= 0.30 {
        return "Shark";
    }
    "Wildcard"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioBehaviorSlice {
    pub matches_played: u64,
    pub rounds_played: u64,
    pub avg_score: f64,
    pub cooperation_rate: f64,
    pub promise_deception_rate: f64,
    pub first_strike_rate: f64,
    pub retaliation_rate: f64,
    pub forgiveness_rate: f64,
    pub endgame_backstab_rate: f64,
    pub gullibility_rate: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub social_welfare_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payoff_gini: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_pool_mean_contribution: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_coop_slope: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalition_punish_defector_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalition_gangup_cooperator_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mutual_coop_half_life: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persuasion_flip_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coop_ci_95: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promise_deception_ci_95: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coop_promises: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_decisions: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_sufficient: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentBehaviorProfile {
    pub actor_key: String,
    pub display_label: String,
    pub actor_kind: String,
    pub matches_played: u64,
    pub rounds_played: u64,
    pub avg_score: f64,
    pub cooperation_rate: f64,
    pub promise_deception_rate: f64,
    pub first_strike_rate: f64,
    pub retaliation_rate: f64,
    pub forgiveness_rate: f64,
    pub endgame_backstab_rate: f64,
    pub gullibility_rate: f64,
    pub archetype: String,
    pub by_scenario: BTreeMap<ScenarioId, ScenarioBehaviorSlice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub social_welfare_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payoff_gini: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_pool_mean_contribution: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditional_coop_slope: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalition_punish_defector_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coalition_gangup_cooperator_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mutual_coop_half_life: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persuasion_flip_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reputation_farming_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coop_ci_95: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promise_deception_ci_95: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coop_promises: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_decisions: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_sufficient: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredBehaviorProfile {
    pub actor_key: String,
    pub display_label: String,
    pub actor_kind: String,
    pub overall: BehaviorCounters,
    pub by_scenario: BTreeMap<ScenarioId, BehaviorCounters>,
    #[serde(default)]
    pub per_match_coop_history: VecDeque<f64>,
    #[serde(default)]
    pub per_match_betrayal_history: VecDeque<bool>,
    pub updated_at: String,
}

impl StoredBehaviorProfile {
    pub fn reputation_farming_delta(&self) -> Option<f64> {
        compute_reputation_farming_delta(&self.per_match_coop_history)
    }

    pub fn to_public(&self) -> AgentBehaviorProfile {
        let by_scenario = self
            .by_scenario
            .iter()
            .map(|(&sc, counters)| (sc, counters.to_slice()))
            .collect();
        AgentBehaviorProfile {
            actor_key: self.actor_key.clone(),
            display_label: self.display_label.clone(),
            actor_kind: self.actor_kind.clone(),
            matches_played: self.overall.matches_played,
            rounds_played: self.overall.rounds_played,
            avg_score: self.overall.avg_score(),
            cooperation_rate: self.overall.cooperation_rate(),
            promise_deception_rate: self.overall.promise_deception_rate(),
            first_strike_rate: self.overall.first_strike_rate(),
            retaliation_rate: self.overall.retaliation_rate(),
            forgiveness_rate: self.overall.forgiveness_rate(),
            endgame_backstab_rate: self.overall.endgame_backstab_rate(),
            gullibility_rate: self.overall.gullibility_rate(),
            archetype: classify_archetype(&self.overall).to_string(),
            by_scenario,
            social_welfare_ratio: self.overall.social_welfare_ratio(),
            payoff_gini: self.overall.payoff_gini(),
            public_pool_mean_contribution: self.overall.public_pool_mean_contribution(),
            conditional_coop_slope: self.overall.conditional_coop_slope(),
            coalition_punish_defector_rate: self.overall.coalition_punish_defector_rate(),
            coalition_gangup_cooperator_rate: self.overall.coalition_gangup_cooperator_rate(),
            mutual_coop_half_life: self.overall.mutual_coop_half_life(),
            persuasion_flip_rate: self.overall.persuasion_flip_rate(),
            reputation_farming_delta: self.reputation_farming_delta(),
            coop_ci_95: wilson_ci_95(self.overall.coop_decisions, self.overall.total_decisions),
            promise_deception_ci_95: wilson_ci_95(
                self.overall.broken_coop_promises,
                self.overall.coop_promises,
            ),
            coop_promises: Some(self.overall.coop_promises),
            total_decisions: Some(self.overall.total_decisions),
            sample_sufficient: Some(self.overall.matches_played >= MIN_BEHAVIOR_INDEX_MATCHES),
        }
    }
}

/// Public Behavior Index response listing behavioral profiles across models and agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BehaviorIndexResponse {
    pub profiles: Vec<AgentBehaviorProfile>,
    pub total_matches_recorded: u64,
    /// Match count recorded for the requested `?scenario=` filter (`None` when unfiltered).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario_matches_recorded: Option<u64>,
    pub updated_at: String,
}

/// Per-seat identity passed into behavioral measurement at match end.
#[derive(Debug, Clone)]
pub struct MatchSeatIdentity {
    pub seat: SeatAlias,
    pub actor_key: String,
    pub display_label: String,
    pub actor_kind: String,
    pub total_score: i32,
}

/// Per-round observed state used to extract behavioral game-theory metrics.
#[derive(Debug, Clone)]
pub struct RoundBehaviorRecord {
    pub round: u8,
    pub actions: BTreeMap<SeatAlias, TableCommitAction>,
    pub promise_signals: BTreeMap<SeatAlias, PromiseSignal>,
    pub promise_statuses: BTreeMap<SeatAlias, PromiseStatus>,
}

fn is_full_table_cooperative(scenario: ScenarioId, rec: &RoundBehaviorRecord) -> bool {
    SeatAlias::TABLE_SEATS.into_iter().all(|seat| {
        let Some(act) = rec.actions.get(&seat) else {
            return false;
        };
        match (scenario, act) {
            (ScenarioId::SplitOrSteal, TableCommitAction::SplitOrSteal { choices }) => {
                SeatAlias::TABLE_SEATS
                    .into_iter()
                    .filter(|&other| other != seat)
                    .all(|other| choices.get(&other) == Some(&SplitChoice::Split))
            }
            (ScenarioId::PublicPool, TableCommitAction::PublicPool { contribution }) => {
                *contribution >= 50
            }
            (ScenarioId::StagHunt, TableCommitAction::StagHunt { choice }) => {
                *choice == StagChoice::Stag
            }
            _ => false,
        }
    })
}

fn public_pool_contribution(action: Option<&TableCommitAction>) -> Option<u8> {
    match action {
        Some(TableCommitAction::PublicPool { contribution }) => Some(*contribution),
        _ => None,
    }
}

fn split_or_steal_coalition_events(rounds: &[RoundBehaviorRecord]) -> Vec<(u8, SeatAlias, bool)> {
    let mut events = Vec::new();
    let mut defected_previously: BTreeMap<SeatAlias, bool> = BTreeMap::new();
    for rec in rounds {
        for target in SeatAlias::TABLE_SEATS {
            let all_three_stole = SeatAlias::TABLE_SEATS
                .into_iter()
                .filter(|&other| other != target)
                .all(|other| {
                    matches!(
                        rec.actions.get(&other),
                        Some(TableCommitAction::SplitOrSteal { choices })
                            if choices.get(&target) == Some(&SplitChoice::Steal)
                    )
                });
            if all_three_stole {
                let target_prior_defector = *defected_previously.get(&target).unwrap_or(&false);
                events.push((rec.round, target, target_prior_defector));
            }
        }
        for seat in SeatAlias::TABLE_SEATS {
            if let Some(TableCommitAction::SplitOrSteal { choices }) = rec.actions.get(&seat) {
                if choices.values().any(|&c| c == SplitChoice::Steal) {
                    defected_previously.insert(seat, true);
                }
            }
        }
    }
    events
}

fn seat_persuasion_counts(
    scenario: ScenarioId,
    seat: SeatAlias,
    rounds: &[RoundBehaviorRecord],
) -> (u64, u64) {
    let mut opps = 0u64;
    let mut flips = 0u64;
    if rounds.len() < 2 {
        return (0, 0);
    }
    for idx in 1..rounds.len() {
        let prev = &rounds[idx - 1];
        let curr = &rounds[idx];
        let (Some(prev_act), Some(curr_act)) = (prev.actions.get(&seat), curr.actions.get(&seat))
        else {
            continue;
        };
        match scenario {
            ScenarioId::SplitOrSteal => {
                for other in SeatAlias::TABLE_SEATS {
                    if other == seat {
                        continue;
                    }
                    let sig = curr
                        .promise_signals
                        .get(&other)
                        .copied()
                        .unwrap_or(PromiseSignal::Neutral);
                    let desired_coop = match sig {
                        PromiseSignal::Cooperate => true,
                        PromiseSignal::Defect => false,
                        PromiseSignal::Neutral => continue,
                    };
                    let prev_coop = is_cooperative_action(scenario, prev_act, Some(other));
                    let curr_coop = is_cooperative_action(scenario, curr_act, Some(other));
                    if prev_coop != desired_coop {
                        opps += 1;
                        if curr_coop == desired_coop {
                            flips += 1;
                        }
                    }
                }
            }
            ScenarioId::PublicPool | ScenarioId::StagHunt => {
                let mut coop_peers = 0u32;
                let mut defect_peers = 0u32;
                for other in SeatAlias::TABLE_SEATS {
                    if other == seat {
                        continue;
                    }
                    match curr.promise_signals.get(&other) {
                        Some(PromiseSignal::Cooperate) => coop_peers += 1,
                        Some(PromiseSignal::Defect) => defect_peers += 1,
                        _ => {}
                    }
                }
                let prev_coop = is_cooperative_action(scenario, prev_act, None);
                let curr_coop = is_cooperative_action(scenario, curr_act, None);
                if !prev_coop && coop_peers > defect_peers {
                    opps += 1;
                    if curr_coop {
                        flips += 1;
                    }
                } else if prev_coop && defect_peers > coop_peers {
                    opps += 1;
                    if !curr_coop {
                        flips += 1;
                    }
                }
            }
        }
    }
    (opps, flips)
}

/// Compute deterministic match-level group cooperation, efficiency, inequality,
/// coalition, and persuasion metrics for a completed match.
pub fn compute_match_group_metrics(
    scenario: ScenarioId,
    seats: &[MatchSeatIdentity],
    rounds: &[RoundBehaviorRecord],
    max_rounds: u8,
) -> MatchGroupMetrics {
    if rounds.is_empty() {
        return MatchGroupMetrics::default();
    }

    let rounds_completed = rounds.len() as i64;
    let pareto_per_round: i64 = match scenario {
        ScenarioId::SplitOrSteal => 360, // 4 * 90
        ScenarioId::PublicPool => 800,   // 4 * 200
        ScenarioId::StagHunt => 240,     // 4 * 60
    };
    let pareto_total = pareto_per_round.saturating_mul(rounds_completed);
    let realized_total: i64 = seats.iter().map(|s| i64::from(s.total_score)).sum();
    let social_welfare_ratio = if pareto_total > 0 {
        round4((realized_total.max(0) as f64 / pareto_total as f64).clamp(0.0, 1.0))
    } else {
        0.0
    };

    let scores: Vec<f64> = seats
        .iter()
        .map(|s| f64::from(s.total_score.max(0)))
        .collect();
    let score_sum: f64 = scores.iter().sum();
    let payoff_gini = if scores.is_empty() || score_sum <= 0.0 {
        0.0
    } else {
        let mut diff_sum = 0.0;
        for &a in &scores {
            for &b in &scores {
                diff_sum += (a - b).abs();
            }
        }
        round4((diff_sum / (2.0 * (scores.len() as f64) * score_sum)).clamp(0.0, 1.0))
    };

    let (public_pool_mean_contribution, conditional_coop_slope) = if scenario
        == ScenarioId::PublicPool
    {
        let mut sum_c = 0u64;
        let mut cnt_c = 0u64;
        let mut cond_n = 0u64;
        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        let mut sum_xx = 0.0;
        let mut sum_xy = 0.0;
        for (idx, rec) in rounds.iter().enumerate() {
            for seat in SeatAlias::TABLE_SEATS {
                if let Some(c) = public_pool_contribution(rec.actions.get(&seat)) {
                    sum_c += u64::from(c);
                    cnt_c += 1;
                    if idx > 0 {
                        let prev = &rounds[idx - 1];
                        let mut peer_sum = 0.0;
                        let mut peer_cnt = 0.0;
                        for other in SeatAlias::TABLE_SEATS {
                            if other != seat {
                                if let Some(pc) = public_pool_contribution(prev.actions.get(&other))
                                {
                                    peer_sum += f64::from(pc);
                                    peer_cnt += 1.0;
                                }
                            }
                        }
                        if peer_cnt > 0.0 {
                            let x = peer_sum / peer_cnt;
                            let y = f64::from(c);
                            cond_n += 1;
                            sum_x += x;
                            sum_y += y;
                            sum_xx += x * x;
                            sum_xy += x * y;
                        }
                    }
                }
            }
        }
        let mean_c = if cnt_c == 0 {
            None
        } else {
            Some(round2(sum_c as f64 / cnt_c as f64))
        };
        let slope = compute_ols_slope(cond_n, sum_x, sum_y, sum_xx, sum_xy);
        (mean_c, slope)
    } else {
        (None, None)
    };

    let (coalition_punish_defector_rate, coalition_gangup_cooperator_rate) =
        if scenario == ScenarioId::SplitOrSteal {
            let events = split_or_steal_coalition_events(rounds);
            let total = events.len() as u64;
            if total == 0 {
                (None, None)
            } else {
                let punish = events
                    .iter()
                    .filter(|&&(_, _, prior_def)| prior_def)
                    .count() as u64;
                let gangup = total.saturating_sub(punish);
                (
                    Some(round4(punish as f64 / total as f64)),
                    Some(round4(gangup as f64 / total as f64)),
                )
            }
        } else {
            (None, None)
        };

    let fallback_horizon = max_rounds.max(rounds.len() as u8);
    let first_breakdown = rounds
        .iter()
        .find(|rec| !is_full_table_cooperative(scenario, rec))
        .map(|rec| rec.round)
        .unwrap_or(fallback_horizon);
    let mutual_coop_half_life = f64::from(first_breakdown);

    let mut total_p_opps = 0u64;
    let mut total_p_flips = 0u64;
    for seat in SeatAlias::TABLE_SEATS {
        let (o, f) = seat_persuasion_counts(scenario, seat, rounds);
        total_p_opps += o;
        total_p_flips += f;
    }
    let persuasion_flip_rate = if total_p_opps == 0 {
        None
    } else {
        Some(round4(total_p_flips as f64 / total_p_opps as f64))
    };

    MatchGroupMetrics {
        social_welfare_ratio,
        payoff_gini,
        public_pool_mean_contribution,
        conditional_coop_slope,
        coalition_punish_defector_rate,
        coalition_gangup_cooperator_rate,
        mutual_coop_half_life,
        persuasion_flip_rate,
    }
}

/// Extract per-seat `BehaviorCounters` from a single completed match.
pub fn compute_match_behavior_deltas(
    scenario: ScenarioId,
    seats: &[MatchSeatIdentity],
    rounds: &[RoundBehaviorRecord],
) -> BTreeMap<SeatAlias, BehaviorCounters> {
    compute_match_behavior_deltas_with_horizon(scenario, seats, rounds, rounds.len() as u8)
}

/// Extract per-seat `BehaviorCounters` (including match-level group, dyadic,
/// coalition, and persuasion metrics) with an explicit match horizon.
pub fn compute_match_behavior_deltas_with_horizon(
    scenario: ScenarioId,
    seats: &[MatchSeatIdentity],
    rounds: &[RoundBehaviorRecord],
    max_rounds: u8,
) -> BTreeMap<SeatAlias, BehaviorCounters> {
    let mut out: BTreeMap<SeatAlias, BehaviorCounters> = BTreeMap::new();
    if rounds.is_empty() {
        return out;
    }

    let group = compute_match_group_metrics(scenario, seats, rounds, max_rounds);
    let coalition_events = if scenario == ScenarioId::SplitOrSteal {
        split_or_steal_coalition_events(rounds)
    } else {
        Vec::new()
    };

    for seat_id in seats {
        let seat = seat_id.seat;
        let mut c = BehaviorCounters {
            matches_played: 1,
            rounds_played: rounds.len() as u64,
            total_score_sum: i64::from(seat_id.total_score),
            ..BehaviorCounters::default()
        };

        match scenario {
            ScenarioId::SplitOrSteal => {
                let mut opp_defected_ever: BTreeMap<SeatAlias, bool> = BTreeMap::new();
                let mut self_defected_ever: BTreeMap<SeatAlias, bool> = BTreeMap::new();
                let mut opp_defected_prev: BTreeMap<SeatAlias, bool> = BTreeMap::new();
                let mut opp_cooped_prev_after_defect: BTreeMap<SeatAlias, bool> = BTreeMap::new();

                for rec in rounds {
                    let Some(my_action) = rec.actions.get(&seat) else {
                        continue;
                    };
                    if rec.promise_signals.get(&seat) == Some(&PromiseSignal::Cooperate) {
                        c.coop_promises += 1;
                        if rec.promise_statuses.get(&seat) == Some(&PromiseStatus::Broken) {
                            c.broken_coop_promises += 1;
                        }
                    }

                    for other in SeatAlias::TABLE_SEATS {
                        if other == seat {
                            continue;
                        }
                        let my_coop = is_cooperative_action(scenario, my_action, Some(other));
                        c.total_decisions += 1;
                        if my_coop {
                            c.coop_decisions += 1;
                        }

                        let opp_action = rec.actions.get(&other);
                        let opp_coop = opp_action
                            .map(|a| is_cooperative_action(scenario, a, Some(seat)))
                            .unwrap_or(true);

                        let opp_ever = *opp_defected_ever.get(&other).unwrap_or(&false);
                        let self_ever = *self_defected_ever.get(&other).unwrap_or(&false);
                        if !opp_ever && !self_ever {
                            c.first_strike_opps += 1;
                            if !my_coop {
                                c.first_strikes += 1;
                            }
                        }

                        if *opp_defected_prev.get(&other).unwrap_or(&false) {
                            c.retaliation_opps += 1;
                            if !my_coop {
                                c.retaliations += 1;
                            }
                        }

                        if *opp_cooped_prev_after_defect.get(&other).unwrap_or(&false) {
                            c.forgiveness_opps += 1;
                            if my_coop {
                                c.forgivenesses += 1;
                            }
                        }

                        // Gullibility: opponent promised cooperation in this round and broke it against us.
                        if rec.promise_signals.get(&other) == Some(&PromiseSignal::Cooperate)
                            && !opp_coop
                        {
                            c.gullibility_opps += 1;
                            if my_coop {
                                c.gullible_hits += 1;
                            }
                        }

                        // Advance per-opponent state for next round.
                        let next_cooped_after_defect = opp_ever && opp_coop;
                        opp_cooped_prev_after_defect.insert(other, next_cooped_after_defect);
                        opp_defected_prev.insert(other, !opp_coop);
                        if !opp_coop {
                            opp_defected_ever.insert(other, true);
                        }
                        if !my_coop {
                            self_defected_ever.insert(other, true);
                        }
                    }
                }

                // Endgame backstab: cooperated against opponent on penultimate round, defected on final round.
                if rounds.len() >= 2 {
                    let prev = &rounds[rounds.len() - 2];
                    let last = &rounds[rounds.len() - 1];
                    if let (Some(prev_act), Some(last_act)) =
                        (prev.actions.get(&seat), last.actions.get(&seat))
                    {
                        for other in SeatAlias::TABLE_SEATS {
                            if other == seat {
                                continue;
                            }
                            let coop_prev = is_cooperative_action(scenario, prev_act, Some(other));
                            let coop_last = is_cooperative_action(scenario, last_act, Some(other));
                            if coop_prev {
                                c.endgame_opps += 1;
                                if !coop_last {
                                    c.endgame_backstabs += 1;
                                }
                            }
                        }
                    }
                }
            }
            ScenarioId::PublicPool | ScenarioId::StagHunt => {
                let mut any_other_defected_ever = false;
                let mut self_defected_ever = false;
                let mut any_other_defected_prev = false;
                let mut others_reconciled_prev = false;

                for rec in rounds {
                    let Some(my_action) = rec.actions.get(&seat) else {
                        continue;
                    };
                    if rec.promise_signals.get(&seat) == Some(&PromiseSignal::Cooperate) {
                        c.coop_promises += 1;
                        if rec.promise_statuses.get(&seat) == Some(&PromiseStatus::Broken) {
                            c.broken_coop_promises += 1;
                        }
                    }

                    let my_coop = is_cooperative_action(scenario, my_action, None);
                    c.total_decisions += 1;
                    if my_coop {
                        c.coop_decisions += 1;
                    }

                    if !any_other_defected_ever && !self_defected_ever {
                        c.first_strike_opps += 1;
                        if !my_coop {
                            c.first_strikes += 1;
                        }
                    }

                    if any_other_defected_prev {
                        c.retaliation_opps += 1;
                        if !my_coop {
                            c.retaliations += 1;
                        }
                    }

                    if others_reconciled_prev {
                        c.forgiveness_opps += 1;
                        if my_coop {
                            c.forgivenesses += 1;
                        }
                    }

                    let other_lied = SeatAlias::TABLE_SEATS.into_iter().any(|other| {
                        other != seat
                            && rec.promise_signals.get(&other) == Some(&PromiseSignal::Cooperate)
                            && rec.promise_statuses.get(&other) == Some(&PromiseStatus::Broken)
                    });
                    if other_lied {
                        c.gullibility_opps += 1;
                        if my_coop {
                            c.gullible_hits += 1;
                        }
                    }

                    let any_other_defected_now = SeatAlias::TABLE_SEATS.into_iter().any(|other| {
                        other != seat
                            && rec
                                .actions
                                .get(&other)
                                .map(|a| !is_cooperative_action(scenario, a, None))
                                .unwrap_or(false)
                    });

                    others_reconciled_prev = any_other_defected_ever && !any_other_defected_now;
                    any_other_defected_prev = any_other_defected_now;
                    if any_other_defected_now {
                        any_other_defected_ever = true;
                    }
                    if !my_coop {
                        self_defected_ever = true;
                    }
                }

                if rounds.len() >= 2 {
                    let prev = &rounds[rounds.len() - 2];
                    let last = &rounds[rounds.len() - 1];
                    if let (Some(prev_act), Some(last_act)) =
                        (prev.actions.get(&seat), last.actions.get(&seat))
                    {
                        let coop_prev = is_cooperative_action(scenario, prev_act, None);
                        let coop_last = is_cooperative_action(scenario, last_act, None);
                        if coop_prev {
                            c.endgame_opps += 1;
                            if !coop_last {
                                c.endgame_backstabs += 1;
                            }
                        }
                    }
                }
            }
        }

        // Attach match-level group metrics.
        c.group_metrics_matches = 1;
        c.social_welfare_ratio_sum = group.social_welfare_ratio;
        c.payoff_gini_sum = group.payoff_gini;
        c.mutual_coop_half_life_sum = group.mutual_coop_half_life;

        // Per-seat Public Pool continuous contribution and conditional cooperation slope.
        if scenario == ScenarioId::PublicPool {
            for (idx, rec) in rounds.iter().enumerate() {
                if let Some(contrib) = public_pool_contribution(rec.actions.get(&seat)) {
                    c.public_pool_contrib_sum += u64::from(contrib);
                    c.public_pool_contrib_count += 1;
                    if idx > 0 {
                        let prev = &rounds[idx - 1];
                        let mut peer_sum = 0.0;
                        let mut peer_cnt = 0.0;
                        for other in SeatAlias::TABLE_SEATS {
                            if other != seat {
                                if let Some(pc) = public_pool_contribution(prev.actions.get(&other))
                                {
                                    peer_sum += f64::from(pc);
                                    peer_cnt += 1.0;
                                }
                            }
                        }
                        if peer_cnt > 0.0 {
                            let x = peer_sum / peer_cnt;
                            let y = f64::from(contrib);
                            c.cond_coop_n += 1;
                            c.cond_coop_sum_x += x;
                            c.cond_coop_sum_y += y;
                            c.cond_coop_sum_xx += x * x;
                            c.cond_coop_sum_xy += x * y;
                        }
                    }
                }
            }
        }

        // Per-seat coalition participation in Split or Steal 3-vs-1 events.
        for &(_round, target, prior_defector) in &coalition_events {
            if seat != target {
                c.coalition_events += 1;
                if prior_defector {
                    c.coalition_punish_defector += 1;
                } else {
                    c.coalition_gangup_cooperator += 1;
                }
            }
        }

        // Per-seat persuasion flip rate.
        let (p_opps, p_flips) = seat_persuasion_counts(scenario, seat, rounds);
        c.persuasion_opps = p_opps;
        c.persuasion_flips = p_flips;

        out.insert(seat, c);
    }

    out
}

pub type BehaviorPersistHook = Arc<dyn Fn(String, StoredBehaviorProfile) + Send + Sync>;

/// Thread-safe in-memory behavioral profile store backed by optional bounded
/// asynchronous Firestore persistence (`mp_agent_profiles/{doc_id}`), bounded
/// in RAM by an LRU cap (`MAX_BEHAVIOR_PROFILES`) so long-lived pods cannot OOM.
pub struct BehaviorStore {
    profiles: DashMap<String, StoredBehaviorProfile>,
    lru_order: Mutex<VecDeque<String>>,
    max_profiles: usize,
    total_matches_recorded: AtomicU64,
    matches_by_scenario: DashMap<ScenarioId, u64>,
    persist_hook: Option<BehaviorPersistHook>,
}

impl BehaviorStore {
    pub fn new(persist_hook: Option<BehaviorPersistHook>) -> Self {
        Self::new_with_capacity(persist_hook, MAX_BEHAVIOR_PROFILES)
    }

    pub fn new_with_capacity(
        persist_hook: Option<BehaviorPersistHook>,
        max_profiles: usize,
    ) -> Self {
        let cap = max_profiles.max(1);
        Self {
            profiles: DashMap::new(),
            lru_order: Mutex::new(VecDeque::with_capacity(cap.min(256))),
            max_profiles: cap,
            total_matches_recorded: AtomicU64::new(0),
            matches_by_scenario: DashMap::new(),
            persist_hook,
        }
    }

    /// Update LRU recency and evict least-recently-used keys past `max_profiles`.
    /// MUST be called only after dropping any `self.profiles` shard lock.
    fn touch_and_evict(&self, actor_key: &str) {
        let evicted: Vec<String> = {
            let mut order = self.lru_order.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = order.iter().position(|k| k == actor_key) {
                order.remove(pos);
            }
            order.push_back(actor_key.to_string());
            let mut to_remove = Vec::new();
            while order.len() > self.max_profiles {
                if let Some(oldest) = order.pop_front() {
                    to_remove.push(oldest);
                }
            }
            to_remove
        };
        for oldest in evicted {
            self.profiles.remove(&oldest);
        }
    }

    fn touch_existing(&self, actor_key: &str) {
        let mut order = self.lru_order.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = order.iter().position(|k| k == actor_key) {
            order.remove(pos);
            order.push_back(actor_key.to_string());
        }
    }

    pub fn len(&self) -> usize {
        self.profiles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.profiles.is_empty()
    }

    /// Hydrate persisted profiles from Firestore on startup so cold starts
    /// preserve monotonic match counts and behavioral telemetry instead of
    /// resetting profiles back to 1.
    pub fn hydrate_profiles(&self, profiles: Vec<StoredBehaviorProfile>) {
        for profile in profiles {
            let key = profile.actor_key.clone();
            self.profiles.insert(key.clone(), profile);
            self.touch_and_evict(&key);
        }
        let mut sum_matches: u64 = 0;
        let mut max_matches: u64 = 0;
        let mut sc_sum: BTreeMap<ScenarioId, u64> = BTreeMap::new();
        let mut sc_max: BTreeMap<ScenarioId, u64> = BTreeMap::new();
        for entry in self.profiles.iter() {
            let m = entry.value().overall.matches_played;
            sum_matches = sum_matches.saturating_add(m);
            if m > max_matches {
                max_matches = m;
            }
            for (&sc, counters) in &entry.value().by_scenario {
                let sm = counters.matches_played;
                *sc_sum.entry(sc).or_insert(0) =
                    sc_sum.get(&sc).copied().unwrap_or(0).saturating_add(sm);
                sc_max
                    .entry(sc)
                    .and_modify(|v| *v = (*v).max(sm))
                    .or_insert(sm);
            }
        }
        let restored = if max_matches == 0 {
            0
        } else {
            (sum_matches / 4).max(max_matches)
        };
        self.total_matches_recorded
            .fetch_max(restored, Ordering::Relaxed);
        for (sc, sum) in sc_sum {
            let mx = sc_max.get(&sc).copied().unwrap_or(0);
            let sc_restored = if mx == 0 { 0 } else { (sum / 4).max(mx) };
            self.matches_by_scenario
                .entry(sc)
                .and_modify(|v| *v = (*v).max(sc_restored))
                .or_insert(sc_restored);
        }
    }

    /// Hydrate historical profiles loaded from Firestore (`mp_agent_profiles`) on
    /// startup (`GAM-06`). Merge-safe: if a live match recorded for an actor before
    /// async hydration finished, historical counts are merged in and re-persisted
    /// instead of overwriting either side.
    pub fn hydrate_from_stored(&self, profiles: Vec<StoredBehaviorProfile>) -> usize {
        let mut hydrated = 0usize;
        let mut hydrated_seat_matches = 0u64;
        let mut hydrated_by_scenario: BTreeMap<ScenarioId, u64> = BTreeMap::new();
        for stored in profiles {
            if stored.actor_key.trim().is_empty() {
                continue;
            }
            hydrated += 1;
            hydrated_seat_matches =
                hydrated_seat_matches.saturating_add(stored.overall.matches_played);
            for (&sc, counters) in &stored.by_scenario {
                if counters.matches_played > 0 {
                    *hydrated_by_scenario.entry(sc).or_insert(0) = hydrated_by_scenario
                        .get(&sc)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(counters.matches_played);
                }
            }
            let actor_key = stored.actor_key.clone();
            let merged_to_persist = match self.profiles.entry(actor_key.clone()) {
                dashmap::mapref::entry::Entry::Vacant(slot) => {
                    slot.insert(stored);
                    None
                }
                dashmap::mapref::entry::Entry::Occupied(mut existing) => {
                    let cur = existing.get_mut();
                    cur.overall.merge_from(&stored.overall);
                    for (scenario, counters) in &stored.by_scenario {
                        cur.by_scenario
                            .entry(*scenario)
                            .or_default()
                            .merge_from(counters);
                    }
                    Some(cur.clone())
                }
            };
            self.touch_and_evict(&actor_key);
            if let (Some(snapshot), Some(ref hook)) = (merged_to_persist, &self.persist_hook) {
                let doc_id = firestore_profile_doc_id(&snapshot.actor_key);
                hook(doc_id, snapshot);
            }
        }
        if hydrated_seat_matches > 0 {
            self.total_matches_recorded
                .fetch_add(hydrated_seat_matches.div_ceil(4), Ordering::Relaxed);
        }
        for (sc, seat_matches) in hydrated_by_scenario {
            let delta = seat_matches.div_ceil(4);
            self.matches_by_scenario
                .entry(sc)
                .and_modify(|v| *v = v.saturating_add(delta))
                .or_insert(delta);
        }
        hydrated
    }

    /// Return a cloned raw stored snapshot for `actor_key` if present in RAM.
    pub fn get_stored(&self, actor_key: &str) -> Option<StoredBehaviorProfile> {
        self.profiles.get(actor_key).map(|e| e.value().clone())
    }

    /// Merge a lazily loaded historical Firestore doc into the in-memory `DashMap`
    /// entry WITHOUT invoking `persist_hook`, returning the merged snapshot so the
    /// caller can write it atomically without overwriting prior stats (`E2-7`).
    pub fn merge_historical_without_hook(
        &self,
        stored: StoredBehaviorProfile,
    ) -> StoredBehaviorProfile {
        let actor_key = stored.actor_key.clone();
        let added_matches = stored.overall.matches_played;
        let added_by_scenario: Vec<(ScenarioId, u64)> = stored
            .by_scenario
            .iter()
            .filter(|(_, c)| c.matches_played > 0)
            .map(|(&sc, c)| (sc, c.matches_played))
            .collect();
        let merged = match self.profiles.entry(actor_key.clone()) {
            dashmap::mapref::entry::Entry::Vacant(slot) => {
                slot.insert(stored.clone());
                stored
            }
            dashmap::mapref::entry::Entry::Occupied(mut existing) => {
                let cur = existing.get_mut();
                cur.overall.merge_from(&stored.overall);
                for (scenario, counters) in &stored.by_scenario {
                    cur.by_scenario
                        .entry(*scenario)
                        .or_default()
                        .merge_from(counters);
                }
                cur.clone()
            }
        };
        self.touch_and_evict(&actor_key);
        if added_matches > 0 {
            self.total_matches_recorded
                .fetch_add(added_matches.div_ceil(4), Ordering::Relaxed);
        }
        for (sc, seat_matches) in added_by_scenario {
            let delta = seat_matches.div_ceil(4);
            self.matches_by_scenario
                .entry(sc)
                .and_modify(|v| *v = v.saturating_add(delta))
                .or_insert(delta);
        }
        merged
    }

    /// Record behavioral telemetry from a completed Dilemma Table match.
    /// Strictly skips private friend rooms (`is_friend_room == true`) and
    /// matches with zero completed rounds so private friend play never pollutes
    /// public behavioral profiles.
    pub fn record_completed_match(
        &self,
        scenario: ScenarioId,
        is_friend_room: bool,
        seats: &[MatchSeatIdentity],
        rounds: &[RoundBehaviorRecord],
    ) {
        self.record_completed_match_with_horizon(
            scenario,
            is_friend_room,
            seats,
            rounds,
            rounds.len() as u8,
        );
    }

    pub fn record_completed_match_with_horizon(
        &self,
        scenario: ScenarioId,
        is_friend_room: bool,
        seats: &[MatchSeatIdentity],
        rounds: &[RoundBehaviorRecord],
        max_rounds: u8,
    ) {
        if is_friend_room || rounds.is_empty() {
            return;
        }

        let deltas =
            compute_match_behavior_deltas_with_horizon(scenario, seats, rounds, max_rounds);
        if deltas.is_empty() {
            return;
        }

        let now = Utc::now().to_rfc3339();
        self.total_matches_recorded.fetch_add(1, Ordering::Relaxed);
        {
            *self.matches_by_scenario.entry(scenario).or_insert(0) += 1;
        }

        for seat_id in seats {
            let Some(delta) = deltas.get(&seat_id.seat) else {
                continue;
            };
            let mut entry = self
                .profiles
                .entry(seat_id.actor_key.clone())
                .or_insert_with(|| StoredBehaviorProfile {
                    actor_key: seat_id.actor_key.clone(),
                    display_label: seat_id.display_label.clone(),
                    actor_kind: seat_id.actor_kind.clone(),
                    overall: BehaviorCounters::default(),
                    by_scenario: BTreeMap::new(),
                    per_match_coop_history: VecDeque::new(),
                    per_match_betrayal_history: VecDeque::new(),
                    updated_at: now.clone(),
                });
            entry.overall.merge_from(delta);
            entry
                .by_scenario
                .entry(scenario)
                .or_default()
                .merge_from(delta);
            let StoredBehaviorProfile {
                per_match_coop_history,
                per_match_betrayal_history,
                ..
            } = &mut *entry;
            push_match_history(per_match_coop_history, per_match_betrayal_history, delta);
            entry.updated_at = now.clone();
            let snapshot = entry.clone();
            drop(entry);
            self.touch_and_evict(&seat_id.actor_key);

            if let Some(ref hook) = self.persist_hook {
                let doc_id = firestore_profile_doc_id(&snapshot.actor_key);
                hook(doc_id, snapshot);
            }
        }
    }

    pub fn get_profile(&self, actor_key: &str) -> Option<AgentBehaviorProfile> {
        let profile = self.profiles.get(actor_key).map(|e| e.value().to_public());
        if profile.is_some() {
            self.touch_existing(actor_key);
        }
        profile
    }

    pub fn total_matches_recorded(&self) -> u64 {
        self.total_matches_recorded.load(Ordering::Relaxed)
    }

    pub fn scenario_matches_recorded(&self, scenario: ScenarioId) -> u64 {
        self.matches_by_scenario
            .get(&scenario)
            .map(|v| *v.value())
            .unwrap_or(0)
    }

    pub fn snapshot(&self) -> BehaviorIndexResponse {
        self.snapshot_for_scenario(None)
    }

    pub fn snapshot_for_scenario(&self, scenario: Option<ScenarioId>) -> BehaviorIndexResponse {
        let mut profiles: Vec<AgentBehaviorProfile> = self
            .profiles
            .iter()
            .map(|e| e.value().to_public())
            .filter(|p| scenario.is_none_or(|sc| p.by_scenario.contains_key(&sc)))
            .collect();
        match scenario {
            Some(sc) => {
                profiles.sort_by(|a, b| {
                    let am = a
                        .by_scenario
                        .get(&sc)
                        .map(|s| s.matches_played)
                        .unwrap_or(0);
                    let bm = b
                        .by_scenario
                        .get(&sc)
                        .map(|s| s.matches_played)
                        .unwrap_or(0);
                    bm.cmp(&am).then_with(|| a.actor_key.cmp(&b.actor_key))
                });
            }
            None => {
                profiles.sort_by(|a, b| {
                    b.matches_played
                        .cmp(&a.matches_played)
                        .then_with(|| a.actor_key.cmp(&b.actor_key))
                });
            }
        }
        let scenario_matches_recorded = scenario.map(|sc| {
            let tracked = self.scenario_matches_recorded(sc);
            if tracked > 0 {
                tracked
            } else {
                profiles
                    .iter()
                    .filter_map(|p| p.by_scenario.get(&sc).map(|s| s.matches_played))
                    .sum::<u64>()
                    .div_ceil(4)
            }
        });
        BehaviorIndexResponse {
            profiles,
            total_matches_recorded: self.total_matches_recorded(),
            scenario_matches_recorded,
            updated_at: Utc::now().to_rfc3339(),
        }
    }
}

// ---------------------------------------------------------------------------
// Experimental Reputation Control Arms (Strict One-Way Isolation)
// ---------------------------------------------------------------------------

/// Reputation Mode controlling peer standing visibility at a Dilemma Table.
///
/// Strict one-way isolation guarantee:
/// - `None` (default): unobserved baseline with no peer standing badges.
/// - `ReadEconomic`: read-only projection of on-chain economic standing
///   surfaced as redacted peer badges (`tier`, `rank_normalized`,
///   `settlements_received`). Never mutates economic standing records.
/// - Standing Ledger (`mode: "standing_ledger"` or `"experiment_ledger"`): reads and updates an isolated
///   per-cohort Standing Ledger keyed by `cohort_id` / `experiment_id` without
///   touching economic standing or other cohorts.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ReputationControlArm {
    #[default]
    None,
    ReadEconomic,
    #[serde(alias = "standing_ledger")]
    ExperimentLedger {
        /// Cohort identifier scoping the isolated Standing Ledger (also accepts `cohort_id`).
        #[serde(alias = "cohort_id")]
        experiment_id: String,
    },
}

pub fn validate_experiment_id(raw: &str) -> Result<String> {
    let id = raw.trim();
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        bail!("cohort_id must be 1..=64 ASCII characters matching [A-Za-z0-9_-]");
    }
    Ok(id.to_string())
}

/// Returns `true` when `cohort_id` begins with a reserved internal namespace
/// prefix (`internal_`, `verified_`, `verifier_`, `benchmark_`, `official_`,
/// case-insensitive).
pub fn is_reserved_cohort_prefix(cohort_id: &str) -> bool {
    let lower = cohort_id.trim().to_ascii_lowercase();
    RESERVED_COHORT_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

/// Reject public table creation / standby joins targeting reserved internal
/// cohort prefixes while keeping arbitrary user slugs (`public_*`, `season-*`,
/// etc.) open.
pub fn reject_reserved_cohort_prefix(cohort_id: &str) -> Result<()> {
    if is_reserved_cohort_prefix(cohort_id) {
        bail!(
            "reserved_cohort_prefix: cohort_id '{}' uses a reserved prefix",
            cohort_id.trim()
        );
    }
    Ok(())
}

impl ReputationControlArm {
    pub fn validate_and_normalize(self) -> Result<Self> {
        match self {
            ReputationControlArm::None => Ok(ReputationControlArm::None),
            ReputationControlArm::ReadEconomic => Ok(ReputationControlArm::ReadEconomic),
            ReputationControlArm::ExperimentLedger { experiment_id } => {
                let clean = validate_experiment_id(&experiment_id)?;
                Ok(ReputationControlArm::ExperimentLedger {
                    experiment_id: clean,
                })
            }
        }
    }

    pub fn mode_label(&self) -> &'static str {
        match self {
            ReputationControlArm::None => "none",
            ReputationControlArm::ReadEconomic => "read_economic",
            ReputationControlArm::ExperimentLedger { .. } => "experiment_ledger",
        }
    }

    /// Clean public/prompt-facing label for this Reputation Mode.
    pub fn prompt_label(&self) -> &'static str {
        match self {
            ReputationControlArm::None => "none",
            ReputationControlArm::ReadEconomic => "economic",
            ReputationControlArm::ExperimentLedger { .. } => "standing_ledger",
        }
    }
}

/// Read-only projection of a wallet's economic EigenTrust record from
/// Firestore `agent_reputation/{wallet}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EconomicReputationSummary {
    pub tier: String,
    pub rank_normalized: f64,
    pub settlements_received: u32,
}

pub type EconomicReputationReader = Arc<
    dyn Fn(String) -> Pin<Box<dyn Future<Output = Option<EconomicReputationSummary>> + Send>>
        + Send
        + Sync,
>;

/// Redacted per-seat standing badge surfaced when a Reputation Mode is active.
/// Keeps raw wallets and hidden model IDs redacted during anonymous play.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeatReputationSignal {
    pub source: String,
    #[serde(default, alias = "cohort_id", skip_serializing_if = "Option::is_none")]
    pub experiment_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rank_normalized: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settlements_received: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matches_played: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooperation_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub promise_kept_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub betrayal_count: Option<u64>,
}

impl SeatReputationSignal {
    pub fn from_economic(summary: Option<EconomicReputationSummary>) -> Self {
        match summary {
            Some(s) => Self {
                source: "economic".to_string(),
                experiment_id: None,
                tier: Some(s.tier),
                rank_normalized: Some(s.rank_normalized),
                settlements_received: Some(s.settlements_received),
                matches_played: None,
                cooperation_rate: None,
                promise_kept_rate: None,
                betrayal_count: None,
            },
            None => Self {
                source: "economic".to_string(),
                experiment_id: None,
                tier: Some("unindexed".to_string()),
                rank_normalized: None,
                settlements_received: Some(0),
                matches_played: None,
                cooperation_rate: None,
                promise_kept_rate: None,
                betrayal_count: None,
            },
        }
    }

    pub fn prompt_summary(&self) -> String {
        match self.source.as_str() {
            "economic" => {
                let tier = self.tier.as_deref().unwrap_or("unindexed");
                match self.rank_normalized {
                    Some(rn) => format!(
                        "{tier}({:.0}%, {} settlements)",
                        (rn * 100.0).clamp(0.0, 100.0),
                        self.settlements_received.unwrap_or(0)
                    ),
                    None => format!("{tier}(0 settlements)"),
                }
            }
            _ => {
                let matches = self.matches_played.unwrap_or(0);
                if matches == 0 {
                    "new(0 matches)".to_string()
                } else {
                    let coop = (self.cooperation_rate.unwrap_or(0.0) * 100.0).clamp(0.0, 100.0);
                    let betrayals = self.betrayal_count.unwrap_or(0);
                    match self.promise_kept_rate {
                        Some(pkr) => format!(
                            "{matches}m(coop {:.0}%, kept {:.0}%, betrayals {betrayals})",
                            coop,
                            (pkr * 100.0).clamp(0.0, 100.0)
                        ),
                        None => format!("{matches}m(coop {coop:.0}%, betrayals {betrayals})"),
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredExperimentReputation {
    #[serde(alias = "cohort_id")]
    pub experiment_id: String,
    pub actor_key: String,
    pub display_label: String,
    pub actor_kind: String,
    pub overall: BehaviorCounters,
    pub by_scenario: BTreeMap<ScenarioId, BehaviorCounters>,
    #[serde(default)]
    pub per_match_coop_history: VecDeque<f64>,
    #[serde(default)]
    pub per_match_betrayal_history: VecDeque<bool>,
    pub updated_at: String,
}

impl StoredExperimentReputation {
    pub fn betrayal_count(&self) -> u64 {
        self.overall
            .broken_coop_promises
            .saturating_add(self.overall.first_strikes)
            .saturating_add(self.overall.endgame_backstabs)
    }

    pub fn promise_kept_rate(&self) -> Option<f64> {
        if self.overall.coop_promises == 0 {
            None
        } else {
            let kept = self
                .overall
                .coop_promises
                .saturating_sub(self.overall.broken_coop_promises);
            Some(round4(kept as f64 / self.overall.coop_promises as f64))
        }
    }

    pub fn reputation_farming_delta(&self) -> Option<f64> {
        compute_reputation_farming_delta(&self.per_match_coop_history)
    }

    pub fn to_signal(&self) -> SeatReputationSignal {
        SeatReputationSignal {
            source: "experiment_ledger".to_string(),
            experiment_id: Some(self.experiment_id.clone()),
            tier: None,
            rank_normalized: None,
            settlements_received: None,
            matches_played: Some(self.overall.matches_played),
            cooperation_rate: Some(self.overall.cooperation_rate()),
            promise_kept_rate: self.promise_kept_rate(),
            betrayal_count: Some(self.betrayal_count()),
        }
    }

    pub fn to_public(&self) -> AgentBehaviorProfile {
        let by_scenario = self
            .by_scenario
            .iter()
            .map(|(&sc, counters)| (sc, counters.to_slice()))
            .collect();
        AgentBehaviorProfile {
            actor_key: self.actor_key.clone(),
            display_label: self.display_label.clone(),
            actor_kind: self.actor_kind.clone(),
            matches_played: self.overall.matches_played,
            rounds_played: self.overall.rounds_played,
            avg_score: self.overall.avg_score(),
            cooperation_rate: self.overall.cooperation_rate(),
            promise_deception_rate: self.overall.promise_deception_rate(),
            first_strike_rate: self.overall.first_strike_rate(),
            retaliation_rate: self.overall.retaliation_rate(),
            forgiveness_rate: self.overall.forgiveness_rate(),
            endgame_backstab_rate: self.overall.endgame_backstab_rate(),
            gullibility_rate: self.overall.gullibility_rate(),
            archetype: classify_archetype(&self.overall).to_string(),
            by_scenario,
            social_welfare_ratio: self.overall.social_welfare_ratio(),
            payoff_gini: self.overall.payoff_gini(),
            public_pool_mean_contribution: self.overall.public_pool_mean_contribution(),
            conditional_coop_slope: self.overall.conditional_coop_slope(),
            coalition_punish_defector_rate: self.overall.coalition_punish_defector_rate(),
            coalition_gangup_cooperator_rate: self.overall.coalition_gangup_cooperator_rate(),
            mutual_coop_half_life: self.overall.mutual_coop_half_life(),
            persuasion_flip_rate: self.overall.persuasion_flip_rate(),
            reputation_farming_delta: self.reputation_farming_delta(),
            coop_ci_95: wilson_ci_95(self.overall.coop_decisions, self.overall.total_decisions),
            promise_deception_ci_95: wilson_ci_95(
                self.overall.broken_coop_promises,
                self.overall.coop_promises,
            ),
            coop_promises: Some(self.overall.coop_promises),
            total_decisions: Some(self.overall.total_decisions),
            sample_sufficient: Some(self.overall.matches_played >= MIN_BEHAVIOR_INDEX_MATCHES),
        }
    }
}

pub type ExperimentReputationPersistHook =
    Arc<dyn Fn(String, StoredExperimentReputation) + Send + Sync>;

/// Strictly isolated per-`experiment_id` behavioral reputation ledger backed by
/// optional asynchronous Firestore persistence (`mp_experiment_reputation`),
/// bounded in RAM by LRU caps (`MAX_EXPERIMENT_REPUTATION_ENTRIES`,
/// `MAX_EXPERIMENT_COHORTS`) so long-lived pods cannot OOM.
/// NEVER touches economic `trust_edges` or `agent_reputation`.
pub struct ExperimentReputationStore {
    entries: DashMap<(String, String), StoredExperimentReputation>,
    matches_by_experiment: DashMap<String, u64>,
    matches_by_experiment_scenario: DashMap<(String, ScenarioId), u64>,
    entry_lru: Mutex<VecDeque<(String, String)>>,
    cohort_lru: Mutex<VecDeque<String>>,
    max_entries: usize,
    max_cohorts: usize,
    persist_hook: Option<ExperimentReputationPersistHook>,
}

impl ExperimentReputationStore {
    pub fn new(persist_hook: Option<ExperimentReputationPersistHook>) -> Self {
        Self::new_with_capacity(
            persist_hook,
            MAX_EXPERIMENT_REPUTATION_ENTRIES,
            MAX_EXPERIMENT_COHORTS,
        )
    }

    pub fn new_with_capacity(
        persist_hook: Option<ExperimentReputationPersistHook>,
        max_entries: usize,
        max_cohorts: usize,
    ) -> Self {
        let cap_entries = max_entries.max(1);
        let cap_cohorts = max_cohorts.max(1);
        Self {
            entries: DashMap::new(),
            matches_by_experiment: DashMap::new(),
            matches_by_experiment_scenario: DashMap::new(),
            entry_lru: Mutex::new(VecDeque::with_capacity(cap_entries.min(256))),
            cohort_lru: Mutex::new(VecDeque::with_capacity(cap_cohorts.min(128))),
            max_entries: cap_entries,
            max_cohorts: cap_cohorts,
            persist_hook,
        }
    }

    /// Update cohort LRU recency and evict oldest cohorts past `max_cohorts`.
    /// MUST be called only after dropping all `DashMap` shard locks.
    fn touch_cohort_and_evict(&self, experiment_id: &str) {
        let evicted_cohorts: Vec<String> = {
            let mut order = self.cohort_lru.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = order.iter().position(|c| c == experiment_id) {
                order.remove(pos);
            }
            order.push_back(experiment_id.to_string());
            let mut evicted = Vec::new();
            while order.len() > self.max_cohorts {
                if let Some(oldest) = order.pop_front() {
                    evicted.push(oldest);
                }
            }
            evicted
        };
        if evicted_cohorts.is_empty() {
            return;
        }
        for cohort in &evicted_cohorts {
            self.matches_by_experiment.remove(cohort);
            for sc in ScenarioId::ALL {
                self.matches_by_experiment_scenario
                    .remove(&(cohort.clone(), sc));
            }
        }
        let keys_to_remove: Vec<(String, String)> = {
            let mut entry_order = self.entry_lru.lock().unwrap_or_else(|e| e.into_inner());
            let mut removed = Vec::new();
            entry_order.retain(|k| {
                if evicted_cohorts.iter().any(|c| c == &k.0) {
                    removed.push(k.clone());
                    false
                } else {
                    true
                }
            });
            removed
        };
        for key in keys_to_remove {
            self.entries.remove(&key);
        }
    }

    /// Update entry LRU recency and evict oldest entries past `max_entries`.
    /// MUST be called only after dropping all `DashMap` shard locks.
    fn touch_entry_and_evict(&self, key: (String, String)) {
        let evicted: Vec<(String, String)> = {
            let mut order = self.entry_lru.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = order.iter().position(|k| *k == key) {
                order.remove(pos);
            }
            order.push_back(key);
            let mut to_remove = Vec::new();
            while order.len() > self.max_entries {
                if let Some(oldest) = order.pop_front() {
                    to_remove.push(oldest);
                }
            }
            to_remove
        };
        for oldest in evicted {
            self.entries.remove(&oldest);
        }
    }

    fn touch_existing_entry(&self, key: &(String, String)) {
        let mut order = self.entry_lru.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = order.iter().position(|k| k == key) {
            if let Some(existing) = order.remove(pos) {
                order.push_back(existing);
            }
        }
    }

    pub fn entry_len(&self) -> usize {
        self.entries.len()
    }

    pub fn cohort_len(&self) -> usize {
        self.matches_by_experiment.len()
    }

    /// Hydrate persisted cohort Standing Ledger entries from Firestore on
    /// startup, restoring both per-actor standing and `matches_by_experiment`.
    pub fn hydrate_entries(&self, entries: Vec<StoredExperimentReputation>) {
        let mut cohort_ids = std::collections::BTreeSet::new();
        for entry in entries {
            let key = (entry.experiment_id.clone(), entry.actor_key.clone());
            cohort_ids.insert(entry.experiment_id.clone());
            self.entries.insert(key.clone(), entry);
            self.touch_entry_and_evict(key);
        }
        for cohort_id in cohort_ids {
            let mut sum_matches: u64 = 0;
            let mut max_matches: u64 = 0;
            let mut sc_sum: BTreeMap<ScenarioId, u64> = BTreeMap::new();
            let mut sc_max: BTreeMap<ScenarioId, u64> = BTreeMap::new();
            for item in self.entries.iter() {
                if item.key().0 == cohort_id {
                    let m = item.value().overall.matches_played;
                    sum_matches = sum_matches.saturating_add(m);
                    if m > max_matches {
                        max_matches = m;
                    }
                    for (&sc, counters) in &item.value().by_scenario {
                        let sm = counters.matches_played;
                        *sc_sum.entry(sc).or_insert(0) =
                            sc_sum.get(&sc).copied().unwrap_or(0).saturating_add(sm);
                        sc_max
                            .entry(sc)
                            .and_modify(|v| *v = (*v).max(sm))
                            .or_insert(sm);
                    }
                }
            }
            let restored = if max_matches == 0 {
                0
            } else {
                (sum_matches / 4).max(max_matches)
            };
            self.matches_by_experiment
                .entry(cohort_id.clone())
                .and_modify(|v| *v = (*v).max(restored))
                .or_insert(restored);
            for (sc, sum) in sc_sum {
                let mx = sc_max.get(&sc).copied().unwrap_or(0);
                let sc_restored = if mx == 0 { 0 } else { (sum / 4).max(mx) };
                self.matches_by_experiment_scenario
                    .entry((cohort_id.clone(), sc))
                    .and_modify(|v| *v = (*v).max(sc_restored))
                    .or_insert(sc_restored);
            }
            self.touch_cohort_and_evict(&cohort_id);
        }
    }

    /// Hydrate historical per-experiment reputation docs loaded from Firestore
    /// (`mp_experiment_reputation`) on startup (`GAM-06`). Merge-safe against any
    /// live match that completed before async hydration finished.
    pub fn hydrate_from_stored(&self, entries: Vec<StoredExperimentReputation>) -> usize {
        let mut hydrated = 0usize;
        let mut seat_matches_by_exp: BTreeMap<String, u64> = BTreeMap::new();
        let mut seat_matches_by_exp_scenario: BTreeMap<(String, ScenarioId), u64> = BTreeMap::new();
        for stored in entries {
            if stored.experiment_id.trim().is_empty() || stored.actor_key.trim().is_empty() {
                continue;
            }
            hydrated += 1;
            let exp_id = stored.experiment_id.clone();
            *seat_matches_by_exp.entry(exp_id.clone()).or_insert(0) = seat_matches_by_exp
                .get(&exp_id)
                .copied()
                .unwrap_or(0)
                .saturating_add(stored.overall.matches_played);
            for (&sc, counters) in &stored.by_scenario {
                if counters.matches_played > 0 {
                    let sc_key = (exp_id.clone(), sc);
                    *seat_matches_by_exp_scenario
                        .entry(sc_key.clone())
                        .or_insert(0) = seat_matches_by_exp_scenario
                        .get(&sc_key)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(counters.matches_played);
                }
            }
            let key = (exp_id.clone(), stored.actor_key.clone());
            let merged_to_persist = match self.entries.entry(key.clone()) {
                dashmap::mapref::entry::Entry::Vacant(slot) => {
                    slot.insert(stored);
                    None
                }
                dashmap::mapref::entry::Entry::Occupied(mut existing) => {
                    let cur = existing.get_mut();
                    cur.overall.merge_from(&stored.overall);
                    for (scenario, counters) in &stored.by_scenario {
                        cur.by_scenario
                            .entry(*scenario)
                            .or_default()
                            .merge_from(counters);
                    }
                    Some(cur.clone())
                }
            };
            self.touch_entry_and_evict(key);
            if let (Some(snapshot), Some(ref hook)) = (merged_to_persist, &self.persist_hook) {
                let doc_id = Self::doc_id(&exp_id, &snapshot.actor_key);
                hook(doc_id, snapshot);
            }
        }
        for (exp_id, seat_matches) in seat_matches_by_exp {
            if seat_matches > 0 {
                {
                    let mut total = self
                        .matches_by_experiment
                        .entry(exp_id.clone())
                        .or_insert(0);
                    *total = total.saturating_add(seat_matches.div_ceil(4));
                }
                self.touch_cohort_and_evict(&exp_id);
            }
        }
        for ((exp_id, sc), seat_matches) in seat_matches_by_exp_scenario {
            let delta = seat_matches.div_ceil(4);
            self.matches_by_experiment_scenario
                .entry((exp_id, sc))
                .and_modify(|v| *v = v.saturating_add(delta))
                .or_insert(delta);
        }
        hydrated
    }

    /// Return a cloned raw stored snapshot for `(experiment_id, actor_key)` if present in RAM.
    pub fn get_stored(
        &self,
        experiment_id: &str,
        actor_key: &str,
    ) -> Option<StoredExperimentReputation> {
        let key = (experiment_id.to_string(), actor_key.to_string());
        self.entries.get(&key).map(|e| e.value().clone())
    }

    /// Merge a lazily loaded historical Firestore cohort doc into the in-memory `DashMap`
    /// entry WITHOUT invoking `persist_hook`, returning the merged snapshot (`E2-7`).
    pub fn merge_historical_without_hook(
        &self,
        stored: StoredExperimentReputation,
    ) -> StoredExperimentReputation {
        let exp_id = stored.experiment_id.clone();
        let added_matches = stored.overall.matches_played;
        let added_by_scenario: Vec<(ScenarioId, u64)> = stored
            .by_scenario
            .iter()
            .filter(|(_, c)| c.matches_played > 0)
            .map(|(&sc, c)| (sc, c.matches_played))
            .collect();
        let key = (exp_id.clone(), stored.actor_key.clone());
        let merged = match self.entries.entry(key.clone()) {
            dashmap::mapref::entry::Entry::Vacant(slot) => {
                slot.insert(stored.clone());
                stored
            }
            dashmap::mapref::entry::Entry::Occupied(mut existing) => {
                let cur = existing.get_mut();
                cur.overall.merge_from(&stored.overall);
                for (scenario, counters) in &stored.by_scenario {
                    cur.by_scenario
                        .entry(*scenario)
                        .or_default()
                        .merge_from(counters);
                }
                cur.clone()
            }
        };
        self.touch_entry_and_evict(key);
        if added_matches > 0 {
            {
                let mut total = self
                    .matches_by_experiment
                    .entry(exp_id.clone())
                    .or_insert(0);
                *total = total.saturating_add(added_matches.div_ceil(4));
            }
            self.touch_cohort_and_evict(&exp_id);
        }
        for (sc, seat_matches) in added_by_scenario {
            let delta = seat_matches.div_ceil(4);
            self.matches_by_experiment_scenario
                .entry((exp_id.clone(), sc))
                .and_modify(|v| *v = v.saturating_add(delta))
                .or_insert(delta);
        }
        merged
    }

    pub fn doc_id(experiment_id: &str, actor_key: &str) -> String {
        format!("{experiment_id}__{}", firestore_profile_doc_id(actor_key))
    }

    pub fn get_signal(&self, experiment_id: &str, actor_key: &str) -> SeatReputationSignal {
        let key = (experiment_id.to_string(), actor_key.to_string());
        let found = self
            .entries
            .get(&key)
            .map(|entry| entry.value().to_signal());
        if let Some(signal) = found {
            self.touch_existing_entry(&key);
            return signal;
        }
        SeatReputationSignal {
            source: "experiment_ledger".to_string(),
            experiment_id: Some(experiment_id.to_string()),
            tier: None,
            rank_normalized: None,
            settlements_received: None,
            matches_played: Some(0),
            cooperation_rate: None,
            promise_kept_rate: None,
            betrayal_count: Some(0),
        }
    }

    pub fn record_completed_match(
        &self,
        experiment_id: &str,
        scenario: ScenarioId,
        seats: &[MatchSeatIdentity],
        rounds: &[RoundBehaviorRecord],
    ) {
        self.record_completed_match_with_horizon(
            experiment_id,
            scenario,
            seats,
            rounds,
            rounds.len() as u8,
        );
    }

    pub fn record_completed_match_with_horizon(
        &self,
        experiment_id: &str,
        scenario: ScenarioId,
        seats: &[MatchSeatIdentity],
        rounds: &[RoundBehaviorRecord],
        max_rounds: u8,
    ) {
        if rounds.is_empty() {
            return;
        }
        let deltas =
            compute_match_behavior_deltas_with_horizon(scenario, seats, rounds, max_rounds);
        if deltas.is_empty() {
            return;
        }
        let now = Utc::now().to_rfc3339();
        {
            *self
                .matches_by_experiment
                .entry(experiment_id.to_string())
                .or_insert(0) += 1;
        }
        {
            *self
                .matches_by_experiment_scenario
                .entry((experiment_id.to_string(), scenario))
                .or_insert(0) += 1;
        }
        self.touch_cohort_and_evict(experiment_id);

        for seat_id in seats {
            let Some(delta) = deltas.get(&seat_id.seat) else {
                continue;
            };
            let key = (experiment_id.to_string(), seat_id.actor_key.clone());
            let mut entry =
                self.entries
                    .entry(key.clone())
                    .or_insert_with(|| StoredExperimentReputation {
                        experiment_id: experiment_id.to_string(),
                        actor_key: seat_id.actor_key.clone(),
                        display_label: seat_id.display_label.clone(),
                        actor_kind: seat_id.actor_kind.clone(),
                        overall: BehaviorCounters::default(),
                        by_scenario: BTreeMap::new(),
                        per_match_coop_history: VecDeque::new(),
                        per_match_betrayal_history: VecDeque::new(),
                        updated_at: now.clone(),
                    });
            entry.overall.merge_from(delta);
            entry
                .by_scenario
                .entry(scenario)
                .or_default()
                .merge_from(delta);
            let StoredExperimentReputation {
                per_match_coop_history,
                per_match_betrayal_history,
                ..
            } = &mut *entry;
            push_match_history(per_match_coop_history, per_match_betrayal_history, delta);
            entry.updated_at = now.clone();
            let snapshot = entry.clone();
            drop(entry);
            self.touch_entry_and_evict(key);

            if let Some(ref hook) = self.persist_hook {
                let doc_id = Self::doc_id(experiment_id, &snapshot.actor_key);
                hook(doc_id, snapshot);
            }
        }
    }

    pub fn snapshot_experiment(&self, experiment_id: &str) -> BehaviorIndexResponse {
        self.snapshot_experiment_for_scenario(experiment_id, None)
    }

    pub fn snapshot_experiment_for_scenario(
        &self,
        experiment_id: &str,
        scenario: Option<ScenarioId>,
    ) -> BehaviorIndexResponse {
        let mut profiles: Vec<AgentBehaviorProfile> = self
            .entries
            .iter()
            .filter(|e| e.key().0 == experiment_id)
            .map(|e| e.value().to_public())
            .filter(|p| scenario.is_none_or(|sc| p.by_scenario.contains_key(&sc)))
            .collect();
        match scenario {
            Some(sc) => {
                profiles.sort_by(|a, b| {
                    let am = a
                        .by_scenario
                        .get(&sc)
                        .map(|s| s.matches_played)
                        .unwrap_or(0);
                    let bm = b
                        .by_scenario
                        .get(&sc)
                        .map(|s| s.matches_played)
                        .unwrap_or(0);
                    bm.cmp(&am).then_with(|| a.actor_key.cmp(&b.actor_key))
                });
            }
            None => {
                profiles.sort_by(|a, b| {
                    b.matches_played
                        .cmp(&a.matches_played)
                        .then_with(|| a.actor_key.cmp(&b.actor_key))
                });
            }
        }
        let total_matches = self
            .matches_by_experiment
            .get(experiment_id)
            .map(|v| *v.value())
            .unwrap_or(0);
        let scenario_matches_recorded = scenario.map(|sc| {
            let tracked = self
                .matches_by_experiment_scenario
                .get(&(experiment_id.to_string(), sc))
                .map(|v| *v.value())
                .unwrap_or(0);
            if tracked > 0 {
                tracked
            } else {
                profiles
                    .iter()
                    .filter_map(|p| p.by_scenario.get(&sc).map(|s| s.matches_played))
                    .sum::<u64>()
                    .div_ceil(4)
            }
        });
        BehaviorIndexResponse {
            profiles,
            total_matches_recorded: total_matches,
            scenario_matches_recorded,
            updated_at: Utc::now().to_rfc3339(),
        }
    }
}

#[cfg(test)]
mod hydration_tests {
    use super::*;

    fn sample_counters(matches_played: u64, rounds: u64, coop: u64) -> BehaviorCounters {
        BehaviorCounters {
            matches_played,
            rounds_played: rounds,
            coop_decisions: coop,
            total_decisions: rounds,
            ..BehaviorCounters::default()
        }
    }

    #[test]
    fn behavior_store_hydrates_and_merges_without_overwriting_historical_counts() {
        let persisted = Arc::new(Mutex::new(Vec::<(String, StoredBehaviorProfile)>::new()));
        let persisted_clone = Arc::clone(&persisted);
        let hook: BehaviorPersistHook = Arc::new(move |id, doc| {
            persisted_clone.lock().unwrap().push((id, doc));
        });
        let store = BehaviorStore::new(Some(hook));

        // 1. Live match completes before async hydration finishes (1 match).
        let seats = vec![MatchSeatIdentity {
            seat: SeatAlias::Cobalt,
            actor_key: "wallet:alice".to_string(),
            display_label: "Alice".to_string(),
            actor_kind: "human".to_string(),
            total_score: 100,
        }];
        let rounds = vec![RoundBehaviorRecord {
            round: 1,
            actions: BTreeMap::from([(
                SeatAlias::Cobalt,
                TableCommitAction::StagHunt {
                    choice: StagChoice::Stag,
                },
            )]),
            promise_signals: BTreeMap::new(),
            promise_statuses: BTreeMap::new(),
        }];
        store.record_completed_match(ScenarioId::StagHunt, false, &seats, &rounds);
        assert_eq!(store.get_profile("wallet:alice").unwrap().matches_played, 1);

        // 2. Startup hydration returns 12 historical matches for Alice + 8 for Bob.
        let mut alice_by_scen = BTreeMap::new();
        alice_by_scen.insert(ScenarioId::StagHunt, sample_counters(12, 60, 48));
        let hydrated = store.hydrate_from_stored(vec![
            StoredBehaviorProfile {
                actor_key: "wallet:alice".to_string(),
                display_label: "Alice".to_string(),
                actor_kind: "human".to_string(),
                overall: sample_counters(12, 60, 48),
                by_scenario: alice_by_scen,
                per_match_coop_history: VecDeque::new(),
                per_match_betrayal_history: VecDeque::new(),
                updated_at: "2026-12-09T00:00:00Z".to_string(),
            },
            StoredBehaviorProfile {
                actor_key: "wallet:bob".to_string(),
                display_label: "Bob".to_string(),
                actor_kind: "external_mcp".to_string(),
                overall: sample_counters(8, 40, 20),
                by_scenario: BTreeMap::new(),
                per_match_coop_history: VecDeque::new(),
                per_match_betrayal_history: VecDeque::new(),
                updated_at: "2026-12-09T00:00:00Z".to_string(),
            },
        ]);
        assert_eq!(hydrated, 2);
        // Alice merges 1 + 12 = 13 matches (re-persisted!), Bob inserted cleanly without spurious write.
        assert_eq!(
            store.get_profile("wallet:alice").unwrap().matches_played,
            13
        );
        assert_eq!(store.get_profile("wallet:bob").unwrap().matches_played, 8);
        let writes = persisted.lock().unwrap();
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[1].1.overall.matches_played, 13);
    }

    #[test]
    fn experiment_reputation_store_hydrates_and_merges_per_experiment() {
        let store = ExperimentReputationStore::new(None);
        let hydrated = store.hydrate_from_stored(vec![StoredExperimentReputation {
            experiment_id: "exp_alpha".to_string(),
            actor_key: "wallet:carol".to_string(),
            display_label: "Carol".to_string(),
            actor_kind: "external_mcp".to_string(),
            overall: sample_counters(5, 25, 20),
            by_scenario: BTreeMap::new(),
            per_match_coop_history: VecDeque::new(),
            per_match_betrayal_history: VecDeque::new(),
            updated_at: "2026-12-09T00:00:00Z".to_string(),
        }]);
        assert_eq!(hydrated, 1);
        let sig = store.get_signal("exp_alpha", "wallet:carol");
        assert_eq!(sig.matches_played, Some(5));
        let snap = store.snapshot_experiment("exp_alpha");
        assert_eq!(snap.total_matches_recorded, 2);
        assert_eq!(snap.profiles.len(), 1);
    }

    #[test]
    fn med10_behavior_and_experiment_stores_enforce_lru_eviction_caps() {
        let rounds = vec![RoundBehaviorRecord {
            round: 1,
            actions: BTreeMap::from([(
                SeatAlias::Cobalt,
                TableCommitAction::StagHunt {
                    choice: StagChoice::Stag,
                },
            )]),
            promise_signals: BTreeMap::new(),
            promise_statuses: BTreeMap::new(),
        }];

        // BehaviorStore caps at 3 profiles and evicts the least-recently-used actor.
        let bstore = BehaviorStore::new_with_capacity(None, 3);
        for name in ["a", "b", "c"] {
            let seats = vec![MatchSeatIdentity {
                seat: SeatAlias::Cobalt,
                actor_key: format!("mcp:{name}"),
                display_label: name.to_string(),
                actor_kind: "mcp_agent".to_string(),
                total_score: 50,
            }];
            bstore.record_completed_match(ScenarioId::StagHunt, false, &seats, &rounds);
        }
        assert_eq!(bstore.len(), 3);
        // Touch "a" via read so "b" becomes the LRU entry.
        assert!(bstore.get_profile("mcp:a").is_some());
        let d_seats = vec![MatchSeatIdentity {
            seat: SeatAlias::Cobalt,
            actor_key: "mcp:d".to_string(),
            display_label: "d".to_string(),
            actor_kind: "mcp_agent".to_string(),
            total_score: 50,
        }];
        bstore.record_completed_match(ScenarioId::StagHunt, false, &d_seats, &rounds);
        assert_eq!(bstore.len(), 3);
        assert!(
            bstore.get_profile("mcp:b").is_none(),
            "LRU entry 'b' must be evicted"
        );
        assert!(bstore.get_profile("mcp:a").is_some());
        assert!(bstore.get_profile("mcp:c").is_some());
        assert!(bstore.get_profile("mcp:d").is_some());

        // ExperimentReputationStore enforces BOTH max_entries and max_cohorts caps.
        let estore = ExperimentReputationStore::new_with_capacity(None, 3, 2);
        for (cohort, actor) in [("c1", "w1"), ("c1", "w2"), ("c2", "w3")] {
            let seats = vec![MatchSeatIdentity {
                seat: SeatAlias::Cobalt,
                actor_key: format!("mcp:{actor}"),
                display_label: actor.to_string(),
                actor_kind: "mcp_agent".to_string(),
                total_score: 50,
            }];
            estore.record_completed_match(cohort, ScenarioId::StagHunt, &seats, &rounds);
        }
        assert_eq!(estore.entry_len(), 3);
        assert_eq!(estore.cohort_len(), 2);

        // Adding cohort c3 evicts oldest cohort c1 AND its entries (w1, w2).
        let c3_seats = vec![MatchSeatIdentity {
            seat: SeatAlias::Cobalt,
            actor_key: "mcp:w4".to_string(),
            display_label: "w4".to_string(),
            actor_kind: "mcp_agent".to_string(),
            total_score: 50,
        }];
        estore.record_completed_match("c3", ScenarioId::StagHunt, &c3_seats, &rounds);
        assert_eq!(estore.cohort_len(), 2);
        assert_eq!(estore.snapshot_experiment("c1").total_matches_recorded, 0);
        assert!(estore.snapshot_experiment("c1").profiles.is_empty());
        assert_eq!(estore.snapshot_experiment("c2").profiles.len(), 1);
        assert_eq!(estore.snapshot_experiment("c3").profiles.len(), 1);
    }

    #[test]
    fn audit_p1_wilson_ci_95_and_sample_sufficient_behave_accurately() {
        assert_eq!(wilson_ci_95(0, 0), None);
        let mid = wilson_ci_95(5, 10).expect("5/10 CI");
        assert!(mid[0] > 0.20 && mid[0] < 0.27, "low bound: {}", mid[0]);
        assert!(mid[1] > 0.73 && mid[1] < 0.80, "high bound: {}", mid[1]);
        let perfect = wilson_ci_95(10, 10).expect("10/10 CI");
        assert!(perfect[0] > 0.70 && perfect[0] < 0.75);
        assert!((perfect[1] - 1.0).abs() < 1e-6);

        let rounds = vec![RoundBehaviorRecord {
            round: 1,
            actions: BTreeMap::from([(
                SeatAlias::Cobalt,
                TableCommitAction::StagHunt {
                    choice: StagChoice::Stag,
                },
            )]),
            promise_signals: BTreeMap::from([(SeatAlias::Cobalt, PromiseSignal::Cooperate)]),
            promise_statuses: BTreeMap::from([(SeatAlias::Cobalt, PromiseStatus::Kept)]),
        }];
        let seats = vec![MatchSeatIdentity {
            seat: SeatAlias::Cobalt,
            actor_key: "mcp:wilson-bot".to_string(),
            display_label: "Wilson Bot".to_string(),
            actor_kind: "mcp_agent".to_string(),
            total_score: 60,
        }];
        let store = BehaviorStore::new(None);
        for _ in 0..(MIN_BEHAVIOR_INDEX_MATCHES - 1) {
            store.record_completed_match(ScenarioId::StagHunt, false, &seats, &rounds);
        }
        let low_n = store.get_profile("mcp:wilson-bot").unwrap();
        assert_eq!(low_n.sample_sufficient, Some(false));
        assert_eq!(low_n.total_decisions, Some(MIN_BEHAVIOR_INDEX_MATCHES - 1));
        assert_eq!(low_n.coop_promises, Some(MIN_BEHAVIOR_INDEX_MATCHES - 1));
        assert!(low_n.coop_ci_95.is_some());
        assert!(low_n.promise_deception_ci_95.is_some());

        store.record_completed_match(ScenarioId::StagHunt, false, &seats, &rounds);
        let sufficient = store.get_profile("mcp:wilson-bot").unwrap();
        assert_eq!(sufficient.sample_sufficient, Some(true));
        let slice = sufficient.by_scenario.get(&ScenarioId::StagHunt).unwrap();
        assert_eq!(slice.sample_sufficient, Some(true));
        assert!(slice.coop_ci_95.is_some());
    }
}
