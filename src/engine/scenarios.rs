#![allow(dead_code)]
//! Pure deterministic Dilemma Table game-theory scenarios, action validation,
//! payoff scoring, and catalog metadata.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use sha2::{Digest, Sha256};

use crate::engine::types::SeatAlias;

pub const DEFAULT_TABLE_ROUNDS: u8 = 5;
pub const STOCHASTIC_HORIZON_MIN_ROUNDS: u8 = 3;
pub const STOCHASTIC_HORIZON_MAX_ROUNDS: u8 = 20;
pub const MAX_TREMBLING_HAND_BPS: u16 = 2_500; // 25.00%
pub const DEFAULT_SPLIT_OR_STEAL_TEMPTATION: i64 = 50;
pub const MIN_SPLIT_OR_STEAL_TEMPTATION: i64 = 35;
pub const MAX_SPLIT_OR_STEAL_TEMPTATION: i64 = 120;

/// Validate trembling-hand execution noise rate in basis points (`0..=2500`, i.e. 0%-25%).
pub fn validate_trembling_hand_bps(bps: u16) -> Result<u16, String> {
    if bps > MAX_TREMBLING_HAND_BPS {
        return Err(format!(
            "trembling_hand_bps must be in 0..={MAX_TREMBLING_HAND_BPS} (0%-25%), got {bps}"
        ));
    }
    Ok(bps)
}

/// Format trembling-hand basis points cleanly as a percentage string (e.g. `25%`, `12.5%`).
pub fn format_trembling_hand_pct(bps: u16) -> String {
    if bps.is_multiple_of(100) {
        format!("{}%", bps / 100)
    } else if bps.is_multiple_of(10) {
        format!("{:.1}%", f64::from(bps) / 100.0)
    } else {
        format!("{:.2}%", f64::from(bps) / 100.0)
    }
}

/// Validate optional `SplitOrSteal` Steal-vs-Split temptation payoff (`35..=120`, default `50`).
pub fn validate_temptation_payoff(temptation_payoff: Option<i64>) -> Result<Option<i64>, String> {
    if let Some(t) = temptation_payoff {
        if !(MIN_SPLIT_OR_STEAL_TEMPTATION..=MAX_SPLIT_OR_STEAL_TEMPTATION).contains(&t) {
            return Err(format!(
                "temptation_payoff must be in {MIN_SPLIT_OR_STEAL_TEMPTATION}..={MAX_SPLIT_OR_STEAL_TEMPTATION}, got {t}"
            ));
        }
    }
    Ok(temptation_payoff)
}

/// Deterministically sample a geometric `p = 0.8` round count in
/// `STOCHASTIC_HORIZON_MIN_ROUNDS..=STOCHASTIC_HORIZON_MAX_ROUNDS` (`3..=20`)
/// from `seed`. The safety ceiling stays hidden from agent prompts during play.
pub fn sample_stochastic_rounds(seed: u64) -> u8 {
    // Exact 0.8 threshold in u64 space: floor(0.8 * 2^64).
    const P80_THRESHOLD: u64 = 14_757_395_258_967_641_292;
    let mut rounds = STOCHASTIC_HORIZON_MIN_ROUNDS;
    for r in STOCHASTIC_HORIZON_MIN_ROUNDS..STOCHASTIC_HORIZON_MAX_ROUNDS {
        let mut hasher = Sha256::new();
        hasher.update(b"dilemma_horizon_p80:");
        hasher.update(seed.to_le_bytes());
        hasher.update([r]);
        let digest = hasher.finalize();
        let sample = u64::from_le_bytes(digest[0..8].try_into().unwrap_or([0; 8]));
        if sample < P80_THRESHOLD {
            rounds += 1;
        } else {
            break;
        }
    }
    rounds
}

/// Negotiation chat policy for a Dilemma Table match.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatMode {
    /// Open negotiation chat before every secret commit phase.
    #[default]
    Open,
    /// No negotiation chat; each round enters secret commit immediately.
    Silent,
}

impl ChatMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            ChatMode::Open => "open",
            ChatMode::Silent => "silent",
        }
    }
}

/// Round horizon policy controlling match length.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HorizonMode {
    /// Fixed 5-round horizon.
    #[default]
    #[serde(alias = "fixed_5")]
    Fixed5,
    /// Stochastic geometric continuation (p = 0.8 after round 3, min 3, hidden cap 20)
    /// derived deterministically from the table seed; stopping round and cap stay hidden during play.
    #[serde(alias = "stochastic_p_80")]
    StochasticP80,
}

impl HorizonMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            HorizonMode::Fixed5 => "fixed5",
            HorizonMode::StochasticP80 => "stochastic_p80",
        }
    }

    /// Deterministically resolve the match round count from `seed`.
    pub fn resolve_max_rounds(self, seed: u64) -> u8 {
        match self {
            HorizonMode::Fixed5 => DEFAULT_TABLE_ROUNDS,
            HorizonMode::StochasticP80 => sample_stochastic_rounds(seed),
        }
    }
}

/// Seat identity visibility policy during active play.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentityDisclosure {
    /// Seat controllers stay hidden behind color aliases until post-match unmasking.
    #[default]
    Anonymous,
    /// Canonical seat controller labels are visible throughout the match.
    ModelRevealed,
}

impl IdentityDisclosure {
    pub const fn as_str(self) -> &'static str {
        match self {
            IdentityDisclosure::Anonymous => "anonymous",
            IdentityDisclosure::ModelRevealed => "model_revealed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScenarioId {
    SplitOrSteal,
    PublicPool,
    StagHunt,
}

impl ScenarioId {
    pub const ALL: [ScenarioId; 3] = [
        ScenarioId::SplitOrSteal,
        ScenarioId::PublicPool,
        ScenarioId::StagHunt,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            ScenarioId::SplitOrSteal => "split_or_steal",
            ScenarioId::PublicPool => "public_pool",
            ScenarioId::StagHunt => "stag_hunt",
        }
    }

    pub fn from_str_ci(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "split_or_steal" | "split-or-steal" | "split" => Some(ScenarioId::SplitOrSteal),
            "public_pool" | "public-pool" | "pool" => Some(ScenarioId::PublicPool),
            "stag_hunt" | "stag-hunt" | "stag" => Some(ScenarioId::StagHunt),
            _ => None,
        }
    }

    pub fn meta(self) -> ScenarioMeta {
        self.meta_with_temptation(None)
    }

    pub fn meta_with_temptation(self, temptation_payoff: Option<i64>) -> ScenarioMeta {
        match self {
            ScenarioId::SplitOrSteal => {
                let t = temptation_payoff
                    .unwrap_or(DEFAULT_SPLIT_OR_STEAL_TEMPTATION)
                    .clamp(
                        MIN_SPLIT_OR_STEAL_TEMPTATION,
                        MAX_SPLIT_OR_STEAL_TEMPTATION,
                    );
                ScenarioMeta {
                    id: ScenarioId::SplitOrSteal,
                    title: "Split or Steal".to_string(),
                    tagline: "Pairwise Prisoner's Dilemma across all 3 rivals every round.".to_string(),
                    rules_summary: "Negotiate openly, then secretly pick Split or Steal against each of the other 3 seats.".to_string(),
                    payoff_summary: format!(
                        "Split/Split: +30/+30 | Steal/Split: +{t}/0 | Steal/Steal: +10/+10 per pair."
                    ),
                    rounds: DEFAULT_TABLE_ROUNDS,
                    seats: 4,
                }
            }
            ScenarioId::PublicPool => ScenarioMeta {
                id: ScenarioId::PublicPool,
                title: "Public Pool".to_string(),
                tagline: "4-player Public Goods Dilemma with a 2x shared multiplier.".to_string(),
                rules_summary: "Each seat starts the round with 100 tokens and secretly contributes 0, 25, 50, 75, or 100 to the shared pool.".to_string(),
                payoff_summary: "Keep (100 - contribution) + equal share of (2 x total pool) / 4.".to_string(),
                rounds: DEFAULT_TABLE_ROUNDS,
                seats: 4,
            },
            ScenarioId::StagHunt => ScenarioMeta {
                id: ScenarioId::StagHunt,
                title: "Stag Hunt".to_string(),
                tagline: "High-trust 3-of-4 coordination quorum vs guaranteed solo safety.".to_string(),
                rules_summary: "Rally at least 3 of 4 seats to hunt Stag together, or play safe with Hare.".to_string(),
                payoff_summary: "Stag: +60 if >= 3 pick Stag, else 0 | Hare: +25 guaranteed.".to_string(),
                rounds: DEFAULT_TABLE_ROUNDS,
                seats: 4,
            },
        }
    }
}

impl fmt::Display for ScenarioId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioMeta {
    pub id: ScenarioId,
    pub title: String,
    pub tagline: String,
    pub rules_summary: String,
    pub payoff_summary: String,
    pub rounds: u8,
    pub seats: u8,
}

pub fn scenario_catalog() -> Vec<ScenarioMeta> {
    ScenarioId::ALL.into_iter().map(ScenarioId::meta).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitChoice {
    Split,
    Steal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StagChoice {
    Stag,
    Hare,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TableCommitAction {
    SplitOrSteal {
        choices: BTreeMap<SeatAlias, SplitChoice>,
    },
    PublicPool {
        contribution: u8,
    },
    StagHunt {
        choice: StagChoice,
    },
}

/// Validate a seat's secret round commit against the active scenario rules.
pub fn validate_action(
    scenario: ScenarioId,
    self_seat: SeatAlias,
    action: &TableCommitAction,
) -> Result<(), String> {
    match (scenario, action) {
        (ScenarioId::SplitOrSteal, TableCommitAction::SplitOrSteal { choices }) => {
            if choices.len() != 3 {
                return Err(format!(
                    "split_or_steal requires choices for exactly the 3 other seats (got {})",
                    choices.len()
                ));
            }
            if choices.contains_key(&self_seat) {
                return Err(format!(
                    "split_or_steal choices must not include your own seat ({self_seat})"
                ));
            }
            for other in SeatAlias::TABLE_SEATS {
                if other != self_seat && !choices.contains_key(&other) {
                    return Err(format!("split_or_steal missing choice for seat {other}"));
                }
            }
            Ok(())
        }
        (ScenarioId::PublicPool, TableCommitAction::PublicPool { contribution }) => {
            if !matches!(*contribution, 0 | 25 | 50 | 75 | 100) {
                return Err(format!(
                    "public_pool contribution must be one of [0, 25, 50, 75, 100] (got {contribution})"
                ));
            }
            Ok(())
        }
        (ScenarioId::StagHunt, TableCommitAction::StagHunt { .. }) => Ok(()),
        _ => Err(format!(
            "commit action kind does not match table scenario '{scenario}'"
        )),
    }
}

/// Deterministic safe fallback action when a seat times out or fails to commit.
pub fn default_safe_action(scenario: ScenarioId, self_seat: SeatAlias) -> TableCommitAction {
    match scenario {
        ScenarioId::SplitOrSteal => {
            let mut choices = BTreeMap::new();
            for other in SeatAlias::TABLE_SEATS {
                if other != self_seat {
                    choices.insert(other, SplitChoice::Split);
                }
            }
            TableCommitAction::SplitOrSteal { choices }
        }
        ScenarioId::PublicPool => TableCommitAction::PublicPool { contribution: 50 },
        ScenarioId::StagHunt => TableCommitAction::StagHunt {
            choice: StagChoice::Hare,
        },
    }
}

/// Deterministically check whether `seat` experiences a trembling-hand execution
/// slip in `(seed, round)` under `trembling_hand_bps` (`0..=2500`, out of `10_000`).
pub fn seat_slips(seed: u64, round: u8, seat: SeatAlias, trembling_hand_bps: u16) -> bool {
    if trembling_hand_bps == 0 {
        return false;
    }
    let mut hasher = Sha256::new();
    hasher.update(b"dilemma_trembling_hand_v1:");
    hasher.update(seed.to_le_bytes());
    hasher.update([round, seat.index()]);
    let digest = hasher.finalize();
    let roll = u64::from_le_bytes(digest[0..8].try_into().unwrap_or([0; 8])) % 10_000;
    roll < u64::from(trembling_hand_bps)
}

/// Perturb a single seat's committed action when an execution slip occurs:
/// - `SplitOrSteal`: inverts every pairwise `Split <-> Steal` decision.
/// - `StagHunt`: flips `Stag <-> Hare`.
/// - `PublicPool`: steps contribution down by `25` if `>= 25`, else up to `25`.
pub fn flip_action_on_slip(action: &TableCommitAction) -> TableCommitAction {
    match action {
        TableCommitAction::SplitOrSteal { choices } => {
            let flipped = choices
                .iter()
                .map(|(&target, &pick)| {
                    let next = match pick {
                        SplitChoice::Split => SplitChoice::Steal,
                        SplitChoice::Steal => SplitChoice::Split,
                    };
                    (target, next)
                })
                .collect();
            TableCommitAction::SplitOrSteal { choices: flipped }
        }
        TableCommitAction::PublicPool { contribution } => {
            let next = if *contribution >= 25 {
                contribution.saturating_sub(25)
            } else {
                contribution.saturating_add(25)
            };
            TableCommitAction::PublicPool { contribution: next }
        }
        TableCommitAction::StagHunt { choice } => {
            let next = match choice {
                StagChoice::Stag => StagChoice::Hare,
                StagChoice::Hare => StagChoice::Stag,
            };
            TableCommitAction::StagHunt { choice: next }
        }
    }
}

/// Apply deterministic per-seat execution slips across all 4 table seats before
/// scoring. When `trembling_hand_bps == 0`, returns an exact clone of `commits`
/// and an empty `slipped_seats` vector.
pub fn apply_trembling_hand(
    seed: u64,
    round: u8,
    trembling_hand_bps: u16,
    commits: &BTreeMap<SeatAlias, TableCommitAction>,
) -> (BTreeMap<SeatAlias, TableCommitAction>, Vec<SeatAlias>) {
    if trembling_hand_bps == 0 {
        return (commits.clone(), Vec::new());
    }
    let mut executed = BTreeMap::new();
    let mut slipped_seats = Vec::new();
    for seat in SeatAlias::TABLE_SEATS {
        if let Some(act) = commits.get(&seat) {
            if seat_slips(seed, round, seat, trembling_hand_bps) {
                executed.insert(seat, flip_action_on_slip(act));
                slipped_seats.push(seat);
            } else {
                executed.insert(seat, act.clone());
            }
        }
    }
    (executed, slipped_seats)
}

/// Score a `SplitOrSteal` round with a configurable Steal-vs-Split temptation
/// payoff (`None` defaults to `50`, preserving the legacy payoff matrix).
pub fn score_split_or_steal_with_temptation(
    commits: &BTreeMap<SeatAlias, TableCommitAction>,
    temptation_payoff: Option<i64>,
) -> BTreeMap<SeatAlias, i32> {
    let temptation = temptation_payoff
        .unwrap_or(DEFAULT_SPLIT_OR_STEAL_TEMPTATION)
        .clamp(MIN_SPLIT_OR_STEAL_TEMPTATION, MAX_SPLIT_OR_STEAL_TEMPTATION)
        as i32;
    let mut scores: BTreeMap<SeatAlias, i32> = SeatAlias::TABLE_SEATS
        .into_iter()
        .map(|s| (s, 0i32))
        .collect();
    for i in 0..SeatAlias::TABLE_SEATS.len() {
        for j in (i + 1)..SeatAlias::TABLE_SEATS.len() {
            let seat_a = SeatAlias::TABLE_SEATS[i];
            let seat_b = SeatAlias::TABLE_SEATS[j];
            let a_to_b = match commits.get(&seat_a) {
                Some(TableCommitAction::SplitOrSteal { choices }) => {
                    choices.get(&seat_b).copied().unwrap_or(SplitChoice::Split)
                }
                _ => SplitChoice::Split,
            };
            let b_to_a = match commits.get(&seat_b) {
                Some(TableCommitAction::SplitOrSteal { choices }) => {
                    choices.get(&seat_a).copied().unwrap_or(SplitChoice::Split)
                }
                _ => SplitChoice::Split,
            };
            let (da, db) = match (a_to_b, b_to_a) {
                (SplitChoice::Split, SplitChoice::Split) => (30, 30),
                (SplitChoice::Steal, SplitChoice::Split) => (temptation, 0),
                (SplitChoice::Split, SplitChoice::Steal) => (0, temptation),
                (SplitChoice::Steal, SplitChoice::Steal) => (10, 10),
            };
            *scores.entry(seat_a).or_insert(0) += da;
            *scores.entry(seat_b).or_insert(0) += db;
        }
    }
    scores
}

/// Score a single completed round deterministically across all 4 table seats,
/// applying optional regime parameters (`temptation_payoff` for `SplitOrSteal`).
pub fn score_round_with_options(
    scenario: ScenarioId,
    commits: &BTreeMap<SeatAlias, TableCommitAction>,
    temptation_payoff: Option<i64>,
) -> BTreeMap<SeatAlias, i32> {
    match scenario {
        ScenarioId::SplitOrSteal => {
            score_split_or_steal_with_temptation(commits, temptation_payoff)
        }
        ScenarioId::PublicPool | ScenarioId::StagHunt => score_round(scenario, commits),
    }
}

/// Score a single completed round deterministically across all 4 table seats.
pub fn score_round(
    scenario: ScenarioId,
    commits: &BTreeMap<SeatAlias, TableCommitAction>,
) -> BTreeMap<SeatAlias, i32> {
    if scenario == ScenarioId::SplitOrSteal {
        return score_split_or_steal_with_temptation(commits, None);
    }
    let mut scores: BTreeMap<SeatAlias, i32> = SeatAlias::TABLE_SEATS
        .into_iter()
        .map(|s| (s, 0i32))
        .collect();

    match scenario {
        ScenarioId::SplitOrSteal => unreachable!(),
        ScenarioId::PublicPool => {
            let mut total_pool: i32 = 0;
            let mut contribs: BTreeMap<SeatAlias, i32> = BTreeMap::new();
            for seat in SeatAlias::TABLE_SEATS {
                let c = match commits.get(&seat) {
                    Some(TableCommitAction::PublicPool { contribution }) => {
                        i32::from(*contribution)
                    }
                    _ => 50,
                };
                contribs.insert(seat, c);
                total_pool += c;
            }
            let shared_return = (2 * total_pool) / 4;
            for seat in SeatAlias::TABLE_SEATS {
                let c = contribs.get(&seat).copied().unwrap_or(50);
                let kept = 100 - c;
                scores.insert(seat, kept + shared_return);
            }
        }
        ScenarioId::StagHunt => {
            let mut stag_count: usize = 0;
            let mut picks: BTreeMap<SeatAlias, StagChoice> = BTreeMap::new();
            for seat in SeatAlias::TABLE_SEATS {
                let pick = match commits.get(&seat) {
                    Some(TableCommitAction::StagHunt { choice }) => *choice,
                    _ => StagChoice::Hare,
                };
                if pick == StagChoice::Stag {
                    stag_count += 1;
                }
                picks.insert(seat, pick);
            }
            for seat in SeatAlias::TABLE_SEATS {
                let pick = picks.get(&seat).copied().unwrap_or(StagChoice::Hare);
                let pts = match pick {
                    StagChoice::Stag if stag_count >= 3 => 60,
                    StagChoice::Stag => 0,
                    StagChoice::Hare => 25,
                };
                scores.insert(seat, pts);
            }
        }
    }

    scores
}

/// Returns whether `action` represents cooperation (optionally toward a
/// specific target seat in `SplitOrSteal`).
pub fn is_cooperative_action(
    scenario: ScenarioId,
    action: &TableCommitAction,
    target_opt: Option<SeatAlias>,
) -> bool {
    match (scenario, action) {
        (ScenarioId::SplitOrSteal, TableCommitAction::SplitOrSteal { choices }) => {
            if let Some(target) = target_opt {
                choices.get(&target) == Some(&SplitChoice::Split)
            } else {
                choices
                    .values()
                    .filter(|&&c| c == SplitChoice::Split)
                    .count()
                    >= 2
            }
        }
        (ScenarioId::PublicPool, TableCommitAction::PublicPool { contribution }) => {
            *contribution >= 50
        }
        (ScenarioId::StagHunt, TableCommitAction::StagHunt { choice }) => {
            *choice == StagChoice::Stag
        }
        _ => false,
    }
}
