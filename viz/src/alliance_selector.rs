#![allow(warnings)]

//Claude VibeTranslated from Vihan's python

//! Port of the "MILP Alliance Selector" from the Python Tkinter app.
//!
//! Same data path and same math as the original:
//!   * pulls `/event/{id}/rankings` and `/event/{id}/oprs` from The Blue Alliance
//!     (auth key from the `TBA` env var, exactly like `main.rs` / the Python
//!     `config.TBA_API_KEY`);
//!   * standardizes OPR and DPR into z-scores against the mean/std of every team
//!     at the event;
//!   * the captain's pool is every team ranked *behind* the captain;
//!   * first pick maximizes  `0.5*opr_z + 0.1*dpr_z`
//!     second pick minimizes `0.1*opr_z + 0.5*dpr_z`, and the two picks must be
//!     different teams.
//!
//! Added on top: [`predict_captain_pick`] returns the single team the captain
//! actually calls. It scores candidates with the same first-pick objective but,
//! instead of always taking the paper-best robot, samples from a softmax over
//! the scores so an upset lands a sensible fraction of the time — about the
//! noise level of real FRC alliance selection.

use std::collections::{HashMap, HashSet};
use std::env;

const BASE_URL: &str = "https://www.thebluealliance.com/api/v3";

// first / second pick weights, copied verbatim from the Python source
const W1_OPR: f64 = 0.5;
const W1_DPR: f64 = 0.1;
const W1_RANK: f64 = 0.0;
const W2_OPR: f64 = 0.1;
const W2_DPR: f64 = 0.5;
const W2_RANK: f64 = 0.0;

// Softmax temperature for `predict_captain_pick`. Lower = closer to always
// taking the top robot; higher = more chaos. 0.55 keeps the best pick a clear
// favorite while still letting an upset through a sensible fraction of the time.
const PICK_TEMPERATURE: f64 = 0.55;

type BoxErr = Box<dyn std::error::Error>;

/// Everything the optimizer needs about one candidate team.
#[derive(Clone, Debug)]
struct Scored {
    team_number: usize,
    rank: u32,
    opr_raw: f64,
    opr_z: f64,
    dpr_z: f64,
}

/// The two picks plus the Python "COMBINED ALLIANCE EXPECTED SCORE" readout.
#[derive(Clone, Debug)]
pub struct OptimalAlliance {
    pub captain: usize,
    pub first_pick: usize,
    pub second_pick: usize,
    pub combined_expected_score: i64,
}

// --- TBA data --------------------------------------------------------------

/// Fetched + standardized event data, mirroring the Python `load_data` step.
#[derive(Clone)]
struct EventData {
    /// team number -> rank
    rank: HashMap<usize, u32>,
    /// team number -> raw OPR
    opr: HashMap<usize, f64>,
    /// team number -> raw DPR
    dpr: HashMap<usize, f64>,
    m_opr: f64,
    s_opr: f64,
    m_dpr: f64,
    s_dpr: f64,
}

fn tba_key() -> Result<String, BoxErr> {
    Ok(env::var("TBA").map_err(|_| "Missing TBA env var")?)
}

fn frc_num(key: &str) -> Option<usize> {
    key.strip_prefix("frc")?.parse().ok()
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / xs.len() as f64 }
}

/// Population std with the Python guard: anything below 1e-6 becomes 1.0 so the
/// z-score division can't blow up.
fn std_guarded(xs: &[f64], m: f64) -> f64 {
    if xs.is_empty() {
        return 1.0;
    }
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64;
    let s = var.sqrt();
    if s > 1e-6 { s } else { 1.0 }
}

impl EventData {
    /// Cached wrapper around [`EventData::fetch`]. The draft branching calls the
    /// optimizer thousands of times for the same event; without this every call
    /// would hit TBA twice and the run looks like a hang.
    fn load(event_id: &str) -> Result<Self, BoxErr> {
        use std::sync::{Mutex, OnceLock};
        static CACHE: OnceLock<Mutex<HashMap<String, EventData>>> = OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(hit) = cache.lock().unwrap().get(event_id) {
            return Ok(hit.clone());
        }
        let data = Self::fetch(event_id)?;
        cache
            .lock()
            .unwrap()
            .insert(event_id.to_string(), data.clone());
        Ok(data)
    }

    fn fetch(event_id: &str) -> Result<Self, BoxErr> {
        let key = tba_key()?;

        let rank_res: serde_json::Value = ureq::get(&format!("{BASE_URL}/event/{event_id}/rankings"))
            .set("X-TBA-Auth-Key", &key)
            .call()?
            .into_json()?;
        let stats_res: serde_json::Value = ureq::get(&format!("{BASE_URL}/event/{event_id}/oprs"))
            .set("X-TBA-Auth-Key", &key)
            .call()?
            .into_json()?;

        let mut rank = HashMap::new();
        let rankings = rank_res
            .get("rankings")
            .and_then(|v| v.as_array())
            .ok_or("rankings key not found")?;
        for r in rankings {
            let team_key = r.get("team_key").and_then(|v| v.as_str()).ok_or("missing team_key")?;
            let rank_val = r.get("rank").and_then(|v| v.as_u64()).ok_or("missing rank")? as u32;
            if let Some(n) = frc_num(team_key) {
                rank.insert(n, rank_val);
            }
        }

        let parse_map = |obj: Option<&serde_json::Value>| -> HashMap<usize, f64> {
            obj.and_then(|v| v.as_object())
                .map(|m| {
                    m.iter()
                        .filter_map(|(k, v)| Some((frc_num(k)?, v.as_f64().unwrap_or(0.0))))
                        .collect()
                })
                .unwrap_or_default()
        };
        let opr = parse_map(stats_res.get("oprs"));
        let dpr = parse_map(stats_res.get("dprs"));

        // Python standardizes across every value in the oprs / dprs dicts.
        let opr_vals: Vec<f64> = opr.values().copied().collect();
        let dpr_vals: Vec<f64> = dpr.values().copied().collect();
        let m_opr = mean(&opr_vals);
        let m_dpr = mean(&dpr_vals);
        let s_opr = std_guarded(&opr_vals, m_opr);
        let s_dpr = std_guarded(&dpr_vals, m_dpr);

        Ok(EventData { rank, opr, dpr, m_opr, s_opr, m_dpr, s_dpr })
    }

    fn scored(&self, team_number: usize) -> Option<Scored> {
        let rank = *self.rank.get(&team_number)?;
        let opr_raw = self.opr.get(&team_number).copied().unwrap_or(0.0);
        let dpr_raw = self.dpr.get(&team_number).copied().unwrap_or(0.0);
        Some(Scored {
            team_number,
            rank,
            opr_raw,
            opr_z: (opr_raw - self.m_opr) / self.s_opr,
            dpr_z: (dpr_raw - self.m_dpr) / self.s_dpr,
        })
    }
}

/// Python `pool`: teams that are available, not the captain, and ranked strictly
/// behind the captain.
fn build_pool(
    data: &EventData,
    captain: usize,
    remaining: impl IntoIterator<Item = usize>,
) -> Vec<Scored> {
    let captain_rank = data.rank.get(&captain).copied();
    let Some(captain_rank) = captain_rank else {
        return Vec::new();
    };
    let mut pool: Vec<Scored> = remaining
        .into_iter()
        .filter(|&t| t != captain)
        .filter_map(|t| data.scored(t))
        .filter(|s| s.rank > captain_rank)
        .collect();
    pool.sort_by_key(|s| s.rank); // stable, deterministic ordering
    pool
}

// `milp` minimizes, so pick 1 minimizes the negated first-pick score.
fn cost_pick1(s: &Scored) -> f64 {
    -(W1_OPR * s.opr_z + W1_DPR * s.dpr_z + W1_RANK * s.rank as f64)
}
fn cost_pick2(s: &Scored) -> f64 {
    W2_OPR * s.opr_z + W2_DPR * s.dpr_z + W2_RANK * s.rank as f64
}

/// Exact port of `run_milp`: the first + second pick that minimize the summed
/// cost, subject to the two picks being different teams.
///
/// `remaining` is every team still on the board. Fetches from TBA using the
/// `TBA` env var. Returns `None` when the captain is unranked or has fewer than
/// two legal pool teams (the case the Python surfaces as an error dialog).
pub fn compute_optimal_alliance(
    event_id: &str,
    captain: usize,
    remaining: &[usize],
) -> Result<Option<OptimalAlliance>, BoxErr> {
    let data = EventData::load(event_id)?;
    let pool = build_pool(&data, captain, remaining.iter().copied());
    if pool.len() < 2 {
        return Ok(None);
    }

    // Separable objective + a single "not the same team" constraint: take the
    // best team for each slot; if they collide, bump whichever slot is cheaper
    // to move to its runner-up.
    let mut order1: Vec<usize> = (0..pool.len()).collect();
    order1.sort_by(|&a, &b| cost_pick1(&pool[a]).partial_cmp(&cost_pick1(&pool[b])).unwrap());
    let mut order2: Vec<usize> = (0..pool.len()).collect();
    order2.sort_by(|&a, &b| cost_pick2(&pool[a]).partial_cmp(&cost_pick2(&pool[b])).unwrap());

    let (i1, i2) = if order1[0] != order2[0] {
        (order1[0], order2[0])
    } else {
        let swap_first = cost_pick1(&pool[order1[1]]) - cost_pick1(&pool[order1[0]]);
        let swap_second = cost_pick2(&pool[order2[1]]) - cost_pick2(&pool[order2[0]]);
        if swap_first <= swap_second {
            (order1[1], order2[0])
        } else {
            (order1[0], order2[1])
        }
    };

    let first = &pool[i1];
    let second = &pool[i2];
    let combined = (data.opr.get(&captain).copied().unwrap_or(0.0)
        + first.opr_raw
        + second.opr_raw) as i64;

    Ok(Some(OptimalAlliance {
        captain,
        first_pick: first.team_number,
        second_pick: second.team_number,
        combined_expected_score: combined,
    }))
}

// --- added: noisy single-pick prediction -----------------------------------

/// SplitMix64 — a tiny, dependency-free PRNG.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn clock_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x1234_5678)
        ^ 0xA5A5_A5A5_5A5A_5A5A
}

/// Predict which team `captain` calls off the board.
///
/// `remaining` is every team still unpicked. Uses the same first-pick objective
/// as [`compute_optimal_alliance`], but samples from a softmax over the scores
/// rather than always taking the argmax, so the result carries a realistic
/// amount of alliance-selection noise. Fetches from TBA via the `TBA` env var.
///
/// Returns `None` if the captain is unranked or has no team ranked behind them.
/// Clock-seeded; use [`predict_captain_pick_seeded`] for a reproducible result.
pub fn predict_captain_pick(
    event_id: &str,
    captain: usize,
    remaining: &HashSet<usize>,
) -> Result<Option<usize>, BoxErr> {
    predict_captain_pick_seeded(event_id, captain, remaining, clock_seed())
}

/// Deterministic variant of [`predict_captain_pick`] with an explicit RNG seed.
pub fn predict_captain_pick_seeded(
    event_id: &str,
    captain: usize,
    remaining: &HashSet<usize>,
    seed: u64,
) -> Result<Option<usize>, BoxErr> {
    let data = EventData::load(event_id)?;
    let pool = build_pool(&data, captain, remaining.iter().copied());
    match pool.len() {
        0 => return Ok(None),
        1 => return Ok(Some(pool[0].team_number)),
        _ => {}
    }

    // higher score = more desirable first pick
    let scores: Vec<f64> = pool.iter().map(|s| -cost_pick1(s)).collect();

    // Standardize the scores so the temperature means the same thing regardless
    // of how spread out this event's OPRs happen to be.
    let m = mean(&scores);
    let sd = std_guarded(&scores, m);
    let logits: Vec<f64> = scores.iter().map(|s| (s - m) / sd / PICK_TEMPERATURE).collect();

    let max_logit = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|l| (l - max_logit).exp()).collect();
    let total: f64 = exps.iter().sum();

    let mut rng = SplitMix64(seed);
    let target = rng.next_f64() * total;
    let mut acc = 0.0;
    for (i, e) in exps.iter().enumerate() {
        acc += e;
        if acc >= target {
            return Ok(Some(pool[i].team_number));
        }
    }
    Ok(Some(pool[pool.len() - 1].team_number))
}
