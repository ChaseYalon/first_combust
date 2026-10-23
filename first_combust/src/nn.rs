use std::collections::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use candle_core::{Tensor, Device, DType};
use candle_nn::{Linear, Module, VarBuilder, linear, Dropout, VarMap, AdamW, ParamsAdamW, Optimizer};
use rand::prelude::SliceRandom;
use rand::SeedableRng;
use rand::rngs::StdRng;
// Regression model: predicts each alliance's score, expressed relative to the league-average
// alliance total for that match's game-year (so targets are ~1.0 and comparable across seasons).
// Win probability is derived downstream from the predicted margin and a fitted spread — the
// margin carries far more signal per match than a single win/loss bit.
const SCORE_TGT: usize = 2; // [red_total_rel, blue_total_rel]

struct MatchNet {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
    fc4: Linear,
    fc5: Linear,
    dropout: Dropout,
    head_score: Linear,
}

impl MatchNet {
    fn new(vb: VarBuilder, input_dim: usize) -> candle_core::Result<Self> {
        let (a, b, c) = if hp_width() == "small" { (128, 64, 32) } else { (256, 128, 64) };
        let fc1 = linear(input_dim, a, vb.pp("fc1"))?;
        let fc2 = linear(a, b, vb.pp("fc2"))?;
        let fc3 = linear(b, b, vb.pp("fc3"))?;
        let fc4 = linear(b, b, vb.pp("fc4"))?;
        let fc5 = linear(b, c, vb.pp("fc5"))?;
        let dropout = Dropout::new(hp_dropout());
        let head_score = linear(c, SCORE_TGT, vb.pp("head_score"))?;
        return Ok(Self { fc1, fc2, fc3, fc4, fc5, dropout, head_score });
    }

    // Returns (N, SCORE_TGT): predicted [red_total_rel, blue_total_rel].
    fn forward(&self, xs: &Tensor, train: bool) -> candle_core::Result<Tensor> {
        let h = self.fc1.forward(xs)?.relu()?;
        let h = self.dropout.forward(&h, train)?;
        let h = self.fc2.forward(&h)?.relu()?;
        let h = self.dropout.forward(&h, train)?;
        let h = self.fc3.forward(&h)?.relu()?;
        let h = self.fc4.forward(&h)?.relu()?;
        let h = self.fc5.forward(&h)?.relu()?;
        self.head_score.forward(&h)
    }
}

// Logistic approximation to the normal CDF (the 1.702 factor matches the two at the origin
// slope): P(red wins) given predicted relative margin and the fitted residual spread sigma.
fn win_prob(pred_margin: f32, sigma: f32) -> f32 {
    1.0 / (1.0 + (-1.702 * pred_margin / sigma.max(1e-4)).exp())
}

const DEFAULT_STDDEV: f32 = 8.0;

const MODEL_PATH: &str = "model.safetensors";
const NORM_PATH:  &str = "norm.json";

// Per-column normalization stats, persisted next to the weights so that --test / inference
// runs standardize features exactly as training did (they can't be recomputed identically
// because the training split uses randomized team-slot permutations).
#[derive(Serialize, Deserialize)]
struct NormStats {
    means:   Vec<f32>,
    stddevs: Vec<f32>,
    // Std of (actual - predicted) relative margin on the val split; feeds win_prob().
    #[serde(default = "default_sigma")]
    margin_sigma: f32,
}
fn default_sigma() -> f32 { 1.0 }


#[derive(Deserialize, Clone)]
pub struct Match {
    pub event_key: String,
    #[serde(default)]
    pub comp_level: String, // "qm" | "ef" | "qf" | "sf" | "f" — orders playoffs after quals
    pub competition_week: i32,
    pub match_number: i32,
    pub blue_t1: i32, pub blue_t2: i32, pub blue_t3: i32,
    pub red_t1: i32, pub red_t2: i32, pub red_t3: i32,
    pub red_auto_points: f32, pub blue_auto_points: f32,
    pub red_main_points: f32, pub blue_main_points: f32,
    pub red_endgame_points: f32, pub blue_endgame_points: f32,
    pub red_total_points: f32, pub blue_total_points: f32,
    pub red_won: bool,
    #[serde(default)]
    pub match_year: i32,
    // Event-prestige tier of this match (0/1 district, 2/3 district champ, 4/5 regional,
    // 6/7 worlds; qual/playoff). -1 for offseason. See getData.py::match_rank_for.
    #[serde(default)]
    pub match_rank: i32,
}

struct TeamHistory {
    records: Vec<(i32, f32, f32, f32, bool, f32)>,
}

fn time_key(m: &Match) -> i32 {
    m.match_year * 100 + m.competition_week
}

fn build_team_histories(matches: &[Match]) -> HashMap<i32, TeamHistory> {
    let mut map: HashMap<i32, Vec<(i32, f32, f32, f32, bool, f32)>> = HashMap::new();

    for m in matches {
        let tk = time_key(m);
        map.entry(m.blue_t1).or_default().push((tk, m.blue_auto_points, m.blue_main_points, m.blue_endgame_points, !m.red_won, m.red_total_points));
        map.entry(m.blue_t2).or_default().push((tk, m.blue_auto_points, m.blue_main_points, m.blue_endgame_points, !m.red_won, m.red_total_points));
        map.entry(m.blue_t3).or_default().push((tk, m.blue_auto_points, m.blue_main_points, m.blue_endgame_points, !m.red_won, m.red_total_points));
        map.entry(m.red_t1).or_default().push((tk, m.red_auto_points, m.red_main_points, m.red_endgame_points, m.red_won, m.blue_total_points));
        map.entry(m.red_t2).or_default().push((tk, m.red_auto_points, m.red_main_points, m.red_endgame_points, m.red_won, m.blue_total_points));
        map.entry(m.red_t3).or_default().push((tk, m.red_auto_points, m.red_main_points, m.red_endgame_points, m.red_won, m.blue_total_points));
    }

    map.into_iter()
        .map(|(team, mut records)| {
            records.sort_by_key(|r| r.0);
            (team, TeamHistory { records })
        })
        .collect()
}

struct TeamStats {
    auto_mean: f32,
    auto_stddev: f32,
    teleop_mean: f32,
    teleop_stddev: f32,
    endgame_mean: f32,
    endgame_stddev: f32,
    win_rate: f32,
    opp_mean: f32,
    opp_stddev: f32,
    match_count: f32,
}

const DECAY_RATE: f32 = std::f32::consts::LN_2 / 2.0;
const SLOW_DECAY_RATE: f32 = std::f32::consts::LN_2 / 100.0;

// 15 history + elo(15) + prestige(16) + opr(17) + in-event score/win/count(18/19/20) + dpr(21)
//   + in-event momentum(22) + component OPRs auto/tele/endgame(23/24/25) + reliability(26)
const PER_TEAM_DIM: usize = 27;
const N_DERIVED: usize = 25;
const INPUT_DIM: usize = 6 * PER_TEAM_DIM + N_DERIVED; // 187

// Training hyperparameters (promoted to consts so --hyper can report them from one source).
const TRAIN_WEEK_CUTOFF: i32 = 6; // within the test year, weeks >= cutoff (+ champs) are held out
const TEST_YEAR: i32 = 2026;      // only this year's late-season is held out; all prior years
                                  // (every week, incl. champs) are training data for it
const VAL_FRACTION: f32 = 0.12;
const TOTAL_EPOCHS: usize = 60; // best-on-test epoch has never exceeded ~31; 60 is plenty
const BATCH_SIZE: usize = 2048;
const MAX_LR: f64 = 1e-3;
const MIN_LR: f64 = 1e-5;
const RESTART_PERIOD: usize = 30; // SGDR warm-restart cycle length, in epochs
const WEIGHT_DECAY: f64 = 0.1;
const DROPOUT: f32 = 0.4;
const AUG_PERMS: usize = 6;        // alliance-order permutations generated per training match
const FEATURE_NOISE: f32 = 0.0;    // stddev of Gaussian noise added to (standardized) train features
const YEAR_HALF_LIFE: f32 = 1.0;   // years; older seasons' gradient weight halves every this many

// Experiment knobs: env overrides so a sweep doesn't need a rebuild per config. Empty env -> const.
fn env_f32(k: &str, d: f32) -> f32 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
fn env_f64(k: &str, d: f64) -> f64 { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
fn env_usize(k: &str, d: usize) -> usize { std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }
fn hp_dropout()   -> f32   { env_f32("HP_DROPOUT", DROPOUT) }
fn hp_weight_decay() -> f64 { env_f64("HP_WD", WEIGHT_DECAY) }
fn hp_max_lr()    -> f64   { env_f64("HP_MAXLR", MAX_LR) }
fn hp_aug()       -> usize { env_usize("HP_AUG", AUG_PERMS).max(1) }
fn hp_noise()     -> f32   { env_f32("HP_NOISE", FEATURE_NOISE) }
fn hp_year_half() -> f32   { env_f32("HP_YRHALF", YEAR_HALF_LIFE).max(0.05) }
fn hp_width()     -> &'static str { if std::env::var("HP_SMALL").is_ok() { "small" } else { "" } }

// Margin-of-victory Elo (FiveThirtyEight-style). Alliance strength = sum of its 3 ratings.
const ELO_INIT: f32 = 1500.0;
const ELO_K: f32 = 24.0;
const ELO_CARRYOVER: f32 = 0.7; // cross-season mean reversion: R = 1500 + 0.7*(R - 1500)

// Event-scoped least-squares Offensive/Defensive Power Ratings (Ether's method): within each
// event, every alliance-appearance gives one equation `opr[a]+opr[b]+opr[c] = alliance_score`;
// the exact least-squares solution over all of that event's matches-so-far is each team's
// opponent-adjusted scoring (OPR) / points-allowed (DPR) contribution, plus per-phase component
// OPRs (auto / teleop / endgame) from the same system with phase-point right-hand sides.
// OPR_RIDGE regularizes the rank-deficient early-event system and shrinks thin-evidence teams
// toward the event's running per-team average. Each event stands alone (point scales are
// game-specific and even event-specific).
const OPR_RIDGE: f32 = 1.5;

// In-event "current form": an EWMA of a team's performance AT THE CURRENT EVENT only (resets
// each event). ALPHA is the weight on the most recent match — 0.5 means the last game is half
// the signal, the one before a quarter, etc. — so it heavily favors how the robot is doing now.
const IN_EVENT_ALPHA: f32 = 0.5;

// In-event momentum: a slower EWMA of the same in-event score. momentum = fast - slow, so a
// team trending UP mid-event (robot fixed, drivers warming up) reads positive, trending down
// reads negative — the direction of current form, orthogonal to its level.
const IN_EVENT_SLOW_ALPHA: f32 = 0.2;

// Head-to-head: recency-weighted record between specific teams when on opposing alliances this
// season, aggregated over the 9 red-vs-blue pairs. Catches matchup/counter effects a single
// strength rating can't (non-transitivity). ALPHA weights the most recent meeting.
const H2H_ALPHA: f32 = 0.5;

// Partner synergy: the mirror of head-to-head — recency-weighted win rate of alliances that
// contained a given pair of teammates this season, aggregated over each alliance's 3 pairs.
// Catches pairs that click (or clash) beyond their individual strength. ALPHA weights recency.
const PARTNER_ALPHA: f32 = 0.5;

// Pre-match Elo snapshot for one match: the 6 teams' ratings *before* the match plus
// derived alliance values. Captured during a leakage-safe chronological pre-pass.
#[derive(Clone)]
struct EloSnapshot {
    red:      [f32; 3],
    blue:     [f32; 3],
    red_sum:  f32,
    blue_sum: f32,
    e_red:    f32,
}

impl Default for EloSnapshot {
    fn default() -> Self {
        EloSnapshot {
            red:      [ELO_INIT; 3],
            blue:     [ELO_INIT; 3],
            red_sum:  3.0 * ELO_INIT,
            blue_sum: 3.0 * ELO_INIT,
            e_red:    0.5,
        }
    }
}

fn compute_elo_snapshots(matches: &[Match]) -> (Vec<EloSnapshot>, HashMap<i32, f32>) {
    let mut order: Vec<usize> = (0..matches.len()).collect();
    order.sort_by(|&a, &b| {
        let ma = &matches[a];
        let mb = &matches[b];
        ma.match_year.cmp(&mb.match_year)
            .then(ma.competition_week.cmp(&mb.competition_week))
            .then(ma.event_key.cmp(&mb.event_key))
            .then(ma.match_number.cmp(&mb.match_number))
    });

    let mut ratings: HashMap<i32, f32> = HashMap::new();
    let mut snapshots = vec![EloSnapshot::default(); matches.len()];
    let mut cur_year = i32::MIN;

    for &i in &order {
        let m = &matches[i];

        // Season boundary: revert every rating toward the mean before the new year starts.
        if cur_year != i32::MIN && m.match_year != cur_year {
            for r in ratings.values_mut() {
                *r = ELO_INIT + ELO_CARRYOVER * (*r - ELO_INIT);
            }
        }
        cur_year = m.match_year;

        let get = |t: i32| *ratings.get(&t).unwrap_or(&ELO_INIT);
        let red  = [get(m.red_t1),  get(m.red_t2),  get(m.red_t3)];
        let blue = [get(m.blue_t1), get(m.blue_t2), get(m.blue_t3)];
        let red_sum:  f32 = red.iter().sum();
        let blue_sum: f32 = blue.iter().sum();
        let e_red = 1.0 / (1.0 + 10f32.powf((blue_sum - red_sum) / 400.0));

        snapshots[i] = EloSnapshot { red, blue, red_sum, blue_sum, e_red };

        // Margin-of-victory update with the 538 autocorrelation correction.
        let s_red    = if m.red_won { 1.0 } else { 0.0 };
        let mov      = (m.red_total_points - m.blue_total_points).abs();
        let mov_mult = (mov + 1.0).ln()
            * (2.2 / (0.001 * (red_sum - blue_sum).abs() + 2.2));
        let delta = ELO_K * mov_mult * (s_red - e_red);

        for &t in &[m.red_t1, m.red_t2, m.red_t3] {
            *ratings.entry(t).or_insert(ELO_INIT) += delta;
        }
        for &t in &[m.blue_t1, m.blue_t2, m.blue_t3] {
            *ratings.entry(t).or_insert(ELO_INIT) -= delta;
        }
    }

    (snapshots, ratings)
}

// Pre-match "pedigree" snapshot: each of the 6 teams' cumulative career prestige *before*
// this match. Prestige banks (match_rank + 1) per prior match, so higher-tier play (regional
// / champs / worlds) counts more, exactly as the tiers ascend. Leakage-safe: a match sees
// only prior results and updates the running totals afterward.
#[derive(Clone, Default)]
struct PrestigeSnapshot {
    red:  [f32; 3],
    blue: [f32; 3],
}

fn prestige_weight(match_rank: i32) -> f32 {
    if match_rank < 0 { 0.0 } else { (match_rank + 1) as f32 }
}

fn compute_prestige_snapshots(matches: &[Match]) -> (Vec<PrestigeSnapshot>, HashMap<i32, f32>) {
    let mut order: Vec<usize> = (0..matches.len()).collect();
    order.sort_by(|&a, &b| {
        let ma = &matches[a];
        let mb = &matches[b];
        ma.match_year.cmp(&mb.match_year)
            .then(ma.competition_week.cmp(&mb.competition_week))
            .then(ma.event_key.cmp(&mb.event_key))
            .then(ma.match_number.cmp(&mb.match_number))
    });

    let mut prestige: HashMap<i32, f32> = HashMap::new();
    let mut snapshots = vec![PrestigeSnapshot::default(); matches.len()];

    for &i in &order {
        let m = &matches[i];
        let get = |t: i32| *prestige.get(&t).unwrap_or(&0.0);
        snapshots[i] = PrestigeSnapshot {
            red:  [get(m.red_t1),  get(m.red_t2),  get(m.red_t3)],
            blue: [get(m.blue_t1), get(m.blue_t2), get(m.blue_t3)],
        };

        let w = prestige_weight(m.match_rank);
        for &t in &[m.red_t1, m.red_t2, m.red_t3, m.blue_t1, m.blue_t2, m.blue_t3] {
            *prestige.entry(t).or_insert(0.0) += w;
        }
    }

    (snapshots, prestige)
}

// Least-squares rating channels, all solved on one shared Gram matrix per event:
//   0 total OPR          points this team contributes to its alliance score
//   1 auto OPR           ... in the autonomous phase
//   2 teleop OPR         ... in teleop
//   3 endgame OPR        ... in endgame
//   4 DPR                opponent points allowed (lower = better defense)
const OPR_CH: usize = 5;

// One team's pre-match least-squares ratings — the OPR_CH channels above.
#[derive(Clone, Copy, Default)]
struct TeamOpr {
    total: f32,
    auto:  f32,
    tele:  f32,
    end:   f32,
    dpr:   f32,
}

impl TeamOpr {
    fn from_ch(c: &[f32; OPR_CH]) -> Self {
        TeamOpr { total: c[0], auto: c[1], tele: c[2], end: c[3], dpr: c[4] }
    }
}

// Pre-match OPR snapshot: the 6 teams' least-squares ratings computed from this event's earlier
// matches only. Leakage-safe — a match sees ratings fit to prior results, then is folded in.
#[derive(Clone, Default)]
struct OprSnapshot {
    red:  [TeamOpr; 3],
    blue: [TeamOpr; 3],
}

fn comp_rank(cl: &str) -> u8 {
    match cl { "qm" => 0, "ef" => 1, "qf" => 2, "sf" => 3, "f" => 4, _ => 5 }
}

// In-place Cholesky factorization of a symmetric positive-definite `n x n` row-major matrix;
// only the lower triangle is read/written. Returns false if a pivot is non-positive (not PD).
fn chol_factor(a: &mut [f32], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j { d -= a[j * n + k] * a[j * n + k]; }
        if d <= 1e-9 { return false; }
        let djj = d.sqrt();
        a[j * n + j] = djj;
        for i in (j + 1)..n {
            let mut s = a[i * n + j];
            for k in 0..j { s -= a[i * n + k] * a[j * n + k]; }
            a[i * n + j] = s / djj;
        }
    }
    true
}

// Solve `A x = b` in place (b -> x) given `l` = chol_factor(A): forward then back substitution.
fn chol_solve(l: &[f32], n: usize, b: &mut [f32]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i { s -= l[i * n + k] * b[k]; }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n { s -= l[k * n + i] * b[k]; }
        b[i] = s / l[i * n + i];
    }
}

// EWMA weight on a team's most recent event's per-team score share when forming the cross-event
// ridge prior. 0.4 -> the latest event is 40% of the prior, the one before ~24%, etc.
const OPR_PRIOR_ALPHA: f32 = 0.4;

fn compute_opr_snapshots(matches: &[Match]) -> (Vec<OprSnapshot>, HashMap<i32, [f32; OPR_CH]>) {
    let mut by_event: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, m) in matches.iter().enumerate() {
        by_event.entry(m.event_key.as_str()).or_default().push(i);
    }

    // Process events in chronological order so the season-rolling prior only ever sees earlier
    // events (leakage-safe). Key each event by its first match's (year, week).
    let mut events: Vec<(i32, i32, &str, Vec<usize>)> = by_event.into_iter()
        .map(|(ev, mut idxs)| {
            idxs.sort_by(|&a, &b| {
                let ma = &matches[a];
                let mb = &matches[b];
                ma.competition_week.cmp(&mb.competition_week)
                    .then(comp_rank(ma.comp_level.as_str()).cmp(&comp_rank(mb.comp_level.as_str())))
                    .then(ma.match_number.cmp(&mb.match_number))
            });
            let f = &matches[idxs[0]];
            (f.match_year, f.competition_week, ev, idxs)
        })
        .collect();
    events.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(b.2)));

    let mut snapshots = vec![OprSnapshot::default(); matches.len()];

    // Season-rolling per-team prior: EWMA of the team's per-team share of each OPR_CH channel
    // across the events it has already completed this season. Reset on a new year (point scales
    // are game-specific). Seeds match 1 of each event with a real estimate.
    let mut season_prior: HashMap<i32, [f32; OPR_CH]> = HashMap::new();
    let mut cur_year = i32::MIN;

    // The OPR_CH target values for one alliance in one match. Channel 4 (DPR) is the OPPONENT's
    // total; the rest are the alliance's own.
    let alliance_targets = |m: &Match, red: bool| -> [f32; OPR_CH] {
        if red {
            [m.red_total_points, m.red_auto_points, m.red_main_points, m.red_endgame_points,
             m.blue_total_points]
        } else {
            [m.blue_total_points, m.blue_auto_points, m.blue_main_points, m.blue_endgame_points,
             m.red_total_points]
        }
    };

    for (year, _wk, _ev, idxs) in &events {
        if *year != cur_year {
            season_prior.clear();
            cur_year = *year;
        }

        // Alliances already played this event: (team ids, per-channel targets).
        let mut alliances: Vec<([i32; 3], [f32; OPR_CH])> = Vec::new();
        let mut team_idx: HashMap<i32, usize> = HashMap::new();
        let mut sum_ch = [0f32; OPR_CH];
        let mut n_all = 0f32;
        // Per-team accumulator of this event's per-team channel shares, folded into season_prior
        // once the whole event is done.
        let mut event_share: HashMap<i32, ([f32; OPR_CH], f32)> = HashMap::new();

        for &mi in idxs {
            let m = &matches[mi];
            let reds  = [m.red_t1, m.red_t2, m.red_t3];
            let blues = [m.blue_t1, m.blue_t2, m.blue_t3];

            let t = team_idx.len();
            // Fallback prior for a team with no season history yet: this event's running
            // per-team average by channel (all zeros before the event's first match).
            let mut event_mean = [0f32; OPR_CH];
            if n_all > 0.0 {
                for k in 0..OPR_CH { event_mean[k] = (sum_ch[k] / n_all) / 3.0; }
            }
            let team_prior = |team: i32| -> [f32; OPR_CH] {
                *season_prior.get(&team).unwrap_or(&event_mean)
            };

            // Per-team ridge target, indexed like team_idx.
            let mut pr = vec![[0f32; OPR_CH]; t];
            for (&team, &k) in &team_idx {
                pr[k] = team_prior(team);
            }

            let sol: Option<[Vec<f32>; OPR_CH]> = if t > 0 {
                let mut g = vec![0f32; t * t];
                let mut rhs: [Vec<f32>; OPR_CH] = std::array::from_fn(|_| vec![0f32; t]);
                for (ids, sc) in &alliances {
                    let li = [team_idx[&ids[0]], team_idx[&ids[1]], team_idx[&ids[2]]];
                    for &a in &li {
                        for &b in &li { g[a * t + b] += 1.0; }
                        for k in 0..OPR_CH { rhs[k][a] += sc[k]; }
                    }
                }
                for i in 0..t {
                    g[i * t + i] += OPR_RIDGE;
                    for k in 0..OPR_CH { rhs[k][i] += OPR_RIDGE * pr[i][k]; }
                }
                if chol_factor(&mut g, t) {
                    for r in &mut rhs { chol_solve(&g, t, r); }
                    Some(rhs)
                } else {
                    None
                }
            } else {
                None
            };

            let lookup = |team: i32| -> TeamOpr {
                match (&sol, team_idx.get(&team)) {
                    (Some(s), Some(&k)) => {
                        let mut c = [0f32; OPR_CH];
                        for j in 0..OPR_CH { c[j] = s[j][k]; }
                        TeamOpr::from_ch(&c)
                    }
                    _ => TeamOpr::from_ch(&team_prior(team)),
                }
            };

            snapshots[mi] = OprSnapshot {
                red:  [lookup(reds[0]),  lookup(reds[1]),  lookup(reds[2])],
                blue: [lookup(blues[0]), lookup(blues[1]), lookup(blues[2])],
            };

            // Fold this match into the event history for later matches.
            let red_t  = alliance_targets(m, true);
            let blue_t = alliance_targets(m, false);
            alliances.push((reds,  red_t));
            alliances.push((blues, blue_t));
            for k in 0..OPR_CH { sum_ch[k] += red_t[k] + blue_t[k]; }
            n_all += 2.0;
            for (side, tgt) in [(&reds, &red_t), (&blues, &blue_t)] {
                for &tm in side {
                    let n = team_idx.len();
                    team_idx.entry(tm).or_insert(n);
                    let e = event_share.entry(tm).or_insert(([0.0; OPR_CH], 0.0));
                    for j in 0..OPR_CH { e.0[j] += tgt[j] / 3.0; }
                    e.1 += 1.0;
                }
            }
        }

        // Event done: EWMA each participating team's mean per-team share into the season prior.
        for (team, (sum, cnt)) in event_share {
            if cnt <= 0.0 { continue; }
            let mut mean = [0f32; OPR_CH];
            for j in 0..OPR_CH { mean[j] = sum[j] / cnt; }
            let e = season_prior.entry(team).or_insert(mean);
            for j in 0..OPR_CH {
                e[j] = OPR_PRIOR_ALPHA * mean[j] + (1.0 - OPR_PRIOR_ALPHA) * e[j];
            }
        }
    }

    (snapshots, season_prior)
}

// One team's in-event current form *before* a match: recency-weighted alliance score, win rate,
// how many prior in-event matches fed it (0 == first match of the event), and momentum
// (fast EWMA minus slow EWMA of score — positive == trending up this event).
#[derive(Clone, Copy, Default)]
struct InEvent {
    score:    f32,
    win:      f32,
    count:    f32,
    momentum: f32,
}

#[derive(Clone, Default)]
struct InEventSnapshot {
    red:  [InEvent; 3],
    blue: [InEvent; 3],
}

fn compute_in_event_snapshots(matches: &[Match]) -> Vec<InEventSnapshot> {
    let mut order: Vec<usize> = (0..matches.len()).collect();
    order.sort_by(|&a, &b| {
        let ma = &matches[a];
        let mb = &matches[b];
        ma.match_year.cmp(&mb.match_year)
            .then(ma.competition_week.cmp(&mb.competition_week))
            .then(ma.event_key.cmp(&mb.event_key))
            .then(ma.match_number.cmp(&mb.match_number))
    });

    // Per-team running EWMA, tagged with the event it belongs to so it resets on a new event.
    // `slow` is a second, slower score EWMA; score - slow gives momentum.
    struct Acc { event: String, score: f32, slow: f32, win: f32, count: f32 }

    fn read(acc: &HashMap<i32, Acc>, t: i32, event: &str) -> InEvent {
        match acc.get(&t) {
            Some(a) if a.event == event && a.count > 0.0 =>
                InEvent { score: a.score, win: a.win, count: a.count, momentum: a.score - a.slow },
            _ => InEvent::default(), // no prior in-event data -> neutral, emitted later
        }
    }
    fn bump(acc: &mut HashMap<i32, Acc>, t: i32, event: &str, score: f32, won: bool) {
        let e = acc.entry(t).or_insert_with(||
            Acc { event: event.to_string(), score: 0.0, slow: 0.0, win: 0.0, count: 0.0 });
        if e.event != event {
            *e = Acc { event: event.to_string(), score: 0.0, slow: 0.0, win: 0.0, count: 0.0 };
        }
        let w = if won { 1.0 } else { 0.0 };
        if e.count == 0.0 {
            e.score = score;
            e.slow  = score;
            e.win   = w;
        } else {
            e.score = IN_EVENT_ALPHA * score + (1.0 - IN_EVENT_ALPHA) * e.score;
            e.slow  = IN_EVENT_SLOW_ALPHA * score + (1.0 - IN_EVENT_SLOW_ALPHA) * e.slow;
            e.win   = IN_EVENT_ALPHA * w     + (1.0 - IN_EVENT_ALPHA) * e.win;
        }
        e.count += 1.0;
    }

    let mut acc: HashMap<i32, Acc> = HashMap::new();
    let mut snapshots = vec![InEventSnapshot::default(); matches.len()];

    for &i in &order {
        let m = &matches[i];
        let ev = m.event_key.as_str();
        snapshots[i] = InEventSnapshot {
            red:  [read(&acc, m.red_t1, ev),  read(&acc, m.red_t2, ev),  read(&acc, m.red_t3, ev)],
            blue: [read(&acc, m.blue_t1, ev), read(&acc, m.blue_t2, ev), read(&acc, m.blue_t3, ev)],
        };
        bump(&mut acc, m.red_t1,  ev, m.red_total_points,  m.red_won);
        bump(&mut acc, m.red_t2,  ev, m.red_total_points,  m.red_won);
        bump(&mut acc, m.red_t3,  ev, m.red_total_points,  m.red_won);
        bump(&mut acc, m.blue_t1, ev, m.blue_total_points, !m.red_won);
        bump(&mut acc, m.blue_t2, ev, m.blue_total_points, !m.red_won);
        bump(&mut acc, m.blue_t3, ev, m.blue_total_points, !m.red_won);
    }

    snapshots
}

// EWMA weight on the latest match when tracking a team's "broke down" rate.
const RELIABILITY_ALPHA: f32 = 0.25;

// Pre-match reliability snapshot: each of the 6 teams' season-rolling rate of being on an
// alliance that posted a catastrophic (zero non-foul points) match — a proxy for a robot that
// died or no-showed. Leakage-safe: a match sees only the rate built from earlier matches, then
// folds its own result in. Reset each season. NOTE: this is the coarse signal available from
// the alliance point totals; per-robot "was alive" fields are only cleanly exposed by some
// game-years' score breakdowns (2025 auto-mobility line, not 2026), so this stays alliance-level.
#[derive(Clone, Default)]
struct ReliabilitySnapshot {
    red:  [f32; 3],
    blue: [f32; 3],
}

fn compute_reliability_snapshots(matches: &[Match]) -> (Vec<ReliabilitySnapshot>, HashMap<i32, f32>) {
    let mut order: Vec<usize> = (0..matches.len()).collect();
    order.sort_by(|&a, &b| {
        let ma = &matches[a];
        let mb = &matches[b];
        ma.match_year.cmp(&mb.match_year)
            .then(ma.competition_week.cmp(&mb.competition_week))
            .then(ma.event_key.cmp(&mb.event_key))
            .then(ma.match_number.cmp(&mb.match_number))
    });

    let broke = |a: f32, m: f32, e: f32| -> f32 { if a + m + e < 1.0 { 1.0 } else { 0.0 } };
    let g = |rate: &HashMap<i32, f32>, t: i32| *rate.get(&t).unwrap_or(&0.0);

    let mut rate: HashMap<i32, f32> = HashMap::new();
    let mut snapshots = vec![ReliabilitySnapshot::default(); matches.len()];
    let mut cur_year = i32::MIN;

    for &i in &order {
        let m = &matches[i];
        if cur_year != i32::MIN && m.match_year != cur_year { rate.clear(); }
        cur_year = m.match_year;

        snapshots[i] = ReliabilitySnapshot {
            red:  [g(&rate, m.red_t1),  g(&rate, m.red_t2),  g(&rate, m.red_t3)],
            blue: [g(&rate, m.blue_t1), g(&rate, m.blue_t2), g(&rate, m.blue_t3)],
        };

        let rb = broke(m.red_auto_points,  m.red_main_points,  m.red_endgame_points);
        let bb = broke(m.blue_auto_points, m.blue_main_points, m.blue_endgame_points);
        for &t in &[m.red_t1, m.red_t2, m.red_t3] {
            let e = rate.entry(t).or_insert(0.0);
            *e = RELIABILITY_ALPHA * rb + (1.0 - RELIABILITY_ALPHA) * *e;
        }
        for &t in &[m.blue_t1, m.blue_t2, m.blue_t3] {
            let e = rate.entry(t).or_insert(0.0);
            *e = RELIABILITY_ALPHA * bb + (1.0 - RELIABILITY_ALPHA) * *e;
        }
    }

    (snapshots, rate)
}

// Pre-match head-to-head snapshot: over the 9 red-vs-blue team pairs, the red alliance's
// recency-weighted historical win rate against these specific blue teams this season, and how
// many of the 9 pairs actually have prior history. Leakage-safe.
#[derive(Clone, Copy, Default)]
struct H2hSnapshot {
    red_winrate: f32, // red-perspective win rate over pairs with history (0.5 == no evidence)
    count:       f32, // how many of the 9 pairs had a prior meeting
}

type PairRec = HashMap<(i32, i32), (f32, f32)>;

fn compute_h2h_snapshots(matches: &[Match]) -> (Vec<H2hSnapshot>, PairRec) {
    let mut order: Vec<usize> = (0..matches.len()).collect();
    order.sort_by(|&a, &b| {
        let ma = &matches[a];
        let mb = &matches[b];
        ma.match_year.cmp(&mb.match_year)
            .then(ma.competition_week.cmp(&mb.competition_week))
            .then(ma.event_key.cmp(&mb.event_key))
            .then(ma.match_number.cmp(&mb.match_number))
    });

    // Canonical pair key (lo, hi) -> (EWMA of the lo-id team's win rate vs hi, meeting count).
    let mut rec: HashMap<(i32, i32), (f32, f32)> = HashMap::new();
    let mut snapshots = vec![H2hSnapshot::default(); matches.len()];
    let mut cur_year = i32::MIN;

    for &i in &order {
        let m = &matches[i];
        if cur_year != i32::MIN && m.match_year != cur_year {
            rec.clear(); // head-to-head is this-season only
        }
        cur_year = m.match_year;

        let reds  = [m.red_t1, m.red_t2, m.red_t3];
        let blues = [m.blue_t1, m.blue_t2, m.blue_t3];

        // Read: average red-perspective win rate over the pairs that have met before.
        let mut sum = 0.0f32;
        let mut cnt = 0.0f32;
        for &r in &reds {
            for &b in &blues {
                let (key, red_is_lo) = if r < b { ((r, b), true) } else { ((b, r), false) };
                if let Some(&(ew, c)) = rec.get(&key) {
                    if c > 0.0 {
                        sum += if red_is_lo { ew } else { 1.0 - ew };
                        cnt += 1.0;
                    }
                }
            }
        }
        snapshots[i] = H2hSnapshot {
            red_winrate: if cnt > 0.0 { sum / cnt } else { 0.5 },
            count:       cnt,
        };

        // Update every cross pair with this match's result (stored from the lo-id perspective).
        for &r in &reds {
            for &b in &blues {
                let (key, red_is_lo) = if r < b { ((r, b), true) } else { ((b, r), false) };
                let lo_won = if red_is_lo == m.red_won { 1.0 } else { 0.0 };
                let e = rec.entry(key).or_insert((0.0, 0.0));
                if e.1 == 0.0 {
                    e.0 = lo_won;
                } else {
                    e.0 = H2H_ALPHA * lo_won + (1.0 - H2H_ALPHA) * e.0;
                }
                e.1 += 1.0;
            }
        }
    }

    (snapshots, rec)
}

// Pre-match partner-synergy snapshot: for each alliance, the recency-weighted win rate of
// alliances that contained one of its 3 teammate pairs this season, plus how many of the 3
// pairs have prior together-history. Leakage-safe. (Teammates share a match outcome, so unlike
// head-to-head there's no perspective to flip.)
#[derive(Clone, Copy, Default)]
struct PartnerSnapshot {
    red_syn:  f32,
    red_cnt:  f32,
    blue_syn: f32,
    blue_cnt: f32,
}

fn compute_partner_snapshots(matches: &[Match]) -> (Vec<PartnerSnapshot>, PairRec) {
    let mut order: Vec<usize> = (0..matches.len()).collect();
    order.sort_by(|&a, &b| {
        let ma = &matches[a];
        let mb = &matches[b];
        ma.match_year.cmp(&mb.match_year)
            .then(ma.competition_week.cmp(&mb.competition_week))
            .then(ma.event_key.cmp(&mb.event_key))
            .then(ma.match_number.cmp(&mb.match_number))
    });

    fn pkey(a: i32, b: i32) -> (i32, i32) { if a < b { (a, b) } else { (b, a) } }

    // Average win rate over the alliance's 3 teammate pairs that have played together before.
    fn read_alliance(rec: &HashMap<(i32, i32), (f32, f32)>, t: [i32; 3]) -> (f32, f32) {
        let pairs = [(t[0], t[1]), (t[0], t[2]), (t[1], t[2])];
        let mut sum = 0.0f32;
        let mut cnt = 0.0f32;
        for (a, b) in pairs {
            if let Some(&(ew, c)) = rec.get(&pkey(a, b)) {
                if c > 0.0 { sum += ew; cnt += 1.0; }
            }
        }
        (if cnt > 0.0 { sum / cnt } else { 0.5 }, cnt)
    }
    fn bump(rec: &mut HashMap<(i32, i32), (f32, f32)>, a: i32, b: i32, won: bool) {
        let w = if won { 1.0 } else { 0.0 };
        let e = rec.entry(pkey(a, b)).or_insert((0.0, 0.0));
        if e.1 == 0.0 { e.0 = w; } else { e.0 = PARTNER_ALPHA * w + (1.0 - PARTNER_ALPHA) * e.0; }
        e.1 += 1.0;
    }

    let mut rec: HashMap<(i32, i32), (f32, f32)> = HashMap::new();
    let mut snapshots = vec![PartnerSnapshot::default(); matches.len()];
    let mut cur_year = i32::MIN;

    for &i in &order {
        let m = &matches[i];
        if cur_year != i32::MIN && m.match_year != cur_year {
            rec.clear(); // synergy is this-season only
        }
        cur_year = m.match_year;

        let (red_syn, red_cnt)   = read_alliance(&rec, [m.red_t1,  m.red_t2,  m.red_t3]);
        let (blue_syn, blue_cnt) = read_alliance(&rec, [m.blue_t1, m.blue_t2, m.blue_t3]);
        snapshots[i] = PartnerSnapshot { red_syn, red_cnt, blue_syn, blue_cnt };

        bump(&mut rec, m.red_t1,  m.red_t2,  m.red_won);
        bump(&mut rec, m.red_t1,  m.red_t3,  m.red_won);
        bump(&mut rec, m.red_t2,  m.red_t3,  m.red_won);
        bump(&mut rec, m.blue_t1, m.blue_t2, !m.red_won);
        bump(&mut rec, m.blue_t1, m.blue_t3, !m.red_won);
        bump(&mut rec, m.blue_t2, m.blue_t3, !m.red_won);
    }

    (snapshots, rec)
}

#[derive(Clone, Copy)]
struct LeagueAvgs {
    auto_mean:    f32,
    teleop_mean:  f32,
    endgame_mean: f32,
    opp_mean:     f32,
}

fn build_league_avgs(matches: &[Match]) -> HashMap<i32, LeagueAvgs> {
    let mut keys: Vec<i32> = matches.iter().map(|m| time_key(m)).collect();
    keys.sort();
    keys.dedup();

    keys.into_iter().map(|tk| {
        let mut w_auto = 0f32; let mut w_tele = 0f32;
        let mut w_end  = 0f32; let mut w_opp  = 0f32;
        let mut w_sum  = 0f32;

        for m in matches {
            let mtk = time_key(m);
            if mtk >= tk { continue; }
            let w = (-(tk - mtk) as f32 * DECAY_RATE).exp();
            w_auto += w * (m.red_auto_points    + m.blue_auto_points);
            w_tele += w * (m.red_main_points     + m.blue_main_points);
            w_end  += w * (m.red_endgame_points  + m.blue_endgame_points);
            w_opp  += w * (m.red_total_points    + m.blue_total_points);
            w_sum  += 2.0 * w;
        }

        let avgs = if w_sum > 0.0 {
            LeagueAvgs {
                auto_mean:    (w_auto / w_sum).max(1.0),
                teleop_mean:  (w_tele / w_sum).max(1.0),
                endgame_mean: (w_end  / w_sum).max(0.1),
                opp_mean:     (w_opp  / w_sum).max(1.0),
            }
        } else {
            LeagueAvgs { auto_mean: 1.0, teleop_mean: 1.0, endgame_mean: 1.0, opp_mean: 1.0 }
        };
        (tk, avgs)
    }).collect()
}

impl TeamStats {
    pub fn until_week(history: &TeamHistory, week: i32, decay_rate: f32) -> TeamStats {
        let cutoff = history.records.partition_point(|r| r.0 < week);
        let prior = &history.records[..cutoff];
        let match_count = prior.len();

        if match_count == 0 {
            return TeamStats {
                auto_mean: 0.0, auto_stddev: DEFAULT_STDDEV,
                teleop_mean: 0.0, teleop_stddev: DEFAULT_STDDEV,
                endgame_mean: 0.0, endgame_stddev: DEFAULT_STDDEV,
                win_rate: 0.0,
                opp_mean: 0.0, opp_stddev: DEFAULT_STDDEV,
                match_count: 0.0,
            };
        }

        // Weight each match by recency: more recent = higher weight.
        // Shift the exponent so the most-recent prior record has weight 1.0. Across
        // years time_key jumps by 100, so a raw exp() of a multi-year gap underflows
        // to 0; if every prior record is years old, w_sum collapses to 0 and the
        // weighted means become 0/0 = NaN. Subtracting the smallest gap keeps the
        // relative weights (and thus wmean/wstddev) identical while guaranteeing
        // w_sum >= 1 and never underflowing.
        let min_gap = prior.iter().map(|r| week - r.0).min().unwrap_or(0);
        let weights: Vec<f32> = prior.iter()
            .map(|r| (-((week - r.0) - min_gap) as f32 * decay_rate).exp())
            .collect();
        let w_sum: f32 = weights.iter().sum();

        let wmean = |vals: &[f32]| -> f32 {
            vals.iter().zip(&weights).map(|(v, w)| v * w).sum::<f32>() / w_sum
        };
        let wstddev = |vals: &[f32], mean: f32| -> f32 {
            let var = vals.iter().zip(&weights)
                .map(|(v, w)| w * (v - mean).powi(2))
                .sum::<f32>() / w_sum;
            var.sqrt().max(1e-6)
        };

        let auto_scores:     Vec<f32> = prior.iter().map(|r| r.1).collect();
        let teleop_scores:   Vec<f32> = prior.iter().map(|r| r.2).collect();
        let endgame_scores:  Vec<f32> = prior.iter().map(|r| r.3).collect();
        let opp_scores:      Vec<f32> = prior.iter().map(|r| r.5).collect();
        let win_vals:        Vec<f32> = prior.iter().map(|r| if r.4 { 1.0 } else { 0.0 }).collect();

        let auto_mean     = wmean(&auto_scores);
        let teleop_mean   = wmean(&teleop_scores);
        let endgame_mean  = wmean(&endgame_scores);
        let opp_mean      = wmean(&opp_scores);

        TeamStats {
            auto_mean,
            auto_stddev:    wstddev(&auto_scores,    auto_mean),
            teleop_mean,
            teleop_stddev:  wstddev(&teleop_scores,  teleop_mean),
            endgame_mean,
            endgame_stddev: wstddev(&endgame_scores, endgame_mean),
            opp_mean,
            opp_stddev:     wstddev(&opp_scores,     opp_mean),
            win_rate:       wmean(&win_vals),
            match_count:    match_count as f32,
        }
    }

    pub fn to_relative_array(&self, lg: &LeagueAvgs) -> [f32; 10] {
        [
            self.auto_mean     / lg.auto_mean,
            self.auto_stddev   / lg.auto_mean,
            self.teleop_mean   / lg.teleop_mean,
            self.teleop_stddev / lg.teleop_mean,
            self.endgame_mean  / lg.endgame_mean,
            self.endgame_stddev / lg.endgame_mean,
            self.win_rate,
            self.opp_mean      / lg.opp_mean,
            self.opp_stddev    / lg.opp_mean,
            self.match_count,
        ]
    }

    // Compact slow-decay baseline: the 5 relative means only (no stddevs/count, which the
    // fast channel already carries). Computed with SLOW_DECAY_RATE for a cross-year prior.
    pub fn to_baseline_array(&self, lg: &LeagueAvgs) -> [f32; 5] {
        [
            self.auto_mean    / lg.auto_mean,
            self.teleop_mean  / lg.teleop_mean,
            self.endgame_mean / lg.endgame_mean,
            self.win_rate,
            self.opp_mean     / lg.opp_mean,
        ]
    }
}

// Neutral league-average prior for a genuine rookie (no prior matches anywhere, so nothing
// to carry forward year-over-year). Relative means = 1.0 (= league average), win_rate = 0.5,
// relative stddevs ~0.45 (typical observed spread), match_count = 0 so the model can flag and
// discount these. Used instead of the all-zeros default, which falsely implied "scores nothing".
// 15-dim history block only (fast 10 + slow 5); the pre-match Elo (index 15) and career
// prestige (index 16) are appended separately by `team_features`.
const COLD_START_FEATURES: [f32; 15] = [
    1.0, 0.45, 1.0, 0.45, 1.0, 0.45, 0.5, 1.0, 0.45, 0.0, // fast block
    1.0, 1.0, 1.0, 0.5, 1.0,                              // slow baseline block
];

fn team_features(history: &TeamHistory, tk: i32, lg: &LeagueAvgs, elo: f32, prestige: f32, opr: TeamOpr, ie: InEvent, reliability: f32) -> [f32; PER_TEAM_DIM] {
    let fast_stats = TeamStats::until_week(history, tk, DECAY_RATE);
    let mut out = [0f32; PER_TEAM_DIM];
    // League-average per-team score, so OPR/DPR are expressed relative to a typical team (~1.0)
    // and stay comparable across game-years, like the other relative features. The component
    // OPRs are normalized by their own phase's per-team average so each also sits near ~1.0.
    let lg_team_avg = ((lg.auto_mean + lg.teleop_mean + lg.endgame_mean) / 3.0).max(1.0);
    let lg_alliance = (lg.auto_mean + lg.teleop_mean + lg.endgame_mean).max(1.0);
    let lg_auto = (lg.auto_mean / 3.0).max(1.0);
    let lg_tele = (lg.teleop_mean / 3.0).max(1.0);
    let lg_end  = (lg.endgame_mean / 3.0).max(0.1);
    if fast_stats.match_count == 0.0 {
        out[..15].copy_from_slice(&COLD_START_FEATURES);
        out[17] = 1.0; // no prior matches -> assume league-average OPR
        out[21] = 1.0; // ...and league-average DPR
        out[23] = 1.0; // ...and league-average component OPRs
        out[24] = 1.0;
        out[25] = 1.0;
    } else {
        let fast = fast_stats.to_relative_array(lg);
        let slow = TeamStats::until_week(history, tk, SLOW_DECAY_RATE).to_baseline_array(lg);
        out[..10].copy_from_slice(&fast);
        out[10..15].copy_from_slice(&slow);
        out[17] = opr.total / lg_team_avg;
        out[21] = opr.dpr   / lg_team_avg; // opponent points allowed; lower = better defense
        out[23] = opr.auto  / lg_auto;
        out[24] = opr.tele  / lg_tele;
        out[25] = opr.end   / lg_end;
    }
    out[15] = elo;
    out[16] = prestige;
    out[26] = reliability; // season-rolling rate of catastrophic (0-point) matches; 0 = clean
    // In-event current form. count == 0 (first match of the event) -> neutral placeholders; the
    // count feature itself lets the network discount thin in-event evidence.
    if ie.count > 0.0 {
        out[18] = ie.score / lg_alliance; // recency-weighted alliance score, ~1.0 = typical
        out[19] = ie.win;                 // recency-weighted in-event win rate
        out[22] = ie.momentum / lg_alliance; // trend this event (+ improving, - declining)
    } else {
        out[18] = 1.0;
        out[19] = 0.5;
        out[22] = 0.0;
    }
    out[20] = ie.count;
    out
}

// Build one match's feature contribution — the 3+3 per-team blocks and the N_DERIVED alliance
// block — from its pre-match snapshots. Shared by training and by the /predict server so the
// two feature paths can't drift.
#[allow(clippy::too_many_arguments)]
fn assemble_row(
    lg: &LeagueAvgs, tk: i32, histories: &HashMap<i32, TeamHistory>,
    red_ids: [i32; 3], blue_ids: [i32; 3],
    elo: &EloSnapshot, pres: &PrestigeSnapshot, opr: &OprSnapshot,
    ie: &InEventSnapshot, rl: &ReliabilitySnapshot, h2h: &H2hSnapshot, syn: &PartnerSnapshot,
) -> ([[f32; PER_TEAM_DIM]; 3], [[f32; PER_TEAM_DIM]; 3], [f32; N_DERIVED]) {
    let empty = TeamHistory { records: Vec::new() };
    let tf = |id: i32, e: f32, p: f32, o: TeamOpr, iv: InEvent, r: f32| {
        team_features(histories.get(&id).unwrap_or(&empty), tk, lg, e, p, o, iv, r)
    };
    let red_teams = [
        tf(red_ids[0], elo.red[0], pres.red[0], opr.red[0], ie.red[0], rl.red[0]),
        tf(red_ids[1], elo.red[1], pres.red[1], opr.red[1], ie.red[1], rl.red[1]),
        tf(red_ids[2], elo.red[2], pres.red[2], opr.red[2], ie.red[2], rl.red[2]),
    ];
    let blue_teams = [
        tf(blue_ids[0], elo.blue[0], pres.blue[0], opr.blue[0], ie.blue[0], rl.blue[0]),
        tf(blue_ids[1], elo.blue[1], pres.blue[1], opr.blue[1], ie.blue[1], rl.blue[1]),
        tf(blue_ids[2], elo.blue[2], pres.blue[2], opr.blue[2], ie.blue[2], rl.blue[2]),
    ];

    let expected = |t: &[f32; PER_TEAM_DIM]| t[0] + t[2] + t[4];
    let red_exp  = red_teams.iter().map(expected).sum::<f32>();
    let blue_exp = blue_teams.iter().map(expected).sum::<f32>();
    let red_wr   = (red_teams[0][6] + red_teams[1][6] + red_teams[2][6]) / 3.0;
    let blue_wr  = (blue_teams[0][6] + blue_teams[1][6] + blue_teams[2][6]) / 3.0;
    let red_pres:  f32 = pres.red.iter().sum();
    let blue_pres: f32 = pres.blue.iter().sum();
    let lg_alliance = (lg.auto_mean + lg.teleop_mean + lg.endgame_mean).max(1.0);
    let lg_tele_all = lg.teleop_mean.max(1.0);
    let sum_opr   = |a: &[TeamOpr; 3]| a[0].total + a[1].total + a[2].total;
    let sum_dpr   = |a: &[TeamOpr; 3]| a[0].dpr   + a[1].dpr   + a[2].dpr;
    let sum_tele  = |a: &[TeamOpr; 3]| a[0].tele  + a[1].tele  + a[2].tele;
    let red_opr  = sum_opr(&opr.red)  / lg_alliance;
    let blue_opr = sum_opr(&opr.blue) / lg_alliance;
    let red_dpr  = sum_dpr(&opr.red)  / lg_alliance;
    let blue_dpr = sum_dpr(&opr.blue) / lg_alliance;
    let red_tele_opr  = sum_tele(&opr.red)  / lg_tele_all;
    let blue_tele_opr = sum_tele(&opr.blue) / lg_tele_all;
    let worst = |a: &[f32; 3]| a[0].max(a[1]).max(a[2]);
    let derived = [
        red_exp, blue_exp, red_exp - blue_exp, red_wr - blue_wr,
        elo.red_sum, elo.blue_sum, elo.red_sum - elo.blue_sum, elo.e_red,
        red_pres - blue_pres,
        red_opr, blue_opr, red_opr - blue_opr,
        red_dpr, blue_dpr, red_dpr - blue_dpr,
        red_tele_opr, blue_tele_opr, red_tele_opr - blue_tele_opr,
        worst(&rl.red) - worst(&rl.blue),
        h2h.red_winrate, h2h.count,
        syn.red_syn, syn.blue_syn, syn.red_cnt, syn.blue_cnt,
    ];
    (red_teams, blue_teams, derived)
}

fn normalize(flat_x: &mut Vec<f32>, n: usize, input_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut means = vec![0f32; input_dim];
    let mut stddevs = vec![0f32; input_dim];

    for col in 0..input_dim {
        let mut sum = 0f32;
        for row in 0..n {
            sum += flat_x[row * input_dim + col];
        }
        means[col] = sum / n as f32;
    }

    for col in 0..input_dim {
        let mut sq_sum = 0f32;
        for row in 0..n {
            let diff = flat_x[row * input_dim + col] - means[col];
            sq_sum += diff * diff;
        }
        let var = sq_sum / n as f32;
        stddevs[col] = var.sqrt().max(1e-6);
    }

    for row in 0..n {
        for col in 0..input_dim {
            let idx = row * input_dim + col;
            flat_x[idx] = (flat_x[idx] - means[col]) / stddevs[col];
        }
    }

    (means, stddevs)
}

// Per-test-match identity + ground truth, kept parallel to `test_data` so the --test
// diagnostic can dump the actual misclassified matches (teams, scores, pre-match Elo) instead
// of just aggregate accuracy. Not fed to the model.
struct TestMeta {
    event_key:    String,
    match_number: i32,
    match_year:   i32,
    red:          [i32; 3],
    blue:         [i32; 3],
    red_total:    f32,
    blue_total:   f32,
    red_won:      bool,
    e_red:        f32, // pre-match Elo win expectancy for red (the model-independent "favorite")
    red_elo:      f32,
    blue_elo:     f32,
    week:         i32,
    match_rank:   i32,
}

// Dump every tunable hyperparameter and its current value (triggered by --hyper).
fn print_hyperparameters() {
    println!("=== Hyperparameters ===");
    println!("[features]");
    println!("  DEFAULT_STDDEV     = {DEFAULT_STDDEV}");
    println!("  DECAY_RATE         = {DECAY_RATE:.5}   (fast history recency decay)");
    println!("  SLOW_DECAY_RATE    = {SLOW_DECAY_RATE:.5}   (cross-year baseline decay)");
    println!("  ELO_INIT           = {ELO_INIT}");
    println!("  ELO_K              = {ELO_K}");
    println!("  ELO_CARRYOVER      = {ELO_CARRYOVER}");
    println!("  OPR_RIDGE          = {OPR_RIDGE}   (event-LS OPR/DPR ridge strength)");
    println!("  OPR_PRIOR_ALPHA    = {OPR_PRIOR_ALPHA}   (cross-event rolling prior EWMA weight)");
    println!("  IN_EVENT_ALPHA     = {IN_EVENT_ALPHA}");
    println!("  H2H_ALPHA          = {H2H_ALPHA}");
    println!("  PARTNER_ALPHA      = {PARTNER_ALPHA}");
    println!("  RELIABILITY_ALPHA  = {RELIABILITY_ALPHA}   (catastrophic-match-rate EWMA)");
    println!("[dimensions]");
    println!("  PER_TEAM_DIM       = {PER_TEAM_DIM}");
    println!("  N_DERIVED          = {N_DERIVED}");
    println!("  INPUT_DIM          = {INPUT_DIM}");
    println!("[training]");
    println!("  TRAIN_WEEK_CUTOFF  = {TRAIN_WEEK_CUTOFF}");
    println!("  VAL_FRACTION       = {VAL_FRACTION}");
    println!("  TOTAL_EPOCHS       = {TOTAL_EPOCHS}");
    println!("  BATCH_SIZE         = {BATCH_SIZE}");
    println!("  MAX_LR             = {MAX_LR:e}");
    println!("  MIN_LR             = {MIN_LR:e}");
    println!("  RESTART_PERIOD     = {RESTART_PERIOD}");
    println!("  WEIGHT_DECAY       = {WEIGHT_DECAY}");
    println!("  DROPOUT            = {DROPOUT}");
    println!("=======================");
}

pub fn default_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        match Device::new_cuda(0) {
            Ok(device) => device,
            Err(err) => {
                eprintln!("CUDA is not available: {err}\nUsing CPU");
                Device::Cpu
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        eprintln!("CUDA support is disabled; using CPU");
        Device::Cpu
    }
}

pub fn train_and_run_nn() -> anyhow::Result<()>{
    // CLI: no flags -> load weights only; --train -> train off matches.json and save;
    // --test -> evaluate on the held-out split. Flags may be combined (--train --test).
    let args: Vec<String> = std::env::args().skip(1).collect();
    let do_train = args.iter().any(|a| a == "--train");
    let do_test  = args.iter().any(|a| a == "--test");
    let do_hyper = args.iter().any(|a| a == "--hyper");
    // --seed N: RNG seed for init/shuffles/augmentation (ensemble members use different seeds).
    let seed: u64 = args.iter().position(|a| a == "--seed")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(20260711);

    // --serve [PORT]: run the localhost prediction HTTP server (default port 5113) and never return.
    if let Some(pos) = args.iter().position(|a| a == "--serve") {
        let port: u16 = args.get(pos + 1).and_then(|v| v.parse().ok()).unwrap_or(5113);
        return serve(port, "matches.json");
    }

    // --schedule: prompt for an event + team, pull the schedule from TBA, predict each match.
    if args.iter().any(|a| a == "--schedule") {
        return crate::schedule::run("matches.json");
    }

    // --hyper: dump every tunable hyperparameter and its current value, then (if it was the only
    // flag) exit before doing any work.
    if do_hyper {
        print_hyperparameters();
        if !do_train && !do_test {
            return Ok(());
        }
    }

    let raw = std::fs::read_to_string("matches.json")?;
    let mut matches: Vec<Match> = serde_json::from_str(&raw)?;

    let mut team_list: HashSet<i32> = HashSet::new();
    for m in &matches {
        team_list.insert(m.blue_t1);
        team_list.insert(m.blue_t2);
        team_list.insert(m.blue_t3);
        team_list.insert(m.red_t1);
        team_list.insert(m.red_t2);
        team_list.insert(m.red_t3);
    }

    matches.sort_by(|a, b| {
        a.competition_week.cmp(&b.competition_week)
            .then(a.event_key.cmp(&b.event_key))
            .then(a.match_number.cmp(&b.match_number))
    });
    let gpu = default_device();
    let histories   = build_team_histories(&matches);
    let league_avgs = build_league_avgs(&matches);
    let (elo_snaps, _)      = compute_elo_snapshots(&matches);
    let (prestige_snaps, _) = compute_prestige_snapshots(&matches);
    let (opr_snaps, _)      = compute_opr_snapshots(&matches);
    let in_event_snaps      = compute_in_event_snapshots(&matches);
    let (h2h_snaps, _)      = compute_h2h_snapshots(&matches);
    let (partner_snaps, _)  = compute_partner_snapshots(&matches);
    let (rel_snaps, _)      = compute_reliability_snapshots(&matches);

    let mut rng = StdRng::seed_from_u64(seed); // seeded so runs are reproducible/comparable
    // train row: (features, [red_total_rel, blue_total_rel] regression targets, match_year)
    let mut training_data: Vec<([f32; INPUT_DIM], [f32; SCORE_TGT], i32)> = vec![];
    let mut test_data:     Vec<([f32; INPUT_DIM], f32, f32)> = vec![];
    let mut test_meta:     Vec<TestMeta> = vec![];
    let train_week_cutoff = TRAIN_WEEK_CUTOFF;

    for (mi, m) in matches.iter().enumerate() {
        let week: i32 = m.competition_week;
        let tk = time_key(m);
        let lg = &league_avgs[&tk];
        let (red_teams, blue_teams, derived) = assemble_row(
            lg, tk, &histories,
            [m.red_t1, m.red_t2, m.red_t3], [m.blue_t1, m.blue_t2, m.blue_t3],
            &elo_snaps[mi], &prestige_snaps[mi], &opr_snaps[mi],
            &in_event_snaps[mi], &rel_snaps[mi], &h2h_snaps[mi], &partner_snaps[mi],
        );
        let win_label = if m.red_won { 1.0f32 } else { 0.0 };
        // Regression targets are each alliance's score relative to this game-year's league-average
        // alliance total, so they sit near ~1.0 and compare across seasons.
        let lg_alliance = (lg.auto_mean + lg.teleop_mean + lg.endgame_mean).max(1.0);

        // Hold out ONLY the target year's late season; every prior year (all weeks, incl. champs)
        // is training data — so the model actually learns championship dynamics instead of
        // extrapolating to them blind. No leakage: prior years are entirely in the past.
        let is_test = m.match_year == TEST_YEAR && week >= train_week_cutoff;
        if is_test {
            // Test set: one canonical row per match, no augmentation.
            let mut row = [0f32; INPUT_DIM];
            let mut offset = 0;
            for team_arr in red_teams.iter().chain(blue_teams.iter()) {
                row[offset..offset + PER_TEAM_DIM].copy_from_slice(team_arr.as_slice());
                offset += PER_TEAM_DIM;
            }
            row[offset..offset + N_DERIVED].copy_from_slice(&derived);
            let margin = (m.red_total_points - m.blue_total_points).abs();
            test_data.push((row, win_label, margin));
            test_meta.push(TestMeta {
                event_key:    m.event_key.clone(),
                match_number: m.match_number,
                match_year:   m.match_year,
                red:          [m.red_t1, m.red_t2, m.red_t3],
                blue:         [m.blue_t1, m.blue_t2, m.blue_t3],
                red_total:    m.red_total_points,
                blue_total:   m.blue_total_points,
                red_won:      m.red_won,
                e_red:        elo_snaps[mi].e_red,
                red_elo:      elo_snaps[mi].red_sum,
                blue_elo:     elo_snaps[mi].blue_sum,
                week:         m.competition_week,
                match_rank:   m.match_rank,
            });
        } else {
            // Train set: HP_AUG random within-alliance permutations per match (of the 36 total).
            let mut red_idx = [0usize, 1, 2];
            let mut blue_idx = [0usize, 1, 2];
            for _ in 0..hp_aug() {
                red_idx.shuffle(&mut rng);
                blue_idx.shuffle(&mut rng);
                let mut row = [0f32; INPUT_DIM];
                let mut offset = 0;
                for &i in &red_idx {
                    row[offset..offset + PER_TEAM_DIM].copy_from_slice(red_teams[i].as_slice());
                    offset += PER_TEAM_DIM;
                }
                for &i in &blue_idx {
                    row[offset..offset + PER_TEAM_DIM].copy_from_slice(blue_teams[i].as_slice());
                    offset += PER_TEAM_DIM;
                }
                row[offset..offset + N_DERIVED].copy_from_slice(&derived);
                let tgt = [m.red_total_points / lg_alliance, m.blue_total_points / lg_alliance];
                training_data.push((row, tgt, m.match_year));
            }
        }
    }

    let _ = (team_list, &mut rng);
    let input_dim = INPUT_DIM;

    // --seeds N: train (or load) an N-member ensemble. Each member is a fresh model with its
    // own RNG and validation split; the ensemble win probability is the mean of the members'.
    // N = 1 is the ordinary single-model path.
    let n_members: usize = args.iter().position(|a| a == "--seeds")
        .and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok())
        .unwrap_or(1).max(1);
    let member_paths = |k: usize| (format!("model_{k}.safetensors"), format!("norm_{k}.json"));

    if do_train {
        let mut member_probs: Vec<Vec<f32>> = Vec::new();
        let mut member_accs:  Vec<f32> = Vec::new();
        for k in 0..n_members {
            let mseed = seed + k as u64;
            println!("\n=== ensemble member {k} (seed {mseed}) ===");
            let mut mrng = StdRng::seed_from_u64(mseed);
            let varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::F32, &gpu);
            let net = MatchNet::new(vb, input_dim)?;
            let stats = train_model(&gpu, &varmap, &net, &mut mrng, &training_data, &test_data, input_dim)?;
            let (mp, mn) = member_paths(k);
            varmap.save(&mp)?;
            std::fs::write(&mn, serde_json::to_string(&stats)?)?;
            let probs = predict_probs(&gpu, &net, &test_data, &stats, input_dim)?;
            let acc = win_accuracy(&probs, &test_data);
            println!("member {k}: test win acc {:.2}%", acc * 100.0);
            member_probs.push(probs);
            member_accs.push(acc);
        }
        std::fs::write("MEMBERS", n_members.to_string())?;
        std::fs::copy(member_paths(0).0, MODEL_PATH).ok();
        std::fs::copy(member_paths(0).1, NORM_PATH).ok();

        if n_members > 1 {
            let mean = member_accs.iter().sum::<f32>() / n_members as f32;
            let sd = (member_accs.iter().map(|a| (a - mean).powi(2)).sum::<f32>()
                      / n_members as f32).sqrt();
            let lo = member_accs.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = member_accs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            println!("\nper-seed test win acc : mean {:.2}%  std {:.2}%  (range {:.2}–{:.2})",
                     mean * 100.0, sd * 100.0, lo * 100.0, hi * 100.0);
        }
        if do_test {
            println!("\n--- {}-member ensemble ---", n_members);
            report_predictions(&ensemble_mean(&member_probs), &test_meta, &test_data)?;
        }
    } else if do_test {
        let n = std::fs::read_to_string("MEMBERS").ok()
            .and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(1).max(1);
        let mut member_probs: Vec<Vec<f32>> = Vec::new();
        for k in 0..n {
            let (mp, mn) = member_paths(k);
            let (mp, mn) = if std::path::Path::new(&mp).exists() { (mp, mn) }
                           else { (MODEL_PATH.to_string(), NORM_PATH.to_string()) };
            let mut varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::F32, &gpu);
            let net = MatchNet::new(vb, input_dim)?;
            varmap.load(&mp)?;
            let stats: NormStats = serde_json::from_str(&std::fs::read_to_string(&mn)?)?;
            member_probs.push(predict_probs(&gpu, &net, &test_data, &stats, input_dim)?);
        }
        println!("loaded {} ensemble member(s)", member_probs.len());
        report_predictions(&ensemble_mean(&member_probs), &test_meta, &test_data)?;
    } else {
        println!("model ready (pass --train to train, --test to evaluate, --seeds N for an ensemble)");
    }

    Ok(())
}

// Mean win probability across ensemble members, element-wise over the test set.
fn ensemble_mean(members: &[Vec<f32>]) -> Vec<f32> {
    let n = members[0].len();
    let m = members.len() as f32;
    (0..n).map(|i| members.iter().map(|p| p[i]).sum::<f32>() / m).collect()
}

// Fraction of the test set the probabilities call correctly (p>0.5 vs actual winner).
fn win_accuracy(probs: &[f32], test_data: &[([f32; INPUT_DIM], f32, f32)]) -> f32 {
    let c = probs.iter().zip(test_data)
        .filter(|(p, (_, win, _))| (**p > 0.5) == (*win > 0.5)).count();
    c as f32 / probs.len() as f32
}

// Standardize the test features, run the net, and convert its predicted relative margin to a
// red-win probability via the fitted spread.
fn predict_probs(
    gpu: &Device,
    net: &MatchNet,
    test_data: &[([f32; INPUT_DIM], f32, f32)],
    stats: &NormStats,
    input_dim: usize,
) -> anyhow::Result<Vec<f32>> {
    let n = test_data.len();
    let mut flat: Vec<f32> = Vec::with_capacity(n * input_dim);
    for (row, _, _) in test_data { flat.extend_from_slice(row); }
    for r in 0..n {
        for c in 0..input_dim {
            let i = r * input_dim + c;
            flat[i] = (flat[i] - stats.means[c]) / stats.stddevs[c];
        }
    }
    let x = Tensor::from_vec(flat, (n, input_dim), gpu)?;
    let pred: Vec<f32> = net.forward(&x, false)?
        .to_device(&Device::Cpu)?.to_vec2::<f32>()?.into_iter().flatten().collect();
    Ok((0..n).map(|i| win_prob(pred[2 * i] - pred[2 * i + 1], stats.margin_sigma)).collect())
}

// Train the network in-place on `varmap`/`net` and return the normalization stats used, so
// the caller can persist them for later --test / inference runs.
fn train_model(
    gpu: &Device,
    varmap: &VarMap,
    net: &MatchNet,
    rng: &mut impl rand::Rng,
    training_data: &[([f32; INPUT_DIM], [f32; SCORE_TGT], i32)],
    test_data: &[([f32; INPUT_DIM], f32, f32)],
    input_dim: usize,
) -> anyhow::Result<NormStats> {
    let aug = hp_aug();
    let (dropout, wd, mlr, fnoise, yrhalf) =
        (hp_dropout(), hp_weight_decay(), hp_max_lr(), hp_noise(), hp_year_half());
    println!("hp: aug {aug} | dropout {dropout} | wd {wd} | max_lr {mlr:e} | feat_noise {fnoise} | yr_half {yrhalf} | width {}",
             if hp_width() == "small" { "small" } else { "default" });

    // Older seasons' gradient weight halves every `yrhalf` years.
    let max_year = training_data.iter().map(|d| d.2).max().unwrap_or(2026);
    let year_decay = std::f32::consts::LN_2 / yrhalf;

    // Validation split by whole match-group (aug consecutive augmented rows = one match), so a
    // match's augmentations never straddle train/val. Checkpoint selection is on THIS split.
    let n_groups = training_data.len() / aug;
    let mut group_ids: Vec<usize> = (0..n_groups).collect();
    group_ids.shuffle(rng);
    let n_val_groups = ((n_groups as f32 * VAL_FRACTION).round() as usize).max(1);
    let val_groups: HashSet<usize> = group_ids[..n_val_groups].iter().copied().collect();

    let mut flat_x:       Vec<f32> = Vec::new();
    let mut flat_tgt:     Vec<f32> = Vec::new();   // n * SCORE_TGT
    let mut flat_weights: Vec<f32> = Vec::new();
    let mut val_x:        Vec<f32> = Vec::new();
    let mut val_margin:   Vec<f32> = Vec::new();   // actual relative margin on val

    for (i, (row, tgt, year)) in training_data.iter().enumerate() {
        if val_groups.contains(&(i / aug)) {
            val_x.extend_from_slice(row);
            val_margin.push(tgt[0] - tgt[1]);
        } else {
            flat_x.extend_from_slice(row);
            flat_tgt.extend_from_slice(tgt);
            flat_weights.push((-(max_year - year) as f32 * year_decay).exp());
        }
    }

    let n = flat_weights.len();
    let n_val = val_margin.len();

    let (feature_means, feature_stddevs) = normalize(&mut flat_x, n, input_dim);
    for row in 0..n_val {
        for col in 0..input_dim {
            let idx = row * input_dim + col;
            val_x[idx] = (val_x[idx] - feature_means[col]) / feature_stddevs[col];
        }
    }
    {
        let mut gmax = 0f32;
        for &v in &flat_x { if v.abs() > gmax { gmax = v.abs(); } }
        println!("post-normalize max |feature| = {gmax:.2}");
    }

    // Test features — evaluated each epoch for DIAGNOSTICS ONLY (never checkpoint selection).
    let n_test = test_data.len();
    let mut flat_test: Vec<f32> = Vec::with_capacity(n_test * input_dim);
    let mut test_win:  Vec<f32> = Vec::with_capacity(n_test);
    for (row, win, _) in test_data { flat_test.extend_from_slice(row); test_win.push(*win); }
    for row in 0..n_test {
        for col in 0..input_dim {
            let idx = row * input_dim + col;
            flat_test[idx] = (flat_test[idx] - feature_means[col]) / feature_stddevs[col];
        }
    }

    let input_tensors = Tensor::from_vec(flat_x,       (n, input_dim),      gpu)?;
    let tgt_tensor    = Tensor::from_vec(flat_tgt,     (n, SCORE_TGT),      gpu)?;
    let weight_tensor = Tensor::from_vec(flat_weights, (n,),                gpu)?;
    let val_x_tensor  = Tensor::from_vec(val_x,        (n_val, input_dim),  gpu)?;
    let test_x_tensor = Tensor::from_vec(flat_test,    (n_test, input_dim), gpu)?;

    let mut opt = AdamW::new(varmap.all_vars(), ParamsAdamW {
        lr: mlr, weight_decay: wd, ..Default::default()
    })?;
    println!("device: {:?} | train rows: {n} | val rows: {n_val}", gpu);

    let batch_size = BATCH_SIZE;
    let mut indices: Vec<u32> = (0..n as u32).collect();
    let restart_period = RESTART_PERIOD;

    // Checkpoint selection is on the VAL split's margin-sign accuracy — never the test set —
    // so the reported test number stays an honest held-out estimate rather than a selected max.
    let mut best_val = f32::NEG_INFINITY;
    let mut best_state: HashMap<String, Tensor> = HashMap::new();
    let mut best_epoch = 0usize;

    for epoch in 0..TOTAL_EPOCHS {
        let t_cur = (epoch % restart_period) as f64;
        let lr = MIN_LR + 0.5 * (mlr - MIN_LR)
            * (1.0 + (std::f64::consts::PI * t_cur / restart_period as f64).cos());
        opt.set_learning_rate(lr);

        indices.shuffle(rng);
        let idx = Tensor::from_slice(&indices, (n,), gpu)?;
        let perm_x = input_tensors.index_select(&idx, 0)?;
        let perm_t = tgt_tensor.index_select(&idx, 0)?;
        let perm_w = weight_tensor.index_select(&idx, 0)?;

        let mut running = 0f64;
        let mut nb = 0usize;
        let mut start = 0usize;
        while start < n {
            let len = batch_size.min(n - start);
            let mut bx = perm_x.narrow(0, start, len)?;
            let bt = perm_t.narrow(0, start, len)?;
            let bw = perm_w.narrow(0, start, len)?;
            start += len;

            if fnoise > 0.0 {
                bx = bx.broadcast_add(&Tensor::randn(0f32, fnoise, bx.shape(), gpu)?)?;
            }
            let pred = net.forward(&bx, true)?;          // (len, SCORE_TGT)
            let sq   = pred.sub(&bt)?.sqr()?.mean(1)?;   // (len,) per-row MSE over the score cols
            let loss = (sq * &bw)?.mean_all()?;          // year-weighted
            opt.backward_step(&loss)?;
            running += f32::try_from(&loss)? as f64;
            nb += 1;
        }
        let train_mse = running / nb as f64;

        let val_acc  = margin_sign_acc(net, &val_x_tensor, &val_margin)?;
        let test_acc = margin_sign_acc_vs_win(net, &test_x_tensor, &test_win)?;

        let mut marker = "";
        if val_acc > best_val {
            best_val = val_acc;
            best_epoch = epoch;
            best_state = snapshot_weights(varmap)?;
            marker = "  <== best";
        }
        println!("epoch {epoch}: mse {train_mse:.4} (val {val_acc:.1}% | test {test_acc:.1}%){marker}");
    }

    restore_weights(varmap, &best_state, gpu)?;

    // Fit the margin spread on val: sigma = rms(actual relative margin - predicted).
    let vpred: Vec<f32> = net.forward(&val_x_tensor, false)?
        .to_device(&Device::Cpu)?.to_vec2::<f32>()?.into_iter().flatten().collect();
    let mut ss = 0f64;
    for i in 0..n_val {
        let r = (val_margin[i] - (vpred[2 * i] - vpred[2 * i + 1])) as f64;
        ss += r * r;
    }
    let margin_sigma = (ss / n_val.max(1) as f64).sqrt() as f32;
    println!("restored best epoch {best_epoch} (val margin-sign acc {best_val:.1}%)  margin_sigma {margin_sigma:.3}");

    Ok(NormStats { means: feature_means, stddevs: feature_stddevs, margin_sigma })
}

// Val margin-sign accuracy: sign(pred_red - pred_blue) vs sign(actual relative margin), %.
fn margin_sign_acc(net: &MatchNet, x: &Tensor, actual_margin: &[f32]) -> anyhow::Result<f32> {
    let p: Vec<f32> = net.forward(x, false)?
        .to_device(&Device::Cpu)?.to_vec2::<f32>()?.into_iter().flatten().collect();
    let n = actual_margin.len();
    let c = (0..n).filter(|&i| ((p[2 * i] - p[2 * i + 1]) > 0.0) == (actual_margin[i] > 0.0)).count();
    Ok(c as f32 / n as f32 * 100.0)
}
// Same, but ground truth is a 1.0/0.0 red-won label (used for the test-set diagnostic line).
fn margin_sign_acc_vs_win(net: &MatchNet, x: &Tensor, win: &[f32]) -> anyhow::Result<f32> {
    let p: Vec<f32> = net.forward(x, false)?
        .to_device(&Device::Cpu)?.to_vec2::<f32>()?.into_iter().flatten().collect();
    let n = win.len();
    let c = (0..n).filter(|&i| ((p[2 * i] - p[2 * i + 1]) > 0.0) == (win[i] > 0.5)).count();
    Ok(c as f32 / n as f32 * 100.0)
}

// Deep-copy every weight tensor to CPU (a genuine copy, since training runs on GPU) so the
// snapshot is immune to later in-place optimizer updates.
fn snapshot_weights(varmap: &VarMap) -> anyhow::Result<HashMap<String, Tensor>> {
    let data = varmap.data().lock().unwrap();
    let mut out = HashMap::with_capacity(data.len());
    for (name, var) in data.iter() {
        out.insert(name.clone(), var.as_tensor().to_device(&Device::Cpu)?);
    }
    Ok(out)
}

// Load a snapshot back into the live vars.
fn restore_weights(varmap: &VarMap, state: &HashMap<String, Tensor>, gpu: &Device) -> anyhow::Result<()> {
    let data = varmap.data().lock().unwrap();
    for (name, var) in data.iter() {
        if let Some(saved) = state.get(name) {
            var.set(&saved.to_device(gpu)?)?;
        }
    }
    Ok(())
}

// Report a set of red-win probabilities against the held-out test set: overall + margin-bucket
// accuracy, the Elo-favorite baseline, predictions.csv, and the near-blowout / blowout diagnosis.
fn report_predictions(
    probs: &[f32],
    test_meta: &[TestMeta],
    test_data: &[([f32; INPUT_DIM], f32, f32)],
) -> anyhow::Result<()> {
    let n_test = probs.len();
    let test_wins: Vec<f32> = test_data.iter().map(|(_, w, _)| *w).collect();
    let pred_win_vec = probs;

    let correct = pred_win_vec.iter().zip(&test_wins)
        .filter(|(p, y)| (**p > 0.5) == (**y > 0.5))
        .count();
    let win_acc = correct as f32 / n_test as f32;

    println!("\n=== Test Set ({n_test} matches, {TEST_YEAR} weeks 6+ & champs) ===");
    println!("Win accuracy : {:.1}%", win_acc * 100.0);

    // Dump per-match predictions so external tools can analyze any way (calibration, by-week,
    // by-event-tier, raw-margin buckets). Join back to matches.json on (event_key, match_number).
    let mut dump = String::from("event_key,match_number,prob_red,margin,red_won,week,match_rank\n");
    for (i, meta) in test_meta.iter().enumerate() {
        let margin = (meta.red_total - meta.blue_total).abs();
        let won = if meta.red_won { 1 } else { 0 };
        dump.push_str(&format!("{},{},{:.5},{},{won},{},{}\n",
            meta.event_key, meta.match_number, pred_win_vec[i], margin, meta.week, meta.match_rank));
    }
    std::fs::write("predictions.csv", dump)?;
    println!("wrote predictions.csv ({n_test} rows)");

    // Each match's margin RELATIVE to its game-year's average margin. Absolute point cutoffs
    // are meaningless across games (100 pts is a blowout in a low-scoring game, routine in the
    // 700-point 2026 game), so we normalize by the per-year mean margin: 1.0 == a typical
    // match, 2.0 == decided by twice the usual margin (a genuine blowout in any game).
    let rel_margins = relative_margins(test_meta);

    // Accuracy bucketed by relative margin. Closer matches are inherently harder to call.
    let cuts   = [0.1f32, 0.5, 1.0, 2.0];
    let labels = ["<10% avg", "<50% avg", "<100% avg", "<200% avg", ">=200% avg"];
    let mut buckets = [(0usize, 0usize); 5];
    for (i, (p, y)) in pred_win_vec.iter().zip(&test_wins).enumerate() {
        let r = rel_margins[i];
        let bucket = cuts.iter().position(|&c| r < c).unwrap_or(cuts.len());
        buckets[bucket].1 += 1;
        if (*p > 0.5) == (*y > 0.5) {
            buckets[bucket].0 += 1;
        }
    }
    println!("By margin of victory (relative to each year's average margin):");
    for (label, (correct, total)) in labels.iter().zip(&buckets) {
        if *total > 0 {
            let acc = *correct as f32 / *total as f32 * 100.0;
            println!("  {label:>10} : {acc:.1}%  ({correct}/{total})");
        } else {
            println!("  {label:>10} : n/a  (0 matches)");
        }
    }

    // Model-independent baseline: pick whichever alliance pre-match Elo favors (e_red vs 0.5).
    // Same margin buckets, so it lines up with the model row for a like-for-like comparison.
    let mut elo_buckets = [(0usize, 0usize); 5];
    let mut elo_correct = 0usize;
    for (i, meta) in test_meta.iter().enumerate() {
        let bucket = cuts.iter().position(|&c| rel_margins[i] < c).unwrap_or(cuts.len());
        elo_buckets[bucket].1 += 1;
        if (meta.e_red > 0.5) == meta.red_won {
            elo_buckets[bucket].0 += 1;
            elo_correct += 1;
        }
    }
    println!("Elo-favorite baseline : {:.1}% overall", elo_correct as f32 / n_test as f32 * 100.0);
    for (label, (correct, total)) in labels.iter().zip(&elo_buckets) {
        if *total > 0 {
            println!("  {label:>10} : {:.1}%  ({correct}/{total})", *correct as f32 / *total as f32 * 100.0);
        }
    }

    // Diagnose the near-blowout band (1x..2x the year's avg margin) as well as the true
    // blowouts (>=2x): the 1x..2x band is where misses actually still live, so it gets the
    // same upset/toss-up/data-artifact breakdown.
    diagnose_blowout_misses(pred_win_vec, test_meta, &rel_margins, 1.0, 2.0, "1x..2x avg margin (near-blowout)");
    diagnose_blowout_misses(pred_win_vec, test_meta, &rel_margins, 2.0, f32::INFINITY, ">= 2x avg margin (blowout)");
    Ok(())
}

// Per-match margin normalized by its game-year's mean margin (see caller). Computed from the
// test set itself, which is plenty large per year for a stable reference.
fn relative_margins(test_meta: &[TestMeta]) -> Vec<f32> {
    let mut year_tot: HashMap<i32, (f64, usize)> = HashMap::new();
    for meta in test_meta {
        let margin = (meta.red_total - meta.blue_total).abs() as f64;
        let e = year_tot.entry(meta.match_year).or_insert((0.0, 0));
        e.0 += margin;
        e.1 += 1;
    }
    let year_avg: HashMap<i32, f32> = year_tot.iter()
        .map(|(y, (sum, cnt))| (*y, (sum / *cnt as f64).max(1e-6) as f32))
        .collect();
    test_meta.iter()
        .map(|m| (m.red_total - m.blue_total).abs() / year_avg[&m.match_year])
        .collect()
}

// Deep-dive on the misclassifications inside a relative-margin band [lo, hi): are they
// genuine upsets (a clear pre-match favorite got blown out — likely irreducible), coin-flips
// the model fell the wrong way on (maybe capturable with better features), or data artifacts
// (winner disagrees with the point margin)? Categorizes each miss and dumps the biggest ones.
// Called for both the near-blowout band (1x..2x) and the true blowouts (>=2x).
fn diagnose_blowout_misses(pred_win_vec: &[f32], test_meta: &[TestMeta], rel_margins: &[f32], lo: f32, hi: f32, band: &str) {
    const CONF_HIGH: f32 = 0.25; // |p-0.5| >= this => model was confidently wrong (upset)
    const CONF_LOW:  f32 = 0.10; // |p-0.5| <  this => model was ~undecided (toss-up)

    // Gather every match in the band the model called wrong.
    let mut misses: Vec<usize> = Vec::new();
    let mut n_blowouts = 0usize;
    let mut label_mismatch = 0usize; // red_won disagrees with sign(red_total - blue_total)

    for (i, meta) in test_meta.iter().enumerate() {
        if rel_margins[i] < lo || rel_margins[i] >= hi { continue; }
        n_blowouts += 1;
        if meta.red_won != (meta.red_total > meta.blue_total) { label_mismatch += 1; }
        let model_red = pred_win_vec[i] > 0.5;
        if model_red != meta.red_won { misses.push(i); }
    }

    let hi_label = if hi.is_finite() { format!("{hi:.0}x") } else { "inf".to_string() };
    println!("\n--- Margin-band diagnosis [{lo:.0}x, {hi_label}) — {band} ---");
    println!("{n_blowouts} matches in band, {} misclassified", misses.len());
    if label_mismatch > 0 {
        println!("DATA CHECK: {label_mismatch} of these have red_won disagreeing with the point-margin \
                  sign (foul/DQ/label artifact) — those are unwinnable from features.");
    }
    if misses.is_empty() { return; }

    // Categorize each miss by how confident the model was, and whether Elo agreed with the model
    // (both wrong = strong upset the strength features simply didn't foresee).
    let (mut confident_upset, mut toss_up, mut lean_wrong, mut elo_also_wrong) = (0, 0, 0, 0);
    for &i in &misses {
        let conf = (pred_win_vec[i] - 0.5).abs();
        if conf >= CONF_HIGH { confident_upset += 1; }
        else if conf < CONF_LOW { toss_up += 1; }
        else { lean_wrong += 1; }
        let elo_red = test_meta[i].e_red > 0.5;
        if elo_red != test_meta[i].red_won { elo_also_wrong += 1; }
    }
    println!("  confident-wrong (|p-0.5|>={CONF_HIGH}): {confident_upset}  (genuine upsets, ~irreducible)");
    println!("  lean-wrong:                        {lean_wrong}");
    println!("  toss-up (|p-0.5|<{CONF_LOW}):            {toss_up}  (model undecided — best shot for new features)");
    println!("  Elo ALSO favored the loser:        {elo_also_wrong}/{}  (strength features unanimously fooled)", misses.len());

    // Dump the biggest misses in the band (by relative margin) for eyeballing.
    misses.sort_by(|&a, &b| rel_margins[b].partial_cmp(&rel_margins[a]).unwrap());
    let show = misses.len().min(30);
    println!("\n  Top {show} misses in band (biggest relative margin first):");
    println!("  {:<12} {:>5} {:>4}  {:>5} {:>6} {:>13} {:>10}  {:>6}  {}",
             "event", "match", "yr", "p(red)", "xmarg", "score(R-B)", "elo(R-B)", "winner", "teams R / B");
    for &i in misses.iter().take(show) {
        let m = &test_meta[i];
        println!("  {:<12} {:>5} {:>4}  {:>5.2} {:>5.1}x {:>6.0}-{:<6.0} {:>5.0}-{:<4.0}  {:>6}  {:?} / {:?}",
                 m.event_key, m.match_number, m.match_year, pred_win_vec[i], rel_margins[i],
                 m.red_total, m.blue_total, m.red_elo, m.blue_elo,
                 if m.red_won { "RED" } else { "BLUE" }, m.red, m.blue);
    }
}
// ============================ prediction server ============================
// Localhost HTTP endpoint for callers (e.g. an alliance-selection optimizer). Loads matches.json
// and the ensemble once, then answers GET /predict?red=a,b,c&blue=d,e,f with
//   {"pred": P(red wins), "points_red": <pred red total>, "points_blue": <pred blue total>}
// Features are "as of the latest data": current Elo / OPR prior / reliability / this-season
// head-to-head and synergy, neutral in-event form (no live event context).

struct Member { _vm: VarMap, net: MatchNet, norm: NormStats }

pub struct Predictor {
    gpu: Device,
    histories: HashMap<i32, TeamHistory>,
    lg: LeagueAvgs,
    tk: i32,
    lg_alliance: f32,
    elo: HashMap<i32, f32>,
    prestige: HashMap<i32, f32>,
    opr_prior: HashMap<i32, [f32; OPR_CH]>,
    reliability: HashMap<i32, f32>,
    h2h_rec: PairRec,
    partner_rec: PairRec,
    members: Vec<Member>,
}

impl Predictor {
    pub fn load(matches_path: &str) -> anyhow::Result<Self> {
        let gpu = default_device();
        let raw = std::fs::read_to_string(matches_path)?;
        let mut matches: Vec<Match> = serde_json::from_str(&raw)?;
        matches.sort_by(|a, b| a.competition_week.cmp(&b.competition_week)
            .then(a.event_key.cmp(&b.event_key)).then(a.match_number.cmp(&b.match_number)));

        let histories = build_team_histories(&matches);
        let league_avgs = build_league_avgs(&matches);
        let (_, elo)         = compute_elo_snapshots(&matches);
        let (_, prestige)    = compute_prestige_snapshots(&matches);
        let (_, opr_prior)   = compute_opr_snapshots(&matches);
        let (_, reliability) = compute_reliability_snapshots(&matches);
        let (_, h2h_rec)     = compute_h2h_snapshots(&matches);
        let (_, partner_rec) = compute_partner_snapshots(&matches);

        let tk = *league_avgs.keys().max().ok_or_else(|| anyhow::anyhow!("no matches"))?;
        let lg = league_avgs[&tk];
        let lg_alliance = (lg.auto_mean + lg.teleop_mean + lg.endgame_mean).max(1.0);

        let n = std::fs::read_to_string("MEMBERS").ok()
            .and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(1).max(1);
        let mut members = Vec::new();
        for k in 0..n {
            let (mp, np) = (format!("model_{k}.safetensors"), format!("norm_{k}.json"));
            let (mp, np) = if std::path::Path::new(&mp).exists() { (mp, np) }
                           else { (MODEL_PATH.to_string(), NORM_PATH.to_string()) };
            let mut vm = VarMap::new();
            let vb = VarBuilder::from_varmap(&vm, DType::F32, &gpu);
            let net = MatchNet::new(vb, INPUT_DIM)?;
            vm.load(&mp)?;
            let norm: NormStats = serde_json::from_str(&std::fs::read_to_string(&np)?)?;
            members.push(Member { _vm: vm, net, norm });
        }
        println!("predictor ready: {} ensemble member(s), features as of tk {}", members.len(), tk);

        Ok(Predictor { gpu, histories, lg, tk, lg_alliance, elo, prestige, opr_prior,
                       reliability, h2h_rec, partner_rec, members })
    }

    // (P(red wins), predicted red total, predicted blue total), ensemble mean.
    pub fn predict(&self, red: [i32; 3], blue: [i32; 3]) -> anyhow::Result<(f32, f32, f32)> {
        let g  = |m: &HashMap<i32, f32>, t: i32| *m.get(&t).unwrap_or(&0.0);
        let ge = |t: i32| *self.elo.get(&t).unwrap_or(&ELO_INIT);
        let elo_red  = [ge(red[0]),  ge(red[1]),  ge(red[2])];
        let elo_blue = [ge(blue[0]), ge(blue[1]), ge(blue[2])];
        let red_sum:  f32 = elo_red.iter().sum();
        let blue_sum: f32 = elo_blue.iter().sum();
        let elo = EloSnapshot {
            red: elo_red, blue: elo_blue, red_sum, blue_sum,
            e_red: 1.0 / (1.0 + 10f32.powf((blue_sum - red_sum) / 400.0)),
        };
        let pres = PrestigeSnapshot {
            red:  [g(&self.prestige, red[0]),  g(&self.prestige, red[1]),  g(&self.prestige, red[2])],
            blue: [g(&self.prestige, blue[0]), g(&self.prestige, blue[1]), g(&self.prestige, blue[2])],
        };
        let to = |t: i32| self.opr_prior.get(&t).map(TeamOpr::from_ch).unwrap_or_default();
        let opr = OprSnapshot {
            red:  [to(red[0]),  to(red[1]),  to(red[2])],
            blue: [to(blue[0]), to(blue[1]), to(blue[2])],
        };
        let rl = ReliabilitySnapshot {
            red:  [g(&self.reliability, red[0]),  g(&self.reliability, red[1]),  g(&self.reliability, red[2])],
            blue: [g(&self.reliability, blue[0]), g(&self.reliability, blue[1]), g(&self.reliability, blue[2])],
        };
        let ie = InEventSnapshot::default();

        let (mut hs, mut hc) = (0.0f32, 0.0f32);
        for &r in &red { for &b in &blue {
            let (key, red_lo) = if r < b { ((r, b), true) } else { ((b, r), false) };
            if let Some(&(ew, cnt)) = self.h2h_rec.get(&key) { if cnt > 0.0 {
                hs += if red_lo { ew } else { 1.0 - ew }; hc += 1.0;
            }}
        }}
        let h2h = H2hSnapshot { red_winrate: if hc > 0.0 { hs / hc } else { 0.5 }, count: hc };

        let syn_of = |t: [i32; 3]| {
            let pk = |a: i32, b: i32| if a < b { (a, b) } else { (b, a) };
            let (mut ss, mut cc) = (0.0f32, 0.0f32);
            for (a, b) in [(t[0], t[1]), (t[0], t[2]), (t[1], t[2])] {
                if let Some(&(ew, cnt)) = self.partner_rec.get(&pk(a, b)) { if cnt > 0.0 { ss += ew; cc += 1.0; } }
            }
            (if cc > 0.0 { ss / cc } else { 0.5 }, cc)
        };
        let (red_syn, red_cnt)   = syn_of(red);
        let (blue_syn, blue_cnt) = syn_of(blue);
        let syn = PartnerSnapshot { red_syn, red_cnt, blue_syn, blue_cnt };

        let (red_teams, blue_teams, derived) = assemble_row(
            &self.lg, self.tk, &self.histories, red, blue, &elo, &pres, &opr, &ie, &rl, &h2h, &syn);

        let mut row = [0f32; INPUT_DIM];
        let mut off = 0;
        for tb in red_teams.iter().chain(blue_teams.iter()) {
            row[off..off + PER_TEAM_DIM].copy_from_slice(tb);
            off += PER_TEAM_DIM;
        }
        row[off..off + N_DERIVED].copy_from_slice(&derived);

        let (mut p, mut pr, mut pb) = (0.0f32, 0.0f32, 0.0f32);
        for m in &self.members {
            let mut x = row;
            for c in 0..INPUT_DIM { x[c] = (x[c] - m.norm.means[c]) / m.norm.stddevs[c]; }
            let t = Tensor::from_vec(x.to_vec(), (1, INPUT_DIM), &self.gpu)?;
            let out: Vec<f32> = m.net.forward(&t, false)?
                .to_device(&Device::Cpu)?.to_vec2::<f32>()?.into_iter().flatten().collect();
            p  += win_prob(out[0] - out[1], m.norm.margin_sigma);
            pr += out[0] * self.lg_alliance;
            pb += out[1] * self.lg_alliance;
        }
        let n = self.members.len() as f32;
        Ok((p / n, pr / n, pb / n))
    }
}

fn parse_triple(s: &str) -> Option<[i32; 3]> {
    let v: Vec<i32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    if v.len() == 3 { Some([v[0], v[1], v[2]]) } else { None }
}

fn handle(url: &str, predictor: &Predictor) -> String {
    let q = url.splitn(2, '?').nth(1).unwrap_or("");
    let (mut red, mut blue) = (None, None);
    for kv in q.split('&') {
        let mut it = kv.splitn(2, '=');
        match (it.next(), it.next()) {
            (Some("red"),  Some(v)) => red  = parse_triple(v),
            (Some("blue"), Some(v)) => blue = parse_triple(v),
            _ => {}
        }
    }
    let (Some(red), Some(blue)) = (red, blue) else {
        return "{\"error\":\"need ?red=a,b,c&blue=d,e,f (3 team numbers each)\"}".to_string();
    };
    match predictor.predict(red, blue) {
        Ok((p, pr, pb)) =>
            format!("{{\"pred\":{p:.5},\"points_red\":{pr:.2},\"points_blue\":{pb:.2}}}"),
        Err(e) => format!("{{\"error\":{:?}}}", e.to_string()),
    }
}

fn serve(port: u16, matches_path: &str) -> anyhow::Result<()> {
    let predictor = Predictor::load(matches_path)?;
    let addr = format!("127.0.0.1:{port}");
    let server = tiny_http::Server::http(&addr)
        .map_err(|e| anyhow::anyhow!("bind {addr}: {e}"))?;
    println!("first_combust predictor listening on http://{addr}");
    println!("  GET /predict?red=254,1114,118&blue=2056,148,33");
    for req in server.incoming_requests() {
        let body = handle(req.url(), &predictor);
        let hdr = tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
        let _ = req.respond(tiny_http::Response::from_string(body).with_header(hdr));
    }
    Ok(())
}
