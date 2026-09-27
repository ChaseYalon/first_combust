mod alliance_selector;

use std::collections::HashMap;
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use std::env;
use serde::Deserialize;
use std::io::{self, Write};
#[derive(Deserialize, Debug)]
struct ApiTeam {
    #[serde(rename = "team_key")]
    team_name: String,
}
#[derive(Deserialize, Debug)]
struct ApiEval {
    pred: f64,
    points_red: f64,
    points_blue: f64
}

type Dist = [f64; 9];
struct Predictor {
    agent: ureq::Agent,

    cache: HashMap<[usize; 6], f64>,
}

impl Predictor {
    fn new() -> Self {
        Predictor { agent: ureq::agent(), cache: HashMap::new() }
    }

    /// P(red beats blue) per the predictor, cached.
    fn win_prob(
        &mut self,
        scenario: &[Alliance],
        red: usize,
        blue: usize,
    ) -> Result<f64, Box<dyn std::error::Error>> {
        let r = alliance_of(scenario, red);
        let b = alliance_of(scenario, blue);
        let key = [
            r.captain, r.first_pick, r.second_pick,
            b.captain, b.first_pick, b.second_pick,
        ];
        if let Some(&p) = self.cache.get(&key) {
            return Ok(p);
        }
        let resp: ApiEval = self
            .agent
            .get(&format!(
                "http://127.0.0.1:5113/predict?red={},{},{}&blue={},{},{}",
                r.captain, r.first_pick, r.second_pick,
                b.captain, b.first_pick, b.second_pick
            ))
            .call()?
            .into_json()?;
        self.cache.insert(key, resp.pred);
        Ok(resp.pred)
    }
}

fn seed(n: usize) -> Dist {
    let mut d = [0.0; 9];
    d[n] = 1.0;
    return d
}

fn alliance_of(scenario: &[Alliance], number: usize) -> &Alliance {
    scenario.iter().find(|a| a.number == number).expect("alliance number 1..=8")
}

/// Play a match between two slot distributions, assuming the two slots are
/// independent. Returns `(winner_dist, loser_dist)`, each renormalised to sum 1
/// after dropping the impossible "alliance plays itself" mass.
fn play(
    scenario: &[Alliance],
    a: &Dist,
    b: &Dist,
    pred: &mut Predictor,
) -> Result<(Dist, Dist), Box<dyn std::error::Error>> {
    let mut win = [0.0; 9];
    let mut lose = [0.0; 9];
    for i in 1..9 {
        if a[i] == 0.0 {
            continue;
        }
        for j in 1..9 {
            if b[j] == 0.0 || i == j {
                continue;
            }
            let joint = a[i] * b[j];
            let pi = pred.win_prob(scenario, i, j)?; // P(i beats j)
            win[i] += joint * pi;
            win[j] += joint * (1.0 - pi);
            lose[j] += joint * pi;
            lose[i] += joint * (1.0 - pi);
        }
    }
    let s: f64 = win.iter().sum();
    if s > 0.0 {
        for x in win.iter_mut() {
            *x /= s;
        }
        for x in lose.iter_mut() {
            *x /= s;
        }
    }
    Ok((win, lose))
}

/// Probability that `alliance` (by number) contains `target_team`.
fn holds(scenario: &[Alliance], dist: &Dist, target_team: usize) -> f64 {
    (1..9)
        .filter(|&n| alliance_of(scenario, n).contains(target_team))
        .map(|n| dist[n])
        .sum()
}
#[derive(Debug, Clone)]
struct Alliance {
    pub number: usize,
    pub captain: usize,
    pub first_pick: usize,
    pub second_pick: usize
}
impl Alliance {
    pub fn new() -> Alliance {
        return Alliance { number: 0, captain: 0, first_pick: 0, second_pick: 0 };
    }
    pub fn contains(&self, team: usize) -> bool {
        return self.captain == team || self.first_pick == team || self.second_pick == team;
    }
}
fn run_draft(
    event_id: &str,
    mut alliances: Vec<Alliance>,
    mut pool: Vec<usize>,
    our_number: usize,
    force_first: Option<usize>,
    force_second: Option<usize>,
    known: &[(usize, usize)],
) -> Result<Option<Vec<Alliance>>, Box<dyn std::error::Error>> {
    alliances.sort_by_key(|a| a.number);
    let reserved: Vec<usize> = known.iter().map(|(_, t)| *t).collect();
    let n = alliances.len();
    let order = (0..n).chain((0..n).rev());
    for (turn, idx) in order.enumerate() {
        let is_first_pick = turn < n;
        let captain = alliances[idx].captain;
        let my_number = alliances[idx].number;
        let ours = my_number == our_number;

        let known_pick = {
            let mut made = known.iter().filter(|(pk, _)| *pk == captain).map(|(_, t)| *t);
            if is_first_pick { made.next() } else { made.nth(1) }
        };
        let forced = known_pick.or(match (ours, is_first_pick) {
            (true, true) => force_first,
            (true, false) => force_second,
            _ => None,
        });

        let pick = match forced {
            Some(team) => {
                if pool.contains(&team) {
                    Some(team)
                } else if let Some(vac) = alliances.iter().position(|a| {
                    a.captain == team && a.number != my_number && a.first_pick == 0
                }) {
                    // `team` is still an unpicked captain of a lower alliance: they
                    // get poached, and the next team on the board takes their seat
                    // (FRC: highest-ranked team not yet on an alliance).
                    let Some(promoted) =
                        pool.iter().copied().find(|t| !reserved.contains(t))
                    else {
                        return Ok(None);
                    };
                    pool.retain(|t| *t != promoted);
                    alliances[vac].captain = promoted;
                    Some(team)
                } else {
                    return Ok(None); // forced pick already gone -> not a real board
                }
            }
            None => {
                // Guess this captain's pick, but never hand them a team that a
                // different alliance actually picked in real life.
                let avail: Vec<usize> =
                    pool.iter().copied().filter(|t| !reserved.contains(t)).collect();
                alliance_selector::compute_optimal_alliance(event_id, captain, &avail)?
                    .map(|opt| opt.first_pick)
            }
        };

        let Some(pick) = pick else { continue };
        pool.retain(|t| *t != pick);
        if is_first_pick {
            alliances[idx].first_pick = pick;
        } else {
            alliances[idx].second_pick = pick;
        }
    }
    Ok(Some(alliances))
}


struct ServerGuard(Child);
impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn assert_or_panic(condition: bool, message: &str) {
    if !condition {
        panic!("{}", message);
    }
}

fn eval_scenario(
    scenario: &[Alliance],
    target_team: usize,
    pred: &mut Predictor,
) -> Result<f64, Box<dyn std::error::Error>> {
    // Upper-bracket round 1
    let (w1, l1) = play(scenario, &seed(1), &seed(8), pred)?;
    let (w2, l2) = play(scenario, &seed(4), &seed(5), pred)?;
    let (w3, l3) = play(scenario, &seed(2), &seed(7), pred)?;
    let (w4, l4) = play(scenario, &seed(3), &seed(6), pred)?;
    // Upper round 2 / lower round 1
    let (w7, l7) = play(scenario, &w1, &w2, pred)?;
    let (w8, l8) = play(scenario, &w3, &w4, pred)?;
    let (w5, _l5) = play(scenario, &l1, &l2, pred)?;
    let (w6, _l6) = play(scenario, &l3, &l4, pred)?;
    // Upper final + lower round 2
    let (w11, l11) = play(scenario, &w7, &w8, pred)?;
    let (w10, _l10) = play(scenario, &l8, &w5, pred)?;
    let (w9, _l9) = play(scenario, &l7, &w6, pred)?;
    // Lower round 3, lower final, grand final
    let (w12, l12) = play(scenario, &w10, &w9, pred)?;
    let (w13, l13) = play(scenario, &w12, &l11, pred)?;
    let (finals_w, finals_l) = play(scenario, &w11, &w13, pred)?;

    let p1 = holds(scenario, &finals_w, target_team);
    let p2 = holds(scenario, &finals_l, target_team);
    let p3 = holds(scenario, &l13, target_team);
    let p4 = holds(scenario, &l12, target_team);

    Ok(30.0 * p1 + 25.0 * p2 + 13.0 * p3 + 7.0 * p4)
}
fn run_predictor(
    event_id: &str,
    team: usize,
    known: &[(usize, usize)],
) -> Result<(), Box<dyn std::error::Error>> {
    let tba_key = env::var("TBA").map_err(|_| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "TBA key undefined. Set the TBA environment variable before running predictions.",
        )
    })?;
    let resp: serde_json::Value = ureq::get(&format!("https://www.thebluealliance.com/api/v3/event/{event_id}/rankings"))
        .set("X-TBA-Auth-Key", &tba_key)
        .call()?
        .into_json()?;

    let mut rankings: Vec<usize> = if let Some(rankings_value) = resp.get("rankings") {
        let api_teams: Vec<ApiTeam> = serde_json::from_value(rankings_value.clone())?;
        api_teams.iter().map(|f| {
            let name: String = f.team_name.clone().chars().skip(3).collect();
            name.parse().unwrap()
        }).collect()
       
    } else {
        panic!("[Error] Key not found");
    };
    assert_or_panic(rankings.contains(&team), "[Error] Team is not in event specified");
    let mut alliances: Vec<Alliance> = vec![];
    for i in 0..8{
        alliances.push(Alliance::new());
        alliances.last_mut().unwrap().captain = rankings[i];
        alliances.last_mut().unwrap().number = i + 1;
    }
    rankings.drain(0..8);
    let mut alliance_number: usize = 0;
    for alliance in &alliances {
        if alliance.captain == team {
            println!("Team {team} captain of alliance number {}", alliance.number);
            alliance_number = alliance.number;
        }
    }
    assert_or_panic(alliance_number > 0, &format!("[ERROR] {team} is not a captain"));

    alliances.sort_by_key(|a| a.number);

    // Sanity-check the recorded live-draft picks against the actual field, so a
    // typo doesn't just silently produce "0 valid" scenarios.
    let captains: Vec<usize> = alliances.iter().map(|a| a.captain).collect();
    let mut bad = false;
    for &(picker, picked) in known {
        if !captains.contains(&picker) {
            println!("[error] recorded pick {picker} -> {picked}: team {picker} is not one of the 8 alliance captains");
            bad = true;
        }
        // `picked` may be a rank-9+ team OR a lower-seeded alliance captain
        // (who is then poached, and the next team on the board takes their seat).
        if picked == team {
            println!("[error] recorded pick {picker} -> {picked}: that's your team; if you get poached the analysis no longer applies");
            bad = true;
        } else if !rankings.contains(&picked) && !captains.contains(&picked) {
            println!("[error] recorded pick {picker} -> {picked}: team {picked} is not at this event");
            bad = true;
        }
    }
    if bad {
        println!("Fix the recorded picks with \"undo\" and \"update\", then \"run\" again.");
        return Ok(());
    }

    let our_known: Vec<usize> = known.iter().filter(|(pk, _)| *pk == team).map(|(_, t)| *t).collect();
    let taken_by_others: Vec<usize> =
        known.iter().filter(|(pk, _)| *pk != team).map(|(_, t)| *t).collect();
    let open: Vec<usize> = rankings.iter().copied().filter(|t| !taken_by_others.contains(t)).collect();
    let first_candidates: Vec<usize> = match our_known.first() {
        Some(&t) => vec![t],
        None => open.clone(),
    };
    let second_candidates: Vec<usize> = match our_known.get(1) {
        Some(&t) => vec![t],
        None => open.clone(),
    };

    let mut scenarios: Vec<Vec<Alliance>> = vec![];
    let total = first_candidates.len() * second_candidates.len();
    let mut done = 0usize;
    for &first in &first_candidates {
        for &second in &second_candidates {
            if first == second {
                continue;
            }
            done += 1;
            let filled = done * 40 / total.max(1);
            print!(
                "\r[{}{}] {}/{}  ({} valid)",
                "#".repeat(filled),
                "-".repeat(40 - filled),
                done,
                total,
                scenarios.len()
            );
            use std::io::Write;
            std::io::stdout().flush().ok();
            if let Some(board) = run_draft(
                event_id,
                alliances.clone(),
                rankings.clone(),
                alliance_number,
                Some(first),
                Some(second),
                known,
            )? {
                scenarios.push(board);
            }
        }
    }
    println!(
        "\nGenerated {} possible sets of 8 alliances for team {team}",
        scenarios.len()
    );
    let mut pred = Predictor::new();
    let mut best_by_first_pick: HashMap<usize, f64> = HashMap::new();
    let mut best_point_val = f64::NEG_INFINITY;
    for scenario in &scenarios {
        let res = eval_scenario(scenario, team, &mut pred)?;
        best_point_val = best_point_val.max(res);
        if let Some(ours) = scenario.iter().find(|a| a.contains(team)) {
            let slot = best_by_first_pick.entry(ours.first_pick).or_insert(f64::NEG_INFINITY);
            *slot = slot.max(res);
        }
    }
    let mut ranked: Vec<(usize, f64)> = best_by_first_pick.into_iter().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    if best_point_val <= 0.0 || ranked.is_empty() {
        println!("No first/second pick gets your alliance into the top 4.");
    } else {
        println!("First pick options, by most expected District Points:");
        for (pick, ev) in &ranked {
            println!("  {pick:>5}  ->  {ev:.2}");
        }
        println!("Best available: {best_point_val:.2}");
    }

    return Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {

    let child = Command::new("../first_combust/target/debug/first_combust.exe")
        .arg("--serve")
        .stdout(Stdio::null())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to start server, error: {e}"));
    let mut server = ServerGuard(child);

    // wait until the port actually answers
    loop {
        if std::net::TcpStream::connect("127.0.0.1:5113").is_ok() {
            break;
        }
        if let Ok(Some(status)) = server.0.try_wait() {
            panic!("predictor exited during startup: {status}");
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    println!("Predictor is up on http://127.0.0.1:5113");
    let mut event: String = "".to_string();
    let mut team: usize = 0;
    let mut known: Vec<(usize, usize)> = vec![];
    loop {
        print!("> ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin()
            .read_line(&mut input)
            .expect("Failed to read line");
        input = input.trim().to_lowercase();

        if input == "die" {
            break;
        }
        if input == "help" {
            println!("Command       Description");
            println!("------------  ------------------------------------------------------");
            println!("config        Set the event code and your team number");
            println!("run           Simulate alliances and list the best first-pick options");
            println!("update        Record a pick that just happened (<team> picked <team>)");
            println!("undo          Revert the most recently recorded pick");
            println!("picks         Show all recorded picks");
            println!("clear_config  Clear the config and all recorded picks");
            println!("die           Exit FirstCombust");
        }
        if input == "config" {
            print!("Enter your event: ");
            io::stdout().flush()?;
            let mut input = String::new();
            io::stdin()
                .read_line(&mut input)
                .expect("Failed to read line");
            input = input.trim().to_lowercase();
            event = input;

            print!("Enter your team: ");
            io::stdout().flush()?;
            let mut input = String::new();
            io::stdin()
                .read_line(&mut input)
                .expect("Failed to read line");
            input = input.trim().to_lowercase();
            team = input.parse().unwrap();
        }
        if input == "update" {
            print!("What team just picked: ");
            io::stdout().flush()?;
            let mut input = String::new();
            io::stdin()
                .read_line(&mut input)
                .expect("Failed to read line");
            input = input.trim().to_lowercase();
            let picker: usize = input.parse().unwrap();

            print!("Who did they pick: ");
            io::stdout().flush()?;
            let mut input = String::new();
            io::stdin()
                .read_line(&mut input)
                .expect("Failed to read line");
            input = input.trim().to_lowercase();
            let picked: usize = input.parse().unwrap();

            known.push((picker, picked));
            println!("Recorded: {picker} picked {picked}");
        }
        if input == "undo" {
            match known.pop() {
                Some((picker, picked)) => println!("Undid: {picker} picked {picked}"),
                None => println!("Nothing to undo"),
            }
        }
        if input == "picks" {
            if known.is_empty() {
                println!("No picks recorded");
            } else {
                for (i, (picker, picked)) in known.iter().enumerate() {
                    println!("  {}. {picker} picked {picked}", i + 1);
                }
            }
        }
        if input == "clear_config" {
            event = "".to_string();
            team = 0;
            known.clear();
            println!("Config and recorded picks cleared");
        }
        if input == "run" {
            if event == "" || team < 1 {
                println!("Please run \"config\" before \"run\"");
                continue
            }
            run_predictor(event.as_str(), team, &known)?;
        }
    }
    drop(server); // kills the predictor; ServerGuard also covers early returns
    return Ok(());
}