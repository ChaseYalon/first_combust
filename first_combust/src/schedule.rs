// --schedule mode: pull an event's match schedule from The Blue Alliance, keep the matches a
// given team plays in, and run each one through the First_combust predictor.

use std::io::{self, Write};
use serde::Deserialize;
use crate::nn::Predictor;

#[derive(Deserialize)]
struct TbaMatch {
    comp_level: String,
    set_number: i32,
    match_number: i32,
    alliances: Alliances,
}

#[derive(Deserialize)]
struct Alliances { red: Side, blue: Side }

#[derive(Deserialize)]
struct Side { team_keys: Vec<String> }

fn prompt(label: &str) -> anyhow::Result<String> {
    print!("{label}");
    io::stdout().flush()?;
    let mut line = String::new();
    io::stdin().read_line(&mut line)?;
    Ok(line.trim().to_string())
}

fn api_key() -> anyhow::Result<String> {
    ["TBA", "TBA_AUTH_KEY"].iter().find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty()))
        .ok_or_else(|| anyhow::anyhow!(
            "TBA key undefined. Set the TBA environment variable (get a key at https://www.thebluealliance.com/account)"))
}

fn teams(side: &Side) -> Option<[i32; 3]> {
    let v: Vec<i32> = side.team_keys.iter()
        .filter_map(|k| k.trim_start_matches("frc").parse().ok()).collect();
    (v.len() == 3).then(|| [v[0], v[1], v[2]])
}

fn fetch_schedule(event: &str, key: &str) -> anyhow::Result<Vec<TbaMatch>> {
    let url = format!("https://www.thebluealliance.com/api/v3/event/{event}/matches/simple");
    let mut matches: Vec<TbaMatch> = ureq::get(&url)
        .set("X-TBA-Auth-Key", key)
        .call()
        .map_err(|e| match e {
            ureq::Error::Status(401, _) => anyhow::anyhow!("TBA rejected the API key (401)"),
            ureq::Error::Status(404, _) => anyhow::anyhow!("event '{event}' not found on TBA (404)"),
            e => anyhow::anyhow!("TBA request failed: {e}"),
        })?
        .into_json()?;
    let order = |c: &str| ["qm", "ef", "qf", "sf", "f"].iter().position(|x| *x == c).unwrap_or(9);
    matches.sort_by_key(|m| (order(&m.comp_level), m.set_number, m.match_number));
    Ok(matches)
}

fn label(m: &TbaMatch) -> String {
    match m.comp_level.as_str() {
        "qm" => format!("Qual {}", m.match_number),
        "f" => format!("Final {}", m.match_number),
        c => format!("{} {}-{}", c.to_uppercase(), m.set_number, m.match_number),
    }
}

pub fn run(matches_path: &str) -> anyhow::Result<()> {
    let key = api_key()?;
    let event = prompt("Enter event code (e.g. 2026njmo): ")?.to_lowercase();
    let team: i32 = prompt("Enter team number (e.g. 1234): ")?.trim_start_matches("frc").parse()
        .map_err(|_| anyhow::anyhow!("team must be a number"))?;

    let schedule = fetch_schedule(&event, &key)?;
    let mine: Vec<(&TbaMatch, [i32; 3], [i32; 3])> = schedule.iter().filter_map(|m| {
        let (r, b) = (teams(&m.alliances.red)?, teams(&m.alliances.blue)?);
        (r.contains(&team) || b.contains(&team)).then_some((m, r, b))
    }).collect();
    if mine.is_empty() {
        anyhow::bail!("no matches found for team {team} at {event} ({} matches in schedule)", schedule.len());
    }

    let predictor = Predictor::load(matches_path)?;
    println!("\nTeam {team} at {event}: {} matches", mine.len());
    for (m, red, blue) in mine {
        let (p, pr, pb) = predictor.predict(red, blue)?;
        let winner = if p >= 0.5 { "Red" } else { "Blue" };
        println!("{:<10} {:.0} to {:.0} [{winner}]  (red {red:?} vs blue {blue:?}, red win {:.0}%)",
                 label(m), pr, pb, p * 100.0);
    }
    Ok(())
}
