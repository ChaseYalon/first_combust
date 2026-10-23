# FirstCombust - ALPHA_0.0.1_SEN

An FRC alliance selection helper, brought to you by FRC 5113.

FirstCombust predicts the best picks during an FRC alliance selection. It runs a
local predictor server, simulates thousands of possible alliance combinations for
your team, and ranks the available teams by their expected placement points.

## About the data files

The repository ships with binary blobs and JSON files that may look like random
noise. They are the trained model and supporting data for the neural net
evaluator (`first_combust_eval`), which is what lets the predictor reach greater
than 80% accuracy.

## Getting started

Run the executable to start the predictor:

```console
PS C:\Lemons\FirstCombust> .\first_combust.exe
Predictor is up on http://127.0.0.1:5113
```

You then interact with FirstCombust through its prompt (`>`).

## Evaluating a team's schedule (`--schedule`)

The predictor binary can pull an event's match schedule straight from The Blue
Alliance, keep only the matches a given team plays in, and predict each one.

```console
$ export TBA=<your TBA read key>
$ cd first_combust
$ cargo run --release -- --schedule
Enter event code (e.g. 2026njmo): 2026njmo
Enter team number (e.g. 1234): 1234

Team 1234 at 2026njmo: 12 matches
Qual 3     96 to 88 [Red]  (red [1234, 254, 118] vs blue [2056, 148, 33], red win 61%)
```

Output per match is `Red Score to Blue Score [Winning alliance]`, followed by
the team numbers and red's win probability. Matches are listed quals first, then
playoffs.

- The schedule comes from the TBA v3 API (`/event/{code}/matches/simple`), which
  serves JSON; TBA has no CSV endpoint.
- The API key is read from the `TBA` environment variable (`TBA_AUTH_KEY` also
  works) and sent as the `X-TBA-Auth-Key` header. It is never stored or logged.
- Run it from the `first_combust/` directory so `matches.json`, the model and
  `norm` files are found. Existing modes (`--serve`, `--train`, `--test`) are unchanged.
- Unplayed matches work too: scores are predictions, not results.

## Commands

| Command | Description |
| --- | --- |
| `config` | Set the event code and your team number |
| `run` | Simulate alliances and list the best first-pick options |
| `update` | Record a pick that just happened (`<team> picked <team>`) |
| `undo` | Revert the most recently recorded pick |
| `picks` | Show all recorded picks |
| `clear_config` | Clear the config and all recorded picks |
| `die` | Exit FirstCombust |
| `help` | Print Available commands |

## Example session

```console
> config
Enter your event: 2026pahat
Enter your team: 341

> run
Team 341 captain of alliance number 1
[######################################--] 600/625  (249 valid)
Generated 250 possible sets of 8 alliances for team 341
First pick options, by best expected placement points:
   1089  ->  16.37
  10070  ->  15.57
   1168  ->  15.54
    486  ->  15.31
    427  ->  15.16
   ...
Best available: 16.37

> update
What team just picked: 272
Who did they pick: 5113
Recorded: 272 picked 5113

> undo
Undid: 272 picked 5113

> update
What team just picked: 272
Who did they pick: 321
Recorded: 272 picked 321

> run
Team 341 captain of alliance number 1
[######################################--] 552/576  (239 valid)
Generated 240 possible sets of 8 alliances for team 341
First pick options, by best expected placement points:
   1089  ->  15.48
   1168  ->  14.34
  10979  ->  13.97
    486  ->  13.95
  10070  ->  13.95
   ...
Best available: 15.48

> picks
  1. 272 picked 321

> clear_config
Config and recorded picks cleared

> die
```

## Notes
- In order for it to run, you have to have a TBA access key saved to the environment variable "TBA", these are free to generate [here](https://www.thebluealliance.com/account)
- This is only works for alliance captains, if you are looking for advice as to when to decline, look [here]((https://www.chiefdelphi.com/t/when-do-you-decline-an-equation-to-decline-in-alliance-selection-win-probability/522392))
- As of now it requires a network connection, although offline modes MAY be available in the future
