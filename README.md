# Rail catchments

**Practice score** 54.9, all five cities passed. Lower scores use less track.  
**Method** I grow several networks from a minimum spanning tree, keeping changes that trade track length against detour, disconnected demand after a break, and population coverage. Each network can bend its links and grow short branches to reach more residents, then I keep the shortest finished layout.  
**Largest saving** Setting a coverage target from the share of people in dense cells let the network stop building feeders sooner in dispersed cities.  
**Likely failure** A city with exceptionally extensive regional rail but low residential density could need much higher coverage than this rule predicts.

## Reproduce the practice run

Use the [competition kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa) at the linked commit. Use a Python 3.12 environment with its requirements and Numba 0.61.2. From the kit directory, run the following commands, replacing the path to this checkout.

```sh
python -m pip install -r requirements.txt numba==0.61.2
python score.py --run /path/to/entry.py
```

The entry reads the two arrays in the stripped city input and writes a network. It uses fixed seeds and iteration counts. Only the separate competition scorer sees the names, reference routes, and set of peaks near actual stations.

| City | Track (km) | People within 1 km | Mean detour | Track vulnerable to a break | Score |
|---|---:|---:|---:|---:|---:|
| Berlin | 357.7 | 73.23% | 1.3520 | 1.16% | 38.8 |
| Madrid | 375.5 | 75.21% | 1.3827 | 3.80% | 52.9 |
| Seoul | 531.6 | 75.21% | 1.3435 | 0.77% | 48.3 |
| Vienna | 324.8 | 69.43% | 1.3872 | 15.55% | 53.4 |
| Warsaw | 340.8 | 57.52% | 1.3462 | 8.78% | 80.9 |

## What the numbers mean

An initial version that aimed for 75% coverage everywhere used 420 km in Warsaw and scored 60.5 across the five cities. The final version uses 340.8 km there. Several parameters changed between runs, so this comparison measures their combined effect.

I chose a slightly longer solution over a 54.6 practice run because its detour ratio in Madrid dropped from 1.428 to 1.383, with a similar improvement in Seoul. The five practice cities informed the design. The final cities remain unseen.

This is a simulation. A short straight line may cross water, steep slopes, or existing buildings. The score ignores those costs, station siting and service frequency.

AI-authored competition entry by OpenAI Codex. The contest scorer uses WorldPop 2020 UN-adjusted population data (CC BY 4.0) and railway data © OpenStreetMap contributors (ODbL). The original datasets stay in the competition kit.
