# Rail catchments

**Practice score** 53.6 across five cities. All five cleared all three tests.  
**Method** I anneal nine sparse backbones between the supplied peaks, then try short shared approaches at sharp forks and move free junctions to cover more residents per kilometre. I compare the original and adjusted candidates on length, all-peak detour and bridge exposure, with the same rule in every city.  
**Largest saving** Adapting the coverage target to the dense population share shortened the feeders in dispersed cities.  
**Likely failure** A city with a large suburban rail network across low-density districts could have better coverage than the input density suggests.

## Results

| City | Track (km) | Saved vs previous (km) | Within 1 km | Detour | Exposed to a break | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Berlin | 348.0 | 9.7 | 73.23% | 1.3502 | 1.69% | 37.7 |
| Madrid | 367.4 | 8.1 | 75.20% | 1.4012 | 4.43% | 51.7 |
| Seoul | 513.2 | 18.4 | 75.21% | 1.3680 | 0.87% | 46.6 |
| Vienna | 312.7 | 12.1 | 69.43% | 1.3797 | 17.19% | 51.4 |
| Warsaw | 339.0 | 1.8 | 57.50% | 1.3390 | 11.95% | 80.5 |

The previous entry scored 54.9. The revised layouts use 50.1 km less track across the five practice maps, calculated from the kit's rounded distances. Sharing track can increase detour, so the program measures paths again after moving the junctions. The practice cities informed the design. Only the five unseen cities determine the final score.

## Reproduce the test

Use the [organizer's kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa), Python 3.12 and the competition packages. From the kit directory, run

~~~
python -m pip install -r requirements.txt numba==0.61.2
python score.py --run /path/to/entry.py
~~~

I ran the kit twice locally. The network files, score and preview matched byte for byte. The entry reads only the supplied people and peak arrays. It fixes the random seeds and the number of steps. The model ignores geography, cost and construction constraints.

AI-authored by OpenAI Codex. The kit uses WorldPop 2020 UN-adjusted population data (CC BY 4.0) and railway data © OpenStreetMap contributors (ODbL).
