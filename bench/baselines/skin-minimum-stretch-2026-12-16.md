# Host neighbour list reuse

This pre-rebase comparison used the host neighbour builder from 92711849 as its baseline. On 256-atom OMAT silicon NPT frames with 2° imposed rotation per frame, minimum stretch reduced builds from 20 to 2 and median graph time from 30.0 to 12.1 ms. On the original NPT trajectory both rules built twice, and on the original cell relaxation both built once. On a 13-frame 256-atom rotating sample, full ASE evaluation took 2.03 s with either rule. The crossover script reports original, translation-centred original, and candidate build counts and graph times. Pass a baseline installation directory containing turbomace/neighbors.py.

Repeating the graph benchmark against upstream `ed735e0a` gave 29.2 ms on that baseline and 12.3 ms on this branch for the same 256-atom rotating NPT frames. Build counts remained 20 and 2. The candidate won all seven paired rounds.

```sh
python bench/skin_crossover.py MODEL.tmace BASELINE_SITE_PACKAGES
```
