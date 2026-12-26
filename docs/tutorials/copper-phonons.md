# Plot the phonon bands of copper

Use `copper.tmace` from the [quickstart](../getting-started/quickstart.md) to find how the vibrational energies of crystalline copper change with wavevector. The script builds a one-atom primitive cell and relaxes its volume while preserving its fcc shape.

{download}`Download copper_phonons.py <../../examples/copper_phonons.py>` and run `python copper_phonons.py` in the directory containing `copper.tmace`. Plotting requires Matplotlib.

```{literalinclude} ../../examples/copper_phonons.py
:language: python
:end-before: phonons = Phonons
```

TurboMACE calculates forces for displacements of 0.01 Å in a 3 × 3 × 3 supercell. The resulting force constants give the phonon energies along the path Γ–X–W–K–Γ.

```{literalinclude} ../../examples/copper_phonons.py
:language: python
:start-at: phonons = Phonons
```

Compare `copper-phonons.png` with the MACE-MP-0 medium result below.

![Three copper phonon branches rise from zero at Γ, reach about 0.028 eV near X and return to zero at Γ.](../_static/tutorials/copper-phonons.png)

The primitive cell contains one atom, so there are three acoustic branches. Some overlap along symmetry directions. All three should approach zero at Γ, where a uniform displacement translates the whole crystal. To check whether the dispersion has converged, repeat with a larger supercell and compare the curves. `Phonons(..., symmetry=True)` makes that cheaper: copper then needs one displaced cell instead of six. See [Vibrations and phonons](../guide/vibrations.md#periodic-phonons) for checkpointing and the density of states.
