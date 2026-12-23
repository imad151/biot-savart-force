# Coil field and force simulation

Magnetic field and force estimates for the stacked spiral circuit-board coils in my [electromagnetic chess board](https://github.com/imad151/EMChessBoard).

| File | What it does |
|---|---|
| `coils.py` | Builds the spiral coil stack (14 turns, 9.7 mm outer diameter by default) and computes its 3D field with magpylib |
| `force_calculation.py` | Interpolates the field and estimates force on a magnet against distance |
| `plot_field.py` | Plots a horizontal slice of the field |
| `main.py` | Interactive model of a magnet above a coil |
| `bfield_3d.csv` | Saved field volume |

The full volume covers ±43.18 mm in X and Y at 100 × 100 points and 0 to 100 mm in Z at 0.1 mm steps: [Google Drive](https://drive.google.com/drive/folders/1x-X8Ml_OOTJN-vAtZMwt5Ahy8XIig7tR?usp=sharing).

Needs `numpy`, `scipy`, `pandas`, `matplotlib` and `magpylib`. Change the CSV path at the top of `force_calculation.py` and `plot_field.py` before running them.
