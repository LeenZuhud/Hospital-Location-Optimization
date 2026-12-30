# Hospital location optimisation (ENCS3340 Project 1)

Needs Python 3.9+ with numpy, scipy and matplotlib:

    pip install numpy scipy matplotlib

Run one algorithm (hc, sa or ga) on the baseline instance:

    python hospital.py --algo sa --lam 50

Run it on your own data:

    python hospital.py --algo ga --lam 10 --input instance.json --out result.json

instance.json format:

    {"points": [[x, y], ...], "weights": [w, ...], "candidates": [[x, y], ...]}

The output lists the chosen site indices and coordinates, the cost, the number of
hospitals, distances and runtime.

Reproduce all tables and figures (about 5 minutes):

    python experiments.py
