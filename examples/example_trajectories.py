"""Reproduce two trajectories from ESA's GTOP solution tables."""

import numpy as np

from enoppy import cec


# https://www.esa.int/gsp/ACT/projects/gtop/messenger_full/
MESSENGER = [
    2037.988113275762, 4.049999232931753, 0.5566829536400656, 0.6344224184634203,
    451.6154955488983, 224.69404452813012, 221.3756515567178, 269.5736826018281,
    267.38440535525694, 529.6311217156418, 0.6432698592846671, 0.7176214579507305,
    0.6958555222750508, 0.7298394124875811, 0.7284545680065408, 0.8700569119728105,
    1.6935975379627346, 1.1000000008713844, 1.050000025631254, 1.0500000188006906,
    1.0500027528430806, 2.7728139259183884, 1.5680709954767886, 2.6564658549932507,
    -1.5735700305607032, -1.5763375128445924,
]
# https://www.esa.int/gsp/ACT/projects/gtop/cassini2/
CASSINI = [
    -779.046753814506, 3.25911446832345, 0.525976214695235, 0.38086496458657,
    167.378952534645, 424.028254165204, 53.2897409769205, 589.766954923325,
    2200, 0.769483451363201, 0.513289529822621, 0.0274175362264024,
    0.263985256705873, 0.599984695281461, 1.34877968657176, 1.05,
    1.30730278372017, 69.8090142993495, -1.5937371121191, -1.95952512232447,
    -1.55498859283059, -1.5134625299674,
]


def describe_mission(code, candidate, published):
    problem = cec.get_problem(2011, code)
    assert np.all((problem.lb <= candidate) & (candidate <= problem.ub))
    total = problem.evaluate(candidate)[0]
    np.testing.assert_allclose(total, published, atol=0.0005, rtol=0)
    print(problem.name, " -> ".join(problem.sequence))
    labels = [f"Burn on leg {i}" for i in range(1, len(problem.sequence))]
    if code == "F13":
        labels.insert(0, "Launch excess")
    labels.append("Arrival")
    for label, cost in zip(labels, problem.delta_v(candidate)):
        print(f"{label:16} {cost:.6f} km/s")
    print(f"Total delta-v    {total:.3f} km/s")


if __name__ == "__main__":
    describe_mission("F12", MESSENGER, 2.970)
    describe_mission("F13", CASSINI, 8.385)
