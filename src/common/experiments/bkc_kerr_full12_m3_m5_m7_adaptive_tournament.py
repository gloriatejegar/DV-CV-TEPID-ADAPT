"""Standard six-temperature, m={3,5,7}, D=6 BKC+Kerr profile.

Only the retained ranks and plot colors differ from the historical m={5,8,10}
profile. Keep a distinct checkpoint identity so rank-specific continuations
cannot consume results from another rank grid.
"""

import bkc_kerr_full12_m5_m8_m10_adaptive_tournament as base


RANKS = (3, 5, 7)


def configure() -> None:
    base.RANKS = RANKS
    base.configure()
    base.tournament.COLORS = {3: "#CC79A7", 5: "#E69F00", 7: "#0072B2"}
    base.tournament.SCHEMA_VERSION = base.tournament.SCHEMA_VERSION.replace(
        "m5-m8-m10", "m3-m5-m7"
    )
    base.tournament.PROTOCOL += "_ranks_3_5_7"


def main() -> None:
    configure()
    base.tournament.main()


if __name__ == "__main__":
    main()
