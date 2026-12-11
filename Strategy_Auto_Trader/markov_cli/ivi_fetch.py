"""CLI entry point for one FTSE IVI reading via the vendored replica (Strategy_Auto_Trader/ivi/).

Run as a subprocess from live_daemon.py (see _fetch_live_ivi_subprocess),
never imported directly into the daemon process -- same reasoning as
ibkr_reconcile.py's subprocess isolation: this module's ib_async
connection must never share the daemon's own event loop or execution
connection. Prints {"vftse": <float>} as JSON on stdout on success.
"""

import argparse
import json
import sys

from ..ivi.vftse_calculator import connect, fetch_and_compute_ftse

# Continues the client-id numbering the standalone Build_IVI_VFTSE_Replica
# checkout already uses on the same shared IB Gateway (779 interactive, 780
# validate_spx_vix, 795 nightly_run) -- must stay clear of those and of
# this project's own low client ids (1-11, see ibkr_data_reconcile).
DEFAULT_CLIENT_ID = 796


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-id", type=int, default=DEFAULT_CLIENT_ID)
    args = parser.parse_args()

    ib = connect(client_id=args.client_id)
    try:
        result = fetch_and_compute_ftse(ib)
    finally:
        ib.disconnect()

    print(json.dumps({"vftse": result["vftse"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
