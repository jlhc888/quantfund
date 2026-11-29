"""Build the broker a config names (SPEC-20 §20.1). Credentials and account ids come only from the environment."""

from __future__ import annotations

import os
from collections.abc import Mapping

from quantfund.execution.broker import IdentityMismatch, Mode


def venue_account(cfg, env: Mapping[str, str] | None = None) -> str:
    v = cfg.execution.venue
    env = os.environ if env is None else env
    return v.account or env.get(f"QF_{v.broker.upper()}_ACCOUNT", "")


def make_transport(cfg, env: Mapping[str, str] | None = None):
    v = cfg.execution.venue
    env = os.environ if env is None else env
    mode = Mode(v.mode)
    acct = venue_account(cfg, env)
    if v.broker == "ib":
        from quantfund.execution.venues.ib import IBTransport

        return IBTransport(acct, v.host, v.port or (4002 if mode == Mode.PAPER else 4001), v.client_id)
    if v.broker == "alpaca":
        from quantfund.execution.venues.alpaca import LIVE_URL, PAPER_URL, AlpacaTransport, urllib_http

        key, secret = env.get("QF_ALPACA_KEY_ID", ""), env.get("QF_ALPACA_SECRET", "")
        if not key or not secret:
            raise IdentityMismatch("QF_ALPACA_KEY_ID and QF_ALPACA_SECRET are required (paper and live keys differ)")
        url = PAPER_URL if mode == Mode.PAPER else LIVE_URL
        return AlpacaTransport(urllib_http(url, key, secret), url)
    if v.broker == "moomoo":
        from quantfund.execution.venues.moomoo import MoomooTransport

        return MoomooTransport(acct, mode, v.host, v.port or 11111, v.security_firm)
    raise ValueError(f"unknown broker {v.broker}")


def make_broker(cfg, env: Mapping[str, str] | None = None, transport=None):
    """The configured venue adapter (not yet connected), or None when the config uses the paper/shadow venue."""
    from quantfund.execution.venues.base import VenueAdapter

    v = cfg.execution.venue
    if v is None:
        return None
    if v.broker == "moomoo" and v.open_style != "after_open":
        raise IdentityMismatch("moomoo has no US market-on-open order: set execution.venue.open_style: after_open "
                               "and schedule the run after the open (SPEC-20 §20.5.3)")
    return VenueAdapter(transport or make_transport(cfg, env), Mode(v.mode), venue_account(cfg, env), cfg.state_dir,
                        open_style=v.open_style, allow_short=v.allow_short, max_order_notional=v.max_order_notional)
