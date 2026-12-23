"""Email alerts: trade signals and daily roundup via SMTP."""

from __future__ import annotations

import logging

import base64
import os
import smtplib
import time
from datetime import date
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

logger = logging.getLogger(__name__)


SMTP_HOST = os.environ.get("SMTP_HOST", "smtp.mail.yahoo.com")
SMTP_PORT = int(os.environ.get("SMTP_PORT", "587"))


def _get_smtp_creds() -> tuple[str, str]:
    user = os.environ.get("SMTP_USER", "")
    password = os.environ.get("SMTP_PASSWORD", "")
    if not user or not password:
        raise RuntimeError(
            "SMTP_USER and SMTP_PASSWORD environment variables not set. "
            "For Yahoo Mail, generate an App Password at: "
            "https://login.yahoo.com/account/security/app-passwords"
        )
    return user, password


_RETRYABLE_SMTP_ERRORS = (
    smtplib.SMTPServerDisconnected,
    smtplib.SMTPConnectError,
    ConnectionError,
    TimeoutError,
)
_RETRY_BACKOFF_SECS = (5, 20)


def _send(subject: str, html_body: str, to: str | None = None) -> None:
    user, password = _get_smtp_creds()
    to = to or os.environ.get("SMTP_TO") or user

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = to
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    for attempt in range(len(_RETRY_BACKOFF_SECS) + 1):
        try:
            if SMTP_PORT == 465:
                # SSL mode
                with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as server:
                    server.login(user, password)
                    server.sendmail(user, [to], msg.as_string())
            else:
                # TLS mode (port 587)
                with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
                    server.ehlo()
                    server.starttls()
                    server.ehlo()
                    server.login(user, password)
                    server.sendmail(user, [to], msg.as_string())
            return
        except _RETRYABLE_SMTP_ERRORS as e:
            if attempt >= len(_RETRY_BACKOFF_SECS):
                raise
            delay = _RETRY_BACKOFF_SECS[attempt]
            logger.warning(f"  SMTP send failed ({e!r}), retrying in {delay}s (attempt {attempt + 1}/{len(_RETRY_BACKOFF_SECS)})")
            time.sleep(delay)


_SIG_COLOUR = {"BUY": "#1a7a3f", "SELL": "#a02020", "HOLD": "#5a5a5a"}
_SIG_TEXT = {"BUY": "#b9f6ca", "SELL": "#ffcdd2", "HOLD": "#e0e0e0"}


def _embed_chart(html: str, run_dir: Path) -> str:
    """Replace <img src="backtest_chart.png"> with a base64 data URI."""
    chart_path = run_dir / "backtest_chart.png"
    if not chart_path.exists():
        return html
    b64 = base64.b64encode(chart_path.read_bytes()).decode("ascii")
    return html.replace(
        'src="backtest_chart.png"',
        f'src="data:image/png;base64,{b64}"',
    )


def send_trade_alert(result: dict) -> None:
    """Send the full daily summary HTML (with embedded chart) as a trade alert."""
    ticker = result["ticker"]
    signal = result["current_signal"]
    price = result["close"]
    score = result["score"]
    run_dir = Path(result["run_dir"])

    # Read the full daily summary HTML
    summary_path = run_dir / "daily_summary.html"
    if summary_path.exists():
        html = summary_path.read_text(encoding="utf-8")
        html = _embed_chart(html, run_dir)
    else:
        html = (f"<html><body><h1>{ticker} — {signal}</h1>"
                f"<p>Score {score:+.1f}, price ${price:,.2f}</p>"
                f"<p>Daily summary not found in {run_dir}</p></body></html>")

    subject = f"[{signal}] {ticker} at ${price:,.2f}  (score {score:+.1f})"
    _send(subject, html)
    logger.info(f"  Email sent: {subject}")


def send_daily_roundup(results: list[dict], failed: list[dict]) -> None:
    """Send a daily summary email covering all tickers."""
    total = len(results) + len(failed)
    ok = len(results)

    # Sort: trade events first, then by strategy return descending
    sorted_results = sorted(results, key=lambda r: (
        0 if r.get("trade_event") else 1,
        -r.get("strategy_return", 0),
    ))

    # Count signals
    buys = sum(1 for r in results if r.get("current_signal") == "BUY")
    sells = sum(1 for r in results if r.get("current_signal") == "SELL")
    holds = sum(1 for r in results if r.get("current_signal") == "HOLD")
    today_str = date.today().strftime("%Y%m%d")
    trade_events = [r for r in results if r.get("trade_event") and r.get("run_date", "") == today_str]
    profitable = sum(1 for r in results if r.get("portfolio_value", 20000) > 20000)

    _HMM_LABEL = {0: "Bear", 1: "Side", 2: "Bull"}
    _HMM_COLOUR = {0: "#ef9a9a", 1: "#888", 2: "#69f0ae"}

    rows_html = ""
    for r in sorted_results:
        sig = r.get("current_signal", "?")
        bg = _SIG_COLOUR.get(sig, "#333")
        fg = _SIG_TEXT.get(sig, "#eee")
        te = r.get("trade_event", "")
        te_html = (f'<span style="color:{"#69f0ae" if te == "BUY" else "#ef9a9a"};'
                   f'font-weight:bold"> {te}</span>') if te else ""
        strat_pct = r.get("strategy_return", 0) * 100
        pl = r.get("portfolio_value", 20000) - 20000
        pl_colour = "#69f0ae" if pl >= 0 else "#ef9a9a"

        p_bull = r.get("p_bull_smooth", 0) * 100
        hmm_vote = r.get("hmm_vote")
        hmm_label = _HMM_LABEL.get(hmm_vote, "?")
        hmm_colour = _HMM_COLOUR.get(hmm_vote, "#888")
        rsi = r.get("rsi", 0)

        def _sma_flag(above):
            if above is None:
                return '<span style="color:#666">?</span>'
            return (f'<span style="color:{"#69f0ae" if above else "#ef9a9a"}">'
                    f'{"&#9650;" if above else "&#9660;"}</span>')
        sma_html = (f"20{_sma_flag(r.get('above_sma20'))} "
                    f"50{_sma_flag(r.get('above_sma50'))} "
                    f"200{_sma_flag(r.get('above_sma200'))}")
        vol_ratio = r.get("volume_ratio", 0)

        rows_html += f"""<tr style="border-top:1px solid #2a2d3e">
          <td style="padding:6px 8px;color:#eee">{r['ticker']}</td>
          <td style="padding:6px 8px;text-align:center">
            <span style="background:{bg};color:{fg};padding:2px 8px;border-radius:4px;font-size:0.85em">{sig}</span>
            {te_html}</td>
          <td style="padding:6px 8px;color:#ddd;text-align:right;white-space:nowrap">${r.get('close',0):,.2f}</td>
          <td style="padding:6px 8px;color:#ddd;text-align:center">{r.get('score',0):+.1f}</td>
          <td style="padding:6px 8px;color:{pl_colour};text-align:right;white-space:nowrap" title="Isolated $20k sim, not real account P&amp;L">
            {"+" if pl >= 0 else ""}£{abs(pl):,.0f}</td>
          <td style="padding:6px 8px;color:{'#69f0ae' if strat_pct >= 0 else '#ef9a9a'};text-align:right;white-space:nowrap">
            {strat_pct:+.1f}%</td>
          <td style="padding:6px 8px;color:#ddd;text-align:right;white-space:nowrap">{p_bull:.0f}%</td>
          <td style="padding:6px 8px;color:{hmm_colour};text-align:center;white-space:nowrap">{hmm_label}</td>
          <td style="padding:6px 8px;color:#ddd;text-align:right">{rsi:.0f}</td>
          <td style="padding:6px 8px;color:#ddd;text-align:center;white-space:nowrap;font-size:0.85em">{sma_html}</td>
          <td style="padding:6px 8px;color:#ddd;text-align:right;white-space:nowrap">{vol_ratio:.1f}x</td>
        </tr>"""

    failed_html = ""
    if failed:
        failed_html = """<div style="margin:16px 0">
          <h3 style="color:#ef9a9a;font-size:0.9em;text-transform:uppercase;letter-spacing:1px">Failed tickers</h3>
          <ul style="color:#ef9a9a;font-size:0.9em">"""
        for f in failed:
            failed_html += f'<li>{f["ticker"]}: {f.get("error", "unknown")}</li>'
        failed_html += "</ul></div>"

    trade_event_summary = ""
    if trade_events:
        lines = []
        for r in trade_events:
            te = r["trade_event"]
            c = "#69f0ae" if te == "BUY" else "#ef9a9a"
            lines.append(f'<span style="color:{c};font-weight:bold">{te}</span> {r["ticker"]} '
                         f'at ${r.get("close",0):,.2f}')
        trade_event_summary = (
            '<div style="background:#1a2a1a;border:1px solid #2a4a2a;border-radius:8px;'
            'padding:12px 16px;margin:16px 0">'
            '<strong style="color:#69f0ae">Signals today (pending execution):</strong><br>'
            + "<br>".join(lines) + '</div>'
        )

    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:760px;margin:0 auto">
  <h1 style="color:#fff;margin:0 0 4px">Daily Roundup</h1>
  <div style="color:#888;margin-bottom:16px">{ok} tickers processed | {len(failed)} failed</div>

  <div style="display:flex;gap:12px;flex-wrap:wrap;margin:16px 0">
    <div style="background:#1e2130;padding:10px 16px;border-radius:8px;flex:1;min-width:100px;text-align:center">
      <div style="color:#69f0ae;font-size:1.4em;font-weight:bold">{buys}</div>
      <div style="color:#888;font-size:0.8em">BUY</div>
    </div>
    <div style="background:#1e2130;padding:10px 16px;border-radius:8px;flex:1;min-width:100px;text-align:center">
      <div style="color:#e0e0e0;font-size:1.4em;font-weight:bold">{holds}</div>
      <div style="color:#888;font-size:0.8em">HOLD</div>
    </div>
    <div style="background:#1e2130;padding:10px 16px;border-radius:8px;flex:1;min-width:100px;text-align:center">
      <div style="color:#ef9a9a;font-size:1.4em;font-weight:bold">{sells}</div>
      <div style="color:#888;font-size:0.8em">SELL</div>
    </div>
    <div style="background:#1e2130;padding:10px 16px;border-radius:8px;flex:1;min-width:100px;text-align:center">
      <div style="color:#69f0ae;font-size:1.4em;font-weight:bold">{profitable}</div>
      <div style="color:#888;font-size:0.8em">Profitable</div>
    </div>
  </div>

  {trade_event_summary}

  <table style="width:100%;border-collapse:collapse;background:#1e2130;border-radius:8px;overflow:hidden;font-size:0.82em;margin:16px 0">
    <tr style="color:#888;font-size:0.85em">
      <th style="padding:8px 8px;text-align:left">Ticker</th>
      <th style="padding:8px 8px;text-align:center">Signal</th>
      <th style="padding:8px 8px;text-align:right">Price</th>
      <th style="padding:8px 8px;text-align:center">Score</th>
      <th style="padding:8px 8px;text-align:right" title="Isolated $20k sim, not real account P&amp;L">Sim P&amp;L</th>
      <th style="padding:8px 8px;text-align:right">Strategy %</th>
      <th style="padding:8px 8px;text-align:right">P(Bull)</th>
      <th style="padding:8px 8px;text-align:center">HMM</th>
      <th style="padding:8px 8px;text-align:right">RSI</th>
      <th style="padding:8px 8px;text-align:center">SMA 20/50/200</th>
      <th style="padding:8px 8px;text-align:right">Vol</th>
    </tr>
    {rows_html}
  </table>

  {failed_html}

  <div style="color:#555;font-size:0.8em;margin-top:20px;text-align:center">
    Markov + momentum composite model — not investment advice
  </div>
</div></body></html>"""

    n_events = len(trade_events)
    subject = (f"Roundup: {buys} BUY / {sells} SELL / {holds} HOLD"
               f" | {profitable} profitable | {n_events} trade event{'s' if n_events != 1 else ''}")
    _send(subject, html)
    logger.info(f"  Roundup email sent: {subject}")


def send_reconciliation_alert(discrepancies: list[str]) -> None:
    """Alert that broker account positions disagree with internal state."""
    items = "".join(
        f'<li style="color:#ffcdd2;padding:4px 0">{d}</li>' for d in discrepancies
    )
    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ef9a9a;margin:0 0 4px">Reconciliation mismatch</h1>
  <div style="color:#888;margin-bottom:16px">IBKR account positions disagree with execution_state.json</div>
  <div style="background:#2a1a1a;border:1px solid #4a2a2a;border-radius:8px;padding:12px 16px;margin:16px 0">
    <ul style="margin:0;padding-left:20px">{items}</ul>
  </div>
  <p style="color:#ddd">New entries are halted until reconciliation passes clean.
  Resolve the discrepancy manually (TWS and/or state/execution_state.json), then
  the next nightly check — or a daemon restart — will re-enable buying.</p>
</div></body></html>"""

    n = len(discrepancies)
    subject = f"RECONCILIATION MISMATCH: {n} discrepanc{'ies' if n != 1 else 'y'} — new entries halted"
    _send(subject, html)
    logger.info(f"  Reconciliation alert sent: {subject}")


def send_top_k_screen_alert(status: str, state_date: str | None) -> None:
    """Alert that the nightly top-K ranking degraded — either it fell back to
    a previous night's ticker set (status="fallback") or that fallback set
    itself is now stale (status="stale", state_date more than a day old)."""
    if status == "stale":
        headline = "Top-K screen: stale fallback"
        detail = (f"The nightly top-K ranking has been failing for more than a day — "
                  f"still trading on the set from {state_date}.")
    else:
        headline = "Top-K screen: fell back to previous night's set"
        detail = "Tonight's ranking run failed or timed out; reused the last successful set."

    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ffb74d;margin:0 0 4px">{headline}</h1>
  <div style="color:#888;margin-bottom:16px">state/top_k_universe.json status: {status}</div>
  <div style="background:#2a2410;border:1px solid #4a3a1a;border-radius:8px;padding:12px 16px;margin:16px 0">
    <p style="color:#ddd;margin:0">{detail}</p>
  </div>
  <p style="color:#ddd">Trading continues on the fallback ticker set — this is not a halt.
  Check the daemon log around the nightly overnight-scope run for the underlying failure
  (subprocess timeout, non-zero exit, or malformed output).</p>
</div></body></html>"""

    subject = f"Top-K screen degraded: {status}"
    _send(subject, html)
    logger.info(f"  Top-K screen alert sent: {subject}")


def send_orphaned_position_alert(market_name: str, tickers: list[str]) -> None:
    """Alert that one or more open positions' tickers are no longer in
    market_name's watchlist file — force-kept in scope so they're still
    monitored/exitable, but the watchlist has drifted out from under them."""
    items = "".join(
        f'<li style="color:#ffe0b2;padding:4px 0">{t}</li>' for t in tickers
    )
    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ffb74d;margin:0 0 4px">Open position(s) missing from watchlist</h1>
  <div style="color:#888;margin-bottom:16px">[{market_name}] {len(tickers)} open ticker(s) not in the watchlist file</div>
  <div style="background:#2a2410;border:1px solid #4a3a1a;border-radius:8px;padding:12px 16px;margin:16px 0">
    <ul style="margin:0;padding-left:20px">{items}</ul>
  </div>
  <p style="color:#ddd">These positions are still being monitored/traded normally — force-kept in scope
  regardless of watchlist membership. This is not a halt. Check whether the watchlist edit that
  dropped them was intentional; if so, no action needed beyond awareness.</p>
</div></body></html>"""

    n = len(tickers)
    subject = f"[{market_name}] {n} open position(s) missing from watchlist"
    _send(subject, html)
    logger.info(f"  Orphaned-position alert sent: {subject}")


def send_execution_interrupted_alert(
    market_name: str, error: Exception, buys: list[str], sells: list[str], unresolved: list[str]
) -> None:
    """Alert when execution is interrupted mid-batch with orders potentially placed."""
    from datetime import datetime, timezone
    sent_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    buys_html = "".join(f'<li style="color:#b9f6ca;padding:4px 0">{b}</li>' for b in buys)
    sells_html = "".join(f'<li style="color:#ffcdd2;padding:4px 0">{s}</li>' for s in sells)
    unresolved_html = "".join(f'<li style="color:#ffb74d;padding:4px 0">{u}</li>' for u in unresolved)

    orders_section = ""
    if buys:
        orders_section += f"<h3 style=\"color:#b9f6ca;margin:12px 0 8px\">BUY orders placed:</h3><ul style=\"margin:0;padding-left:20px\">{buys_html}</ul>"
    if sells:
        orders_section += f"<h3 style=\"color:#ffcdd2;margin:12px 0 8px\">SELL orders placed:</h3><ul style=\"margin:0;padding-left:20px\">{sells_html}</ul>"

    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ef9a9a;margin:0 0 4px">Execution interrupted</h1>
  <div style="color:#888;margin-bottom:16px">[{market_name}] Connection lost during order execution — some outcomes unknown</div>
  <div style="color:#555;font-size:0.85em;margin-bottom:12px">Sent: {sent_at}</div>
  <div style="background:#2a1a1a;border:1px solid #4a2a2a;border-radius:8px;padding:12px 16px;margin:16px 0">
    <p style="color:#ddd;margin:0 0 8px"><strong>Error:</strong> {error}</p>
    {orders_section}
    <h3 style="color:#ffb74d;margin:12px 0 8px">Outcome unknown (check broker):</h3>
    <ul style="margin:0;padding-left:20px">{unresolved_html}</ul>
  </div>
  <p style="color:#ddd">New entries are halted. Check the broker account to verify filled orders,
  then resolve any discrepancies manually. The next nightly reconciliation pass will confirm
  broker state and re-enable buying if all positions match.</p>
</div></body></html>"""

    n_orders = len(buys) + len(sells)
    if n_orders:
        subject = f"EXECUTION INTERRUPTED [{market_name}]: {n_orders} order(s) placed before failure — new entries halted"
    else:
        subject = f"EXECUTION INTERRUPTED [{market_name}]: {len(unresolved)} ticker(s) outcome unknown — new entries halted"
    _send(subject, html)
    logger.info(f"  Execution-interrupted alert sent: {subject}")


def send_pending_cancel_timeout_alert(
    ticker: str, action: str, quantity: int, elapsed_minutes: float
) -> None:
    """Alert that a cancel request IBKR hasn't confirmed after 30+ minutes.

    Not a halt — this is one stray order still resting at the broker, not
    portfolio-wide ambiguity like ExecutionInterrupted. Daemon keeps polling
    every cycle; this fires once per order (not repeated every cycle)."""
    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ffb74d;margin:0 0 4px">Cancel request unconfirmed</h1>
  <div style="color:#888;margin-bottom:16px">{ticker} {action} {quantity}x — cancel requested {elapsed_minutes:.0f} min ago, IBKR still hasn't confirmed it</div>
  <div style="background:#2a2410;border:1px solid #4a3a1a;border-radius:8px;padding:12px 16px;margin:16px 0">
    <p style="color:#ddd;margin:0">Order didn't fill within the wait window, so the daemon asked IBKR to cancel it.
    The account's TIF preset is GTC, so an uncancelled order won't auto-expire — it can still fill later if left alone.
    Check TWS/Gateway manually to confirm the order's actual state.</p>
  </div>
  <p style="color:#ddd">New entries are NOT halted — the daemon keeps checking this order every cycle and will
  reconcile automatically if it turns out to have filled.</p>
</div></body></html>"""

    subject = f"Cancel unconfirmed after {elapsed_minutes:.0f} min: {ticker} {action} {quantity}x"
    _send(subject, html)
    logger.info(f"  Pending-cancel timeout alert sent: {subject}")


def send_tws_unreachable_alert(host: str, port: int, minutes: int) -> None:
    """Alert that TWS/Gateway has been unreachable for an extended period.

    Fires once after N consecutive reconciliation failures; suppressed until
    reconciliation succeeds and the counter resets."""
    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ef9a9a;margin:0 0 4px">TWS/Gateway unreachable</h1>
  <div style="color:#888;margin-bottom:16px">Startup reconciliation has been failing for {minutes} minutes</div>
  <div style="background:#2a1a1a;border:1px solid #4a2a2a;border-radius:8px;padding:12px 16px;margin:16px 0">
    <p style="color:#ddd;margin:0">Cannot connect to TWS/Gateway at <strong>{host}:{port}</strong>.</p>
    <p style="color:#ddd;margin:8px 0 0">New entries are halted. The daemon is alive and will resume automatically
    once TWS is restarted and reconciliation succeeds.</p>
  </div>
  <p style="color:#888;font-size:0.85em">No further alerts will be sent for this outage.</p>
</div></body></html>"""

    subject = f"TWS unreachable at {host}:{port} — daemon halted for {minutes} min"
    _send(subject, html)
    logger.info(f"  TWS-unreachable alert sent: {subject}")


def send_stop_failure_alert(ticker: str, n: int) -> None:
    """Alert that a protective stop order failed to re-place.

    Fires on every failure — an unprotected position overnight is a material risk."""
    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ef9a9a;margin:0 0 4px">Stop order re-place failed</h1>
  <div style="color:#888;margin-bottom:16px">Protective stop for <strong>{ticker}</strong> could not be placed</div>
  <div style="background:#2a1a1a;border:1px solid #4a2a2a;border-radius:8px;padding:12px 16px;margin:16px 0">
    <p style="color:#ddd;margin:0">IBKR returned no order ID for the GTC stop on <strong>{ticker}</strong>
    (consecutive failures: {n}).</p>
    <p style="color:#ddd;margin:8px 0 0">The position is currently <strong>unprotected</strong>.
    The daemon will retry on the next poll cycle.</p>
  </div>
  <p style="color:#888;font-size:0.85em">Check TWS for the position and place a manual stop if the retry does not succeed.</p>
</div></body></html>"""

    subject = f"Stop re-place failed for {ticker} ({n} consecutive)"
    _send(subject, html)
    logger.info(f"  Stop-failure alert sent: {subject}")


def send_portfolio_status(positions: list[dict]) -> None:
    """Send a portfolio status email showing all active trades with P&L since entry."""
    if not positions:
        return

    n = len(positions)
    winners = sum(1 for p in positions if p.get("pl_pct", 0) > 0)
    losers = sum(1 for p in positions if p.get("pl_pct", 0) < 0)

    sorted_pos = sorted(positions, key=lambda p: p.get("pl_pct", 0), reverse=True)

    rows_html = ""
    for p in sorted_pos:
        pl = p.get("pl_pct", 0)
        pl_colour = "#69f0ae" if pl >= 0 else "#ef9a9a"
        signal = p.get("current_signal", "?")
        bg = _SIG_COLOUR.get(signal, "#333")
        fg = _SIG_TEXT.get(signal, "#eee")
        days = p.get("days_held", 0)

        rows_html += f"""<tr style="border-top:1px solid #2a2d3e">
          <td style="padding:6px 10px;color:#eee">{p['ticker']}</td>
          <td style="padding:6px 10px;color:#aaa;white-space:nowrap">{p.get('buy_date','?')}</td>
          <td style="padding:6px 10px;color:#ddd;text-align:right;white-space:nowrap">${p.get('entry_price',0):,.2f}</td>
          <td style="padding:6px 10px;color:#ddd;text-align:right;white-space:nowrap">${p.get('current_price',0):,.2f}</td>
          <td style="padding:6px 10px;color:{pl_colour};text-align:right;font-weight:bold;white-space:nowrap">
            {pl:+.1f}%</td>
          <td style="padding:6px 10px;text-align:center">
            <span style="background:{bg};color:{fg};padding:2px 8px;border-radius:4px;font-size:0.85em">{signal}</span></td>
          <td style="padding:6px 10px;color:#aaa;text-align:right">{days}d</td>
        </tr>"""

    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#fff;margin:0 0 4px">Active Trades</h1>
  <div style="color:#888;margin-bottom:16px">{n} open positions</div>

  <div style="display:flex;gap:12px;flex-wrap:wrap;margin:16px 0">
    <div style="background:#1e2130;padding:10px 16px;border-radius:8px;flex:1;min-width:100px;text-align:center">
      <div style="color:#69f0ae;font-size:1.4em;font-weight:bold">{winners}</div>
      <div style="color:#888;font-size:0.8em">Winning</div>
    </div>
    <div style="background:#1e2130;padding:10px 16px;border-radius:8px;flex:1;min-width:100px;text-align:center">
      <div style="color:#ef9a9a;font-size:1.4em;font-weight:bold">{losers}</div>
      <div style="color:#888;font-size:0.8em">Losing</div>
    </div>
    <div style="background:#1e2130;padding:10px 16px;border-radius:8px;flex:1;min-width:100px;text-align:center">
      <div style="color:#fff;font-size:1.4em;font-weight:bold">{n}</div>
      <div style="color:#888;font-size:0.8em">Total</div>
    </div>
  </div>

  <table style="width:100%;border-collapse:collapse;background:#1e2130;border-radius:8px;overflow:hidden;font-size:0.88em;margin:16px 0">
    <tr style="color:#888;font-size:0.85em">
      <th style="padding:8px 10px;text-align:left">Ticker</th>
      <th style="padding:8px 10px;text-align:left">Entry date</th>
      <th style="padding:8px 10px;text-align:right">Entry price</th>
      <th style="padding:8px 10px;text-align:right">Current</th>
      <th style="padding:8px 10px;text-align:right">P&amp;L %</th>
      <th style="padding:8px 10px;text-align:center">Signal</th>
      <th style="padding:8px 10px;text-align:right">Held</th>
    </tr>
    {rows_html}
  </table>

  <div style="color:#555;font-size:0.8em;margin-top:20px;text-align:center">
    Prices at last close — not investment advice
  </div>
</div></body></html>"""

    subject = f"Active trades: {n} positions | {winners} winning, {losers} losing"
    _send(subject, html)
    logger.info(f"  Portfolio status email sent: {subject}")


_CCY_SYMBOL = {"GBP": "£", "USD": "$", "EUR": "€"}


def send_nightly_position_pnl(positions: list[dict]) -> None:
    """Send the nightly open-position P&L report: qty, entry amount, current
    value and P&L per live position, sourced from the daemon's own portfolio
    state and a fresh broker quote per ticker (see check_nightly_reconciliation).

    Each position dict: ticker, entry_date, quantity, entry_price, current_price,
    currency (pot-currency units, e.g. GBP pounds not LSE pence),
    price_source ("live" | "last_close") — last_close renders a * marker.
    """
    if not positions:
        return

    n = len(positions)
    sorted_pos = sorted(positions, key=lambda p: p.get("pl_pct", 0), reverse=True)

    rows_html = ""
    any_last_close = False
    for p in sorted_pos:
        sym = _CCY_SYMBOL.get(p.get("currency", ""), "")
        pl_pct = p.get("pl_pct", 0)
        pl_abs = p.get("pl_abs", 0)
        pl_colour = "#69f0ae" if pl_pct >= 0 else "#ef9a9a"
        is_last_close = p.get("price_source") == "last_close"
        if is_last_close:
            any_last_close = True
        price_label = (
            f'{sym}{p.get("current_price", 0):,.3f}'
            f'<span style="color:#666;font-size:0.8em"> *</span>'
            if is_last_close
            else f'{sym}{p.get("current_price", 0):,.3f}'
        )
        rows_html += f"""<tr style="border-top:1px solid #2a2d3e">
          <td style="padding:6px 10px;color:#eee">{p['ticker']}</td>
          <td style="padding:6px 10px;color:#aaa;white-space:nowrap">{p.get('entry_date','?')}</td>
          <td style="padding:6px 10px;color:#ddd;text-align:right">{p.get('quantity',0):,}</td>
          <td style="padding:6px 10px;color:#ddd;text-align:right;white-space:nowrap">{sym}{p.get('entry_price',0):,.3f}</td>
          <td style="padding:6px 10px;color:#ddd;text-align:right;white-space:nowrap">{sym}{p.get('amount',0):,.2f}</td>
          <td style="padding:6px 10px;color:#ddd;text-align:right;white-space:nowrap">{price_label}</td>
          <td style="padding:6px 10px;color:#ddd;text-align:right;white-space:nowrap">{sym}{p.get('current_value',0):,.2f}</td>
          <td style="padding:6px 10px;color:{pl_colour};text-align:right;font-weight:bold;white-space:nowrap">{pl_pct:+.2f}%</td>
          <td style="padding:6px 10px;color:{pl_colour};text-align:right;white-space:nowrap">{sym}{pl_abs:+,.2f}</td>
        </tr>"""

    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:820px;margin:0 auto">
  <h1 style="color:#fff;margin:0 0 4px">Nightly Position P&amp;L</h1>
  <div style="color:#888;margin-bottom:16px">{n} open position{'s' if n != 1 else ''}</div>

  <table style="width:100%;border-collapse:collapse;background:#1e2130;border-radius:8px;overflow:hidden;font-size:0.85em;margin:16px 0">
    <tr style="color:#888;font-size:0.85em">
      <th style="padding:8px 10px;text-align:left">Ticker</th>
      <th style="padding:8px 10px;text-align:left">Entered</th>
      <th style="padding:8px 10px;text-align:right">Qty</th>
      <th style="padding:8px 10px;text-align:right">Entry price</th>
      <th style="padding:8px 10px;text-align:right">Amount</th>
      <th style="padding:8px 10px;text-align:right">Current price</th>
      <th style="padding:8px 10px;text-align:right">Current value</th>
      <th style="padding:8px 10px;text-align:right">P&amp;L %</th>
      <th style="padding:8px 10px;text-align:right">P&amp;L</th>
    </tr>
    {rows_html}
  </table>

  <div style="color:#555;font-size:0.8em;margin-top:20px;text-align:center">
    Live broker quotes at send time — not investment advice{"<br>* last cached close (market closed at send time)" if any_last_close else ""}
  </div>
</div></body></html>"""

    subject = f"Nightly position P&L: {n} open position{'s' if n != 1 else ''}"
    _send(subject, html)
    logger.info(f"  Nightly position P&L email sent: {subject}")


def send_incomplete_switch_alert(target: str, shortfalls: list[tuple[str, str, float, float]]) -> None:
    """Alert that a tier rebalance stopped before its orders were complete.

    `shortfalls` holds (action, ticker, planned GBP, filled GBP) for each order that stopped early.
    The caller limits this to one per target per day."""
    rows = "".join(
        f'<p style="color:#ddd;margin:4px 0">{action} <strong>{ticker}</strong>: '
        f'&pound;{filled:,.0f} of &pound;{planned:,.0f} filled</p>'
        for action, ticker, planned, filled in shortfalls
    )
    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ef9a9a;margin:0 0 4px">Tier orders incomplete</h1>
  <div style="color:#888;margin-bottom:16px">Target tier: {target}</div>
  <div style="background:#2a1a1a;border:1px solid #4a2a2a;border-radius:8px;padding:12px 16px;margin:16px 0">{rows}</div>
  <p style="color:#ddd">The remainder is retried on each hourly cycle while the market is open. Check the holdings in
  Trading 212 if this persists.</p>
  <p style="color:#888;font-size:0.85em">No further alerts will be sent for this target today.</p>
</div></body></html>"""

    subject = f"Tier orders incomplete: target {target}"
    _send(subject, html)
    logger.info(f"  Incomplete-switch alert sent: {subject}")


def send_data_outage_alert(hours: float, current_asset: str) -> None:
    """Alert that VIX and VXN have both been unavailable long enough to force the allocator to cash.

    Fires once per outage (the allocation manager tracks the episode)."""
    html = f"""<html><body style="margin:0;padding:20px;background:#0f1117;font-family:system-ui,sans-serif;color:#e0e0e0">
<div style="max-width:700px;margin:0 auto">
  <h1 style="color:#ef9a9a;margin:0 0 4px">Volatility data outage: moving to cash</h1>
  <div style="color:#888;margin-bottom:16px">No VIX or VXN reading for over {hours:g} hours</div>
  <div style="background:#2a1a1a;border:1px solid #4a2a2a;border-radius:8px;padding:12px 16px;margin:16px 0">
    <p style="color:#ddd;margin:0">The allocator can no longer tell whether volatility has spiked, so it is
    selling <strong>{current_asset}</strong> and holding cash (CSH2.L) until readings return.</p>
    <p style="color:#ddd;margin:8px 0 0">When data returns the normal VXN rule resumes from cash (re-entry only at the entry level).
    If IB Gateway is down the sell cannot be placed until it reconnects.</p>
  </div>
  <p style="color:#888;font-size:0.85em">No further alerts will be sent for this outage.</p>
</div></body></html>"""

    subject = f"VIX/VXN data outage over {hours:g}h — allocator forcing cash"
    _send(subject, html)
    logger.info(f"  Data-outage alert sent: {subject}")
