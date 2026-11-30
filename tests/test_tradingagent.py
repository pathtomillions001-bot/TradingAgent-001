"""Comprehensive Unit & Integration Tests for TradingAgent-001."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from fastapi.testclient import TestClient

from tradingagent.backtest import (
    SpreadAwareEventBacktester,
    generate_realistic_intraday_dataset,
    load_backtest_dataset,
)
from tradingagent.broker import BrokerAdapter, SymbolMapper
from tradingagent.config import AppSettings, load_symbol_profiles
from tradingagent.engine import TradingAgentEngine
from tradingagent.memory import StateAndMemoryStore
from tradingagent.models import (
    AccountSnapshot,
    CandidateSetup,
    OpenPosition,
    QuoteTick,
    SetupType,
    Side,
)
from tradingagent.risk import DeterministicRiskFirewall
from tradingagent.web import create_app


def _make_test_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        trading_mode="paper",
        llm_enabled=False,
        sqlite_path=tmp_path / "test_state.sqlite3",
        duckdb_path=tmp_path / "test_market.duckdb",
    )


def test_symbol_auto_mapper_discovers_broker_suffixes() -> None:
    profiles = load_symbol_profiles()
    mapper = SymbolMapper(profiles)
    broker_list = ["XAUUSD.pro", "USTEC", "BTCUSDm", "EURUSD.pro", "GBPUSD.pro", "USDCAD.pro"]
    discovered = mapper.discover(broker_list)

    assert discovered["XAUUSD"] == "XAUUSD.pro"
    assert discovered["NAS100"] == "USTEC"
    assert discovered["BTCUSD"] == "BTCUSDm"
    assert mapper.to_canonical("USTEC") == "NAS100"

    # Exact JustMarkets-Demo symbol list regression test
    jm_mapper = SymbolMapper(profiles)
    jm_symbols = [
        "EURUSD.m", "GBPUSD.m", "USDCAD.m", "XAUUSD.m", "XAUAUD.m",
        "XAUEUR.m", "BTCUSD.m", "BTCEUR.m", "UK100.std", "US100.std",
    ]
    jm_discovered = jm_mapper.discover(jm_symbols)
    assert jm_discovered["XAUUSD"] == "XAUUSD.m"
    assert jm_discovered["NAS100"] == "US100.std"
    assert jm_discovered["BTCUSD"] == "BTCUSD.m"
    assert jm_discovered["EURUSD"] == "EURUSD.m"
    assert jm_discovered["GBPUSD"] == "GBPUSD.m"
    assert jm_discovered["USDCAD"] == "USDCAD.m"


def test_blank_env_fields_and_micro_account_lot_sizing(tmp_path: Path) -> None:
    # Blank MT5_LOGIN="" and UTF-8 BOM in .env must never raise ValidationError
    env_path = tmp_path / ".env"
    env_path.write_bytes(b"\xef\xbb\xbfTRADING_MODE=paper\nMT5_LOGIN=\nMT5_PASSWORD=\nMT5_SERVER=\n")
    s = AppSettings(_env_file=str(env_path), sqlite_path=tmp_path / "s.db", duckdb_path=tmp_path / "d.db")
    assert s.mt5_login is None
    assert s.mt5_password is None

    # JustMarkets $374.38 Demo Account micro-lot sizing check
    profiles = load_symbol_profiles()
    firewall = DeterministicRiskFirewall(s, profiles)
    gold_3digit_quote = QuoteTick(
        symbol="XAUUSD",
        broker_symbol="XAUUSD.m",
        timestamp=datetime.now(timezone.utc),
        bid=2910.000,
        ask=2910.220,
        point=0.001,       # 3-decimal broker quote
        tick_value=0.10,   # $0.10 per 0.001 move on 1.0 lot ($100 per $1.00 move)
        tick_size=0.001,
    )
    # Canonical spread must normalize $0.220 -> 22.0 canonical points (not 220!)
    assert round(profiles["XAUUSD"].canonical_spread_points(gold_3digit_quote.spread_price), 1) == 22.0

    # Tier-1 Gold 0.01 min-lot allowance on $360.23 JustMarkets Demo equity:
    # Exact London session scenario: $6.16 SL on 0.01 lot = $6.16 risk (1.71% <= 3.25% Gold min-lot cap) -> APPROVED!
    lots_gold_london, risk_gold_london = firewall.calculate_exact_lots(360.23, 0.75, 6.16, gold_3digit_quote)
    assert lots_gold_london == 0.01
    assert risk_gold_london == 6.16

    # Extreme news spike ($15.00 SL on Gold = 4.16% > 3.25% Gold cap) -> STILL SAFELY BLOCKED!
    lots_gold_spike, risk_gold_spike = firewall.calculate_exact_lots(360.23, 0.75, 15.00, gold_3digit_quote)
    assert lots_gold_spike == 0.0
    assert risk_gold_spike == 15.00

    # Cross-asset contract awareness on the EXACT SAME $360.23 account:
    # EURUSD 12-pip SL (0.00120) -> $1.20/lot*0.01 = $1.20 per 0.01 lot -> 0.75% target ($2.70) sizes to 0.02 lots ($2.40)!
    eur_quote = QuoteTick(
        symbol="EURUSD",
        broker_symbol="EURUSD.m",
        timestamp=datetime.now(timezone.utc),
        bid=1.07200,
        ask=1.07210,
        point=0.00001,
        tick_value=1.00,  # $1 per point on 1.00 standard lot (100,000 EUR) => $10/pip on 1.0 lot, $0.10/pip on 0.01 lot
        tick_size=0.00001,
    )
    lots_eur_small, risk_eur_small = firewall.calculate_exact_lots(360.23, 0.75, 0.00120, eur_quote)
    assert lots_eur_small == 0.02
    assert risk_eur_small == 2.40

    # On $10,000 equity (0.75% = $75 risk): EURUSD 12-pip SL = 0.62 lots ($74.40) vs XAUUSD $6.16 SL = 0.12 lots ($73.92)
    lots_eur_10k, _ = firewall.calculate_exact_lots(10000.0, 0.75, 0.00120, eur_quote)
    lots_gold_10k, _ = firewall.calculate_exact_lots(10000.0, 0.75, 6.16, gold_3digit_quote)
    assert lots_eur_10k == 0.62
    assert lots_gold_10k == 0.12

    # Full validate_and_size check for Solo Gold 0.01 min-lot + automatic USD Correlation Lock until Break-Even!
    small_acct = AccountSnapshot(
        equity=360.23, balance=360.23, free_margin=360.23, day_starting_equity=360.23, peak_equity=360.23, leverage=500
    )
    gold_short_setup = CandidateSetup(
        setup_id="TEST-GOLD-MINLOT",
        timestamp=datetime.now(timezone.utc),
        symbol="XAUUSD",
        tier=1,
        side=Side.SHORT,
        setup_type=SetupType.VWAP_EMA_PULLBACK,
        htf_bias="BEARISH",
        entry_price=2910.000,
        stop_loss=2916.160,
        take_profit=2896.380,
        atr=4.25,
        adx=27.0,
        rsi=44.0,
        vwap_distance_atr=-0.4,
        spread_points=22.0,
        spread_to_sl_ratio=0.035,
        rr_ratio=2.21,
        quant_score=91.0,
        session_label="LONDON_SESSION",
    )
    gold_res = firewall.validate_and_size(gold_short_setup, small_acct, gold_3digit_quote, [])
    assert gold_res.approved is True
    assert gold_res.calculated_lots == 0.01
    assert gold_res.risk_usd == 6.16

    # While Gold 0.01 SHORT (+1.71% Long USD) is open before Break-Even, stacking EURUSD SHORT (+0.67% Long USD) is LOCKED!
    open_gold_pos = OpenPosition(
        ticket=99,
        symbol="XAUUSD",
        broker_symbol="XAUUSD.m",
        side=Side.SHORT,
        volume=0.01,
        entry_price=2910.000,
        current_price=2909.500,
        sl=2916.160,
        tp=2896.380,
        initial_risk_usd=6.16,
        unrealized_pnl=0.50,
        opened_at=datetime.now(timezone.utc),
        be_moved=False,
    )
    eur_short_setup = CandidateSetup(
        setup_id="TEST-EUR-STACK",
        timestamp=datetime.now(timezone.utc),
        symbol="EURUSD",
        tier=3,
        side=Side.SHORT,
        setup_type=SetupType.VWAP_EMA_PULLBACK,
        htf_bias="BEARISH",
        entry_price=1.07200,
        stop_loss=1.07320,
        take_profit=1.06930,
        atr=0.0008,
        adx=25.0,
        rsi=45.0,
        vwap_distance_atr=-0.3,
        spread_points=10.0,
        spread_to_sl_ratio=0.08,
        rr_ratio=2.25,
        quant_score=82.0,
        session_label="LONDON_SESSION",
    )
    eur_locked = firewall.validate_and_size(eur_short_setup, small_acct, eur_quote, [open_gold_pos])
    assert eur_locked.approved is False
    assert any("USD_CORRELATION_CAP" in r for r in eur_locked.rejection_reasons)

    # Once Gold moves SL to Break-Even (be_moved=True), EURUSD SHORT at 0.02 lots ($2.40 = 0.67%) is UNLOCKED!
    open_gold_pos.be_moved = True
    eur_unlocked = firewall.validate_and_size(eur_short_setup, small_acct, eur_quote, [open_gold_pos])
    assert eur_unlocked.approved is True
    assert eur_unlocked.calculated_lots == 0.02


def test_exact_lot_sizing_and_net_usd_correlation_guard(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    profiles = load_symbol_profiles()
    firewall = DeterministicRiskFirewall(settings, profiles)

    account = AccountSnapshot(equity=10000.0, balance=10000.0, free_margin=10000.0, day_starting_equity=10000.0)
    gold_quote = QuoteTick(
        symbol="XAUUSD",
        broker_symbol="XAUUSDm",
        timestamp=datetime.now(timezone.utc),
        bid=2680.00,
        ask=2680.20,
        point=0.01,
        tick_value=1.00,  # $1 per $0.01 point on 1.0 lot (100 oz)
        tick_size=0.01,
    )

    # Risk 0.75% of $10,000 = $75. SL distance = $2.50 (250 points) -> $250/lot -> 0.30 lots exact
    lots, risk_usd = firewall.calculate_exact_lots(10000.0, 0.75, 2.50, gold_quote)
    assert lots == 0.30
    assert risk_usd == 75.00

    # Now simulate already holding LONG XAUUSD (-0.75% Short USD) + LONG EURUSD (-0.40% Short USD) = -1.15% Short USD
    existing_positions = [
        OpenPosition(
            ticket=1,
            symbol="XAUUSD",
            broker_symbol="XAUUSDm",
            side=Side.LONG,
            volume=0.30,
            entry_price=2680.20,
            current_price=2681.00,
            sl=2677.70,
            tp=2686.00,
            initial_risk_usd=75.0,
            unrealized_pnl=24.0,
            opened_at=datetime.now(timezone.utc),
        ),
        OpenPosition(
            ticket=2,
            symbol="EURUSD",
            broker_symbol="EURUSDm",
            side=Side.LONG,
            volume=0.20,
            entry_price=1.06500,
            current_price=1.06520,
            sl=1.06300,
            tp=1.06950,
            initial_risk_usd=40.0,
            unrealized_pnl=4.0,
            opened_at=datetime.now(timezone.utc),
        ),
    ]

    # Increase max_open_positions so we specifically test the USD correlation guard on GBPUSD LONG (-0.75% more Short USD => -1.90% > 1.25% cap!)
    firewall.settings.max_open_positions = 5
    gbp_quote = QuoteTick(
        symbol="GBPUSD",
        broker_symbol="GBPUSDm",
        timestamp=datetime.now(timezone.utc),
        bid=1.27800,
        ask=1.27812,
        point=0.00001,
        tick_value=1.00,
        tick_size=0.00001,
    )
    gbp_setup = CandidateSetup(
        setup_id="TEST-GBP",
        timestamp=datetime.now(timezone.utc),
        symbol="GBPUSD",
        tier=3,
        side=Side.LONG,
        setup_type=SetupType.VWAP_EMA_PULLBACK,
        htf_bias="BULLISH",
        entry_price=1.27812,
        stop_loss=1.27612,
        take_profit=1.28252,
        atr=0.0012,
        adx=26.0,
        rsi=55.0,
        vwap_distance_atr=0.4,
        spread_points=12.0,
        spread_to_sl_ratio=0.06,
        rr_ratio=2.2,
        quant_score=80.0,
        session_label="NY_OVERLAP_PRIME",
    )

    res = firewall.validate_and_size(gbp_setup, account, gbp_quote, existing_positions)
    assert not res.approved
    assert any("USD_CORRELATION_CAP" in r for r in res.rejection_reasons)


def test_daily_drawdown_lock_blocks_new_orders(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    profiles = load_symbol_profiles()
    firewall = DeterministicRiskFirewall(settings, profiles)

    # 3.0% daily drawdown exceeds 2.5% max_daily_loss_pct
    account = AccountSnapshot(
        equity=9700.0,
        balance=9700.0,
        free_margin=9700.0,
        day_starting_equity=10000.0,
        peak_equity=10000.0,
    )
    gold_quote = QuoteTick(
        symbol="XAUUSD",
        broker_symbol="XAUUSDm",
        timestamp=datetime.now(timezone.utc),
        bid=2680.00,
        ask=2680.18,
        point=0.01,
        tick_value=1.00,
        tick_size=0.01,
    )
    setup = CandidateSetup(
        setup_id="TEST-DD",
        timestamp=datetime.now(timezone.utc),
        symbol="XAUUSD",
        tier=1,
        side=Side.LONG,
        setup_type=SetupType.LIQUIDITY_SWEEP_FVG,
        htf_bias="BULLISH",
        entry_price=2680.18,
        stop_loss=2677.68,
        take_profit=2685.80,
        atr=1.7,
        adx=28.0,
        rsi=54.0,
        vwap_distance_atr=0.3,
        spread_points=18.0,
        spread_to_sl_ratio=0.072,
        rr_ratio=2.25,
        quant_score=88.0,
        session_label="NY_OVERLAP_PRIME",
    )
    res = firewall.validate_and_size(setup, account, gold_quote, [])
    assert not res.approved
    assert any("DAILY_LOSS_LOCK" in r for r in res.rejection_reasons)


def test_end_to_end_engine_cycle_and_kill_switch(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    engine = TradingAgentEngine(settings=settings)
    import asyncio

    cycle_out = asyncio.run(engine.run_single_cycle(auto_execute=True))
    assert cycle_out["trading_mode"] == "paper"
    assert cycle_out["candidates_found"] >= 1

    # Verify Gold-first priority: first evaluated candidate should be XAUUSD
    first_eval = cycle_out["evaluations"][0]
    assert first_eval["setup"]["symbol"] == "XAUUSD"

    # Trigger emergency kill switch and verify all positions close
    kill_out = engine.trigger_emergency_kill_switch()
    assert kill_out["kill_switch_active"] is True
    assert len(engine.broker.get_open_positions()) == 0


def test_spread_aware_ablation_backtester_and_api(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    profiles = load_symbol_profiles()
    mem = StateAndMemoryStore(settings.sqlite_path)
    df = generate_realistic_intraday_dataset("XAUUSD", n_bars=900, seed=101)
    tester = SpreadAwareEventBacktester(settings, profiles["XAUUSD"], mem, tick_value_per_point=1.0)

    raw_bt = tester.run(df, use_agent_committee=False)
    agent_bt = tester.run(df, use_agent_committee=True)
    assert raw_bt.bars_tested == 900
    assert agent_bt.total_trades <= raw_bt.total_trades

    app = create_app(settings=settings)
    with TestClient(app) as client:
        r = client.get("/api/status")
        assert r.status_code == 200
        status_json = r.json()
        assert status_json["watchlist"][0]["symbol"] == "XAUUSD"
        assert "unit_label" in status_json["watchlist"][0]
        assert status_json["autopilot"]["enabled"] is False

        # Toggle built-in Autopilot on & off via API
        ap_on = client.post("/api/autopilot", json={"enabled": True})
        assert ap_on.status_code == 200
        assert ap_on.json()["enabled"] is True
        ap_off = client.post("/api/autopilot", json={"enabled": False})
        assert ap_off.status_code == 200
        assert ap_off.json()["enabled"] is False

        # Regression test: /api/backtest inside running async event loop must succeed (HTTP 200)
        bt_resp = client.post("/api/backtest", json={"symbol": "XAUUSD", "bars": 600, "starting_equity": 10000})
        assert bt_resp.status_code == 200
        assert bt_resp.json()["bars_tested"] == 600

        # Regression test: if one symbol raises RuntimeError on broker, /api/status & /api/scan stay 200 OK
        orig_get_quote = app.state.engine.broker.get_quote

        def flaky_quote(sym: str) -> QuoteTick:
            if sym == "NAS100":
                raise RuntimeError("Failed to fetch MT5 tick/info for NAS100: (-4, 'Terminal: Not found')")
            return orig_get_quote(sym)

        app.state.engine.broker.get_quote = flaky_quote
        r_degraded = client.get("/api/status")
        assert r_degraded.status_code == 200
        nas_entry = next(w for w in r_degraded.json()["watchlist"] if w["symbol"] == "NAS100")
        assert nas_entry["available"] is False
        gold_entry = next(w for w in r_degraded.json()["watchlist"] if w["symbol"] == "XAUUSD")
        assert gold_entry["available"] is True

        scan_degraded = client.post("/api/scan?auto_execute=false")
        assert scan_degraded.status_code == 200


def test_windows_launcher_scripts_avoid_self_termination() -> None:
    root = Path(__file__).resolve().parents[1]
    start_bat = (root / "scripts" / "start_tradingagent.bat").read_text(encoding="utf-8")
    stop_bat = (root / "scripts" / "stop_tradingagent.bat").read_text(encoding="utf-8")

    # Launcher title must never match the taskkill WINDOWTITLE filter
    assert "title TA001_Bootstrapper" in start_bat
    assert "TA001_Live_Engine*" in start_bat
    assert "TradingAgent*" not in start_bat
    assert "-m tradingagent.cli dashboard --autopilot" in start_bat
    assert "TA001_Live_Engine*" in stop_bat


def test_real_mt5_history_loader_and_parquet_cache(tmp_path: Path) -> None:
    """Verifies Weakness #5 fix: real MT5 history takes priority, normalizes 3-digit spreads/tick_value, and caches Parquet."""
    settings = AppSettings(
        trading_mode="paper",
        llm_enabled=False,
        sqlite_path=tmp_path / "state.sqlite3",
        duckdb_path=tmp_path / "catalog" / "market_data.duckdb",
    )
    profiles = load_symbol_profiles()
    gold_prof = profiles["XAUUSD"]

    class MockJustMarketsAdapter(BrokerAdapter):
        def connect(self) -> bool:
            return True

        def disconnect(self) -> None:
            pass

        def is_connected(self) -> bool:
            return True

        def list_available_symbols(self) -> list[str]:
            return ["XAUUSD.m"]

        def get_account_snapshot(self) -> AccountSnapshot:
            return AccountSnapshot(server="JustMarkets-Demo", equity=374.38, balance=374.38, free_margin=374.38)

        def get_quote(self, canonical_symbol: str) -> QuoteTick:
            return QuoteTick(
                symbol="XAUUSD",
                broker_symbol="XAUUSD.m",
                timestamp=datetime.now(timezone.utc),
                bid=2910.000,
                ask=2910.220,
                point=0.001,       # 3-digit broker quote
                tick_value=0.10,   # $0.10 per 0.001 move => $1.00 per $0.01 canonical point
                tick_size=0.001,
            )

        def get_bars(self, canonical_symbol: str, timeframe: str = "M5", count: int = 300):
            df = generate_realistic_intraday_dataset("XAUUSD", n_bars=count, seed=42)
            # Simulate raw 3-decimal MT5 spread column (220 broker points = $0.22 = 22.0 canonical points)
            df["spread"] = 220
            return df

        def get_open_positions(self) -> list[OpenPosition]:
            return []

        def place_market_order(self, *args, **kwargs):
            raise NotImplementedError

        def modify_position_sl_tp(self, *args, **kwargs) -> bool:
            return True

        def close_position(self, *args, **kwargs):
            raise NotImplementedError

        def close_all_positions(self, *args, **kwargs):
            return []

    jm_broker = MockJustMarketsAdapter()

    # 1. Live connected MT5 adapter -> fetches real bars, normalizes 220 -> 22.0 pts & 0.10 -> 1.0 tick_val, writes Parquet
    live_bundle = load_backtest_dataset("XAUUSD", 700, settings, gold_prof, broker=jm_broker, source="auto")
    assert live_bundle.is_real_history is True
    assert "MT5_REAL_HISTORY (JustMarkets-Demo: XAUUSD.m)" == live_bundle.data_source
    assert live_bundle.tick_value_per_point == 1.0
    assert float(live_bundle.df["spread"].iloc[0]) == 22.0
    assert Path(live_bundle.cache_path).exists()

    # 2. When MT5 is offline (broker=None), auto-loader prioritizes the real cached Parquet archive over synthetic!
    cached_bundle = load_backtest_dataset("XAUUSD", 600, settings, gold_prof, broker=None, source="auto")
    assert cached_bundle.is_real_history is True
    assert "PARQUET_REAL_CACHE (JustMarkets-Demo: XAUUSD.m)" == cached_bundle.data_source
    assert len(cached_bundle.df) == 600
    assert cached_bundle.tick_value_per_point == 1.0

    # 3. Verify /api/backtest automatically picks up the cached real JustMarkets Parquet archive too
    app = create_app(settings=settings)
    with TestClient(app) as client:
        resp = client.post("/api/backtest", json={"symbol": "XAUUSD", "bars": 600, "starting_equity": 0})
        assert resp.status_code == 200
        out = resp.json()
        assert out["is_real_history"] is True
        assert "JustMarkets-Demo: XAUUSD.m" in out["data_source"]


def test_gold_reserved_third_slot_allows_only_xauusd(tmp_path: Path) -> None:
    """When 2 non-Gold positions are open, ONLY XAUUSD is allowed to take the 3rd VIP slot; non-Gold is blocked."""
    settings = _make_test_settings(tmp_path)
    profiles = load_symbol_profiles()
    firewall = DeterministicRiskFirewall(settings, profiles)

    acct = AccountSnapshot(
        equity=374.0,
        balance=374.0,
        free_margin=330.0,
        leverage=500,
        day_starting_equity=374.0,
        peak_equity=374.0,
    )
    two_non_gold_open = [
        OpenPosition(
            ticket=101,
            symbol="EURUSD",
            broker_symbol="EURUSD.m",
            side=Side.LONG,
            volume=0.02,
            entry_price=1.07200,
            current_price=1.07240,
            sl=1.07060,
            tp=1.07520,
            initial_risk_usd=2.80,
            unrealized_pnl=0.80,
            opened_at=datetime.now(timezone.utc),
        ),
        OpenPosition(
            ticket=102,
            symbol="NAS100",
            broker_symbol="US100.std",
            side=Side.LONG,
            volume=0.01,
            entry_price=20500.0,
            current_price=20515.0,
            sl=20475.0,
            tp=20560.0,
            initial_risk_usd=2.50,
            unrealized_pnl=1.50,
            opened_at=datetime.now(timezone.utc),
        ),
    ]

    # 1. A 3rd non-Gold asset (USDCAD) MUST be rejected because max_open_positions=2 for non-Gold
    cad_quote = QuoteTick(
        symbol="USDCAD",
        broker_symbol="USDCAD.m",
        timestamp=datetime.now(timezone.utc),
        bid=1.39100,
        ask=1.39112,
        point=0.00001,
        tick_value=0.72,
        tick_size=0.00001,
    )
    cad_setup = CandidateSetup(
        setup_id="TEST-CAD-3RD",
        timestamp=datetime.now(timezone.utc),
        symbol="USDCAD",
        tier=3,
        side=Side.LONG,
        setup_type=SetupType.VWAP_EMA_PULLBACK,
        htf_bias="BULLISH",
        entry_price=1.39112,
        stop_loss=1.38962,
        take_profit=1.39452,
        atr=0.0010,
        adx=26.0,
        rsi=54.0,
        vwap_distance_atr=0.3,
        spread_points=12.0,
        spread_to_sl_ratio=0.08,
        rr_ratio=2.26,
        quant_score=84.0,
        session_label="NY_OVERLAP_PRIME",
    )
    cad_res = firewall.validate_and_size(cad_setup, acct, cad_quote, two_non_gold_open)
    assert cad_res.approved is False
    assert any("MAX_OPEN_POSITIONS" in r for r in cad_res.rejection_reasons)

    # 2. Tier-1 Gold (XAUUSD) MUST be approved as the 3rd VIP position even with 2 non-Gold positions open!
    gold_quote = QuoteTick(
        symbol="XAUUSD",
        broker_symbol="XAUUSD.m",
        timestamp=datetime.now(timezone.utc),
        bid=2910.000,
        ask=2910.180,
        point=0.001,
        tick_value=0.10,  # $1.00 per $1 move at 0.01 lot
        tick_size=0.001,
    )
    gold_setup = CandidateSetup(
        setup_id="TEST-GOLD-3RD-VIP",
        timestamp=datetime.now(timezone.utc),
        symbol="XAUUSD",
        tier=1,
        side=Side.LONG,
        setup_type=SetupType.LIQUIDITY_SWEEP_FVG,
        htf_bias="BULLISH",
        entry_price=2910.180,
        stop_loss=2903.980,   # $6.20 risk on 0.01 lot = 1.66% of $374
        take_profit=2923.820,
        atr=4.20,
        adx=29.0,
        rsi=55.0,
        vwap_distance_atr=0.25,
        spread_points=18.0,
        spread_to_sl_ratio=0.029,
        rr_ratio=2.20,
        quant_score=91.0,
        session_label="NY_OVERLAP_PRIME",
    )
    gold_res = firewall.validate_and_size(gold_setup, acct, gold_quote, two_non_gold_open)
    assert gold_res.approved is True
    assert gold_res.calculated_lots == 0.01

    # 3. If Gold + 1 non-Gold (2 positions total) are open, non-Gold still CANNOT open as a 3rd position
    gold_plus_one = [
        two_non_gold_open[0],
        OpenPosition(
            ticket=103,
            symbol="XAUUSD",
            broker_symbol="XAUUSD.m",
            side=Side.LONG,
            volume=0.01,
            entry_price=2910.180,
            current_price=2912.000,
            sl=2910.400,
            tp=2923.820,
            initial_risk_usd=6.20,
            unrealized_pnl=1.82,
            opened_at=datetime.now(timezone.utc),
            be_moved=True,
        ),
    ]
    cad_res_2 = firewall.validate_and_size(cad_setup, acct, cad_quote, gold_plus_one)
    assert cad_res_2.approved is False
    assert any("MAX_OPEN_POSITIONS" in r for r in cad_res_2.rejection_reasons)


def test_mission_control_telemetry_and_candles_api(tmp_path: Path) -> None:
    """Verifies live 6-stage telemetry, 7 specialist agent cards, 2+1 slot policy, and M5 candles endpoint."""
    settings = _make_test_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        scan_r = client.post("/api/scan?auto_execute=true")
        assert scan_r.status_code == 200

        st = client.get("/api/status").json()
        assert st["slot_policy"]["base_max_positions"] == 2
        assert st["slot_policy"]["gold_reserved_extra_slot"] is True
        assert st["slot_policy"]["total_max_with_gold"] == 3
        assert len(st["telemetry"]["stages"]) == 6
        assert len(st["telemetry"]["agents"]) == 7
        assert len(st["telemetry"]["events"]) >= 2

        if st["open_positions"]:
            pos0 = st["open_positions"][0]
            assert 1 <= pos0["lifecycle_step"] <= 5
            assert "current_r" in pos0
            assert "progress_pct" in pos0

        candles_r = client.get("/api/candles/XAUUSD?limit=60")
        assert candles_r.status_code == 200
        cdata = candles_r.json()
        assert cdata["symbol"] == "XAUUSD"
        assert len(cdata["candles"]) == 60
        assert "vwap" in cdata["candles"][-1]


def test_three_stage_chandelier_trailing_and_regime_engine(tmp_path: Path) -> None:
    """Verifies Stage 2 Profit-Plus BE (+1.15R) -> Stage 3 Chandelier ATR Ratchet Trail (+1.55R+) & Asian chop block."""
    settings = _make_test_settings(tmp_path)
    engine = TradingAgentEngine(settings=settings)
    broker = engine.broker

    # 1. Verify Asian off-peak hour (03:00 UTC) is strictly blocked on XAUUSD
    asian_time = datetime.now(timezone.utc).replace(hour=3)
    m5 = broker.get_bars("XAUUSD", "M5", 260)
    h1 = broker.get_bars("XAUUSD", "H1", 120)
    assert engine.scanner.evaluate_symbol(engine.profiles["XAUUSD"], m5, h1, 18.0, now_utc=asian_time) is None

    # 2. Place a LONG XAUUSD position and step price through Stage 2 (+1.25R) and Stage 3 (+2.20R)
    q0 = broker.get_quote("XAUUSD")
    entry = q0.ask
    init_r = 5.00
    sl0 = round(entry - init_r, 2)
    tp0 = round(entry + 3.20 * init_r, 2)
    rec = broker.place_market_order("XAUUSD", Side.LONG, 0.05, sl=sl0, tp=tp0, initial_risk_usd=25.0)
    assert rec.success and rec.ticket is not None

    # Push live bar close to +1.25R -> should trigger Stage 2 Profit-Plus Break-Even Shield
    idx_last = broker._bars["XAUUSD"].index[-1]
    broker._bars["XAUUSD"].loc[idx_last, "close"] = round(entry + 1.25 * init_r, 2)
    broker._bars["XAUUSD"].loc[idx_last, "high"] = round(entry + 1.28 * init_r, 2)
    acts_be = engine.risk.manage_open_positions_intraday(broker)
    pos_after_be = broker.get_open_positions()[0]
    assert len(acts_be) == 1
    assert pos_after_be.be_moved is True
    assert pos_after_be.sl > entry
    be_sl = pos_after_be.sl

    # Push live bar high/close to +2.30R -> should trigger Stage 3 Chandelier ATR Volatility Ratchet higher than BE SL!
    broker._bars["XAUUSD"].loc[idx_last, "close"] = round(entry + 2.25 * init_r, 2)
    broker._bars["XAUUSD"].loc[idx_last, "high"] = round(entry + 2.35 * init_r, 2)
    acts_trail = engine.risk.manage_open_positions_intraday(broker)
    pos_after_trail = broker.get_open_positions()[0]
    assert len(acts_trail) == 1
    assert "Chandelier ATR Trail" in acts_trail[0]
    assert pos_after_trail.sl > be_sl
    trailed_sl = pos_after_trail.sl

    # Shallow pullback to +1.80R -> Chandelier SL must NEVER move backward!
    broker._bars["XAUUSD"].loc[idx_last, "close"] = round(entry + 1.80 * init_r, 2)
    engine.risk.manage_open_positions_intraday(broker)
    assert broker.get_open_positions()[0].sl == trailed_sl


def test_hft_scalp_mode_and_settings_api(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        data = r_get.json()
        assert data["strategy_mode"] == "SWING"
        assert "scalp_be_trigger_r" in data

        r_post = client.post(
            "/api/settings",
            json={
                "strategy_mode": "HFT_SCALP",
                "scalp_use_tp": False,
                "scalp_max_positions": 4,
            },
        )
        assert r_post.status_code == 200
        updated = r_post.json()["settings"]
        assert updated["strategy_mode"] == "HFT_SCALP"
        assert updated["scalp_use_tp"] is False
        assert updated["scalp_max_positions"] == 4
