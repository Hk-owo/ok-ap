"""Explicitly launched production plans, independent of the super queue."""

from datetime import datetime

from src.core.base_game_task import BaseGameTask
from src.data.home_orders import BACKPACK_ITEMS
from src.home.planner import PARTICLES
from src.home.planning.data.state import HomeState
from src.home.planning.default_planner.planner import DefaultPlanner
from src.home.planning.execution.buildings import BuildingActions, catalog
from src.home.planning.execution.context_builder import (
    build_plan_context,
    plan_sources,
    reserved_stock,
)
from src.home.planning.execution.host_bridge import claim_production_buildings
from src.home.planning.execution.merchandise import run_extra
from src.home.planning.execution.terminal import (
    TerminalSession,
    resolve_home_account,
)
from src.home.planning.runtime.demand import Ledger
from src.home.planning.runtime.engine import Engine
from src.home.planning.runtime.plan_store import PLAN_ONCE as PLAN_ONCE
from src.home.planning.runtime.plan_store import PlanStore
from src.home.planning.runtime.progress import RunProgress
from src.home.planning.runtime.requests import MANUAL_ACTIONS, ActionRequests
from src.home.terminal import terminal_store
from src.icons import Icons
from src.super_queue.store import RuntimeStore


class HomePlannerTask(BaseGameTask):
    owns_game = True
    scroll_cursor_delay = 0.06
    once_sleep_time = 0.45

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visible = False
        self.name = "家园智能规划"
        self.description = self.tr("在家园内并行排产、自动交付高阶订单与穿插家园日常；高价绿箭头商品达标后自动加产。")
        self.action_requests = None
        self.progress = None
        self.extra_total = 0
        self.pending_plan = None
        self.icon = Icons.Task
        self.default_config = {
            "账号标识": "default",
            "单槽上限": 99999,
            "额外售价上限": 0,
            "计划列表": "",
            "自动交付订单": False,
            "收牧场": False,
            "自动孵化": False,
            "自动孵蛋": False,
            "自动添加种子": False,
        }

    def run(self):
        armed, self.pending_plan = self.pending_plan, None
        if armed is not True and armed != "terminal":
            raise ValueError(self.tr("请从家园智能规划页面启动。"))
        self.progress = RunProgress()
        runtime = RuntimeStore()
        try:
            with runtime.claim():
                saved = runtime.latest()
                if saved and saved.unconfirmed:
                    raise ValueError(self.tr("有批次尚未核实入包，请检查游戏后更新库存。"))
                self._run_plans(terminal_only=armed == "terminal")
        except Exception as exc:
            self.progress.phase("interrupted", str(exc))
            raise

    def _run_plans(self, *, terminal_only=False):
        self.extra_total = 0
        self.progress = progress = RunProgress()

        # Step 1: Account validation & terminal pre-check
        term_state = terminal_store.read()
        account = resolve_home_account(term_state, self.config)
        if term_state.running or term_state.slots or term_state.uncertain:
            raise ValueError(self.tr("有批次尚未核实入包，请检查游戏后更新库存。"))

        limit = int(self.config.get("单槽上限") or 99999)
        budget = 0 if terminal_only else int(self.config.get("额外售价上限") or 0)
        plan_store = PlanStore()
        limits = plan_store.slot_limits(account)
        index = catalog()

        # Step 2: Single TerminalSession writer for the entire run
        session = TerminalSession(self, terminal_store, term_state, index)
        capacity = {}
        actions = BuildingActions(self, index, capacity, add_seeds=lambda task, _p: HomePlannerTask._add_seeds(task))
        actions.inventory = actions.production.terminal = progress.terminal = session

        # Step 3: Load static plans, terminal demands, optional live orders -> Ledger
        plans, active_rules = plan_sources(
            term_state, index, plan_store, self.config, terminal_only=terminal_only, consume_once=True
        )
        live_orders = (
            not terminal_only
            and not any(r.source == "board" for r in term_state.pending)
            and self.config.get("自动交付订单") is True
            and not (term_state.delivery or term_state.delivery_orders or term_state.deliver_after)
        )
        if live_orders:
            progress.phase("orders")
            orders = dict(actions.read_orders())
            if orders:
                if "orders" in plans:
                    raise ValueError("reserved plan id: orders")
                plans["orders"] = tuple(orders.values())

        daily_actions = tuple(DefaultPlanner.daily_actions(self.config))
        extra_enabled = budget > 0
        if not plans and not daily_actions and not active_rules and budget <= 0:
            progress.phase("empty")
            self.log_info(self.tr("没有待执行的计划。"))
            return

        ledger = Ledger(account, plans, datetime.now(), plan_store.progress_root)

        # Step 4: Claim ready outputs -> pure inventory scan -> evaluate rules -> expand final capacity
        counts = {}
        if plans or active_rules or extra_enabled:
            progress.phase("collecting")
            if claim_production_buildings(self) and ledger.pending_collection():
                ledger.acknowledge_collection()
            progress.phase("inventory")
            counts = actions.reader.scan_inventory()
            term_state = session.state

        ctx, excluded = build_plan_context(
            term_state, index, ledger, counts, limits, limit, datetime.now(), rules=active_rules
        )
        ledger.add_ephemeral(d for d in ctx.demands if d.id not in ledger.demands)
        initial_stock = ctx.snapshot.stock
        capacity.update(ctx.snapshot.capacity)
        active_demands = [d for d in ctx.demands if ctx.progress[d.id]["remaining"]]
        verify_terminal = any(d.scope == "order" and d.item in index.products for d in ledger.demands.values())

        if not active_demands and not daily_actions and not extra_enabled:
            progress.phase("empty")
            self.log_info(self.tr("没有待执行的计划。"))
            return

        def produce_extra(latest, stock):
            progress.phase("extra")

            def update_extra(amount):
                self.extra_total = amount
                progress.phase("extra", self.tr("加产预计售价 {amount}/{limit}").format(amount=amount, limit=budget))

            try:
                self.extra_total = run_extra(
                    actions,
                    ledger,
                    latest,
                    budget,
                    limits,
                    limit,
                    update_extra,
                    stock_snapshot=stock,
                    before_start=session.invalidate,
                )
            finally:
                actions.production.leave()
            return self.tr("加产预计售价 {amount}/{limit}").format(amount=self.extra_total, limit=budget)

        if not active_demands and not daily_actions:
            try:
                progress.phase("finished", produce_extra(session.state, initial_stock))
            finally:
                plan_store.save_run_progress(account, ledger)
            return

        # Step 5: Replace projected capacity with the actual free slots.
        def observe(scope=None):
            if not plans and not active_rules:
                return {"stock": {}, "slots": {}, "capacity": {}}
            facts = actions.reader.observe(scope)
            if facts.get("stock"):
                facts["stock"] = reserved_stock(excluded, facts["stock"])
            return facts

        home_state = HomeState(account, observe)
        buildings = None
        if active_demands:
            progress.phase("scanning")
            facilities = actions.reader.scan_facilities(capacity)
            buildings = facilities.get("buildings")
            particles = facilities.pop("particles", None)
            if particles is not None:
                raw = {str(k): counts.get(k, 0) for k in BACKPACK_ITEMS}
                raw[str(PARTICLES)] = particles
                initial_stock = reserved_stock(excluded, raw)
            home_state.seed({"stock": initial_stock, **facilities})
        else:
            home_state.seed({"stock": initial_stock, "slots": {}, "capacity": {}})

        def before_action(action):
            if action.behavior in ("produce", "submit"):
                session.invalidate()

        registry = actions.registry(include_orders=True, include_hatch=True, include_ranch=True, include_daily=True)
        requests = ActionRequests(MANUAL_ACTIONS)
        self.action_requests = requests
        planner = DefaultPlanner()
        saved = plan_store.read_progress(account)
        timings = saved.get("visit_seconds")
        engine = None
        try:
            engine = Engine(
                home_state,
                index,
                ledger,
                planner,
                registry,
                requests=requests,
                timer=self.active_time,
                progress=progress,
                disabled=ctx.disabled,
                before_action=before_action,
                monitor=actions.production,
                slot_limits=limits,
                daily=daily_actions,
                timings=timings,
                verify_terminal=verify_terminal,
                log_fn=self.log_info,
            )
            engine.run_state.rates.update(saved.get("rates", {}))
            actions.production.monitor = True
            actions.production.group_visits = True
            try:
                engine.run(self)
            finally:
                actions.production.leave()
            if session.state.running or session.state.uncertain:
                progress.phase("unverified", self.tr("有批次尚未核实入包，请检查游戏后更新库存。"))
                return
            if engine.run_state.visit_error:
                raise RuntimeError(engine.run_state.visit_error)
            if engine.ready_to_collect or engine.completions:
                progress.phase("unverified", engine.stop_reason)
                return
            if (
                extra_enabled
                and engine.stop_reason in ("", "all demands settled", "no ready long-term actions")
                and not any(rec["paused"] for rec in ledger.records.values())
                and not ledger.failed
                and not ledger.inflight
                and not any(
                    ledger.records[d.id]["remaining"] for d in ledger.demands.values() if d.scope != "long_term"
                )
                and not engine.run_state.daily
            ):
                latest = terminal_store.read()
                if latest.pending or latest.running or latest.uncertain or latest.slots:
                    return
                self.action_requests = None
                engine.report("finished", reason=produce_extra(latest, engine.state.snapshot().stock))
        finally:
            self.action_requests = None
            requests.close()
            plan_store.save_run_progress(
                account,
                ledger,
                timings=engine.run_state.timings if engine else timings,
                buildings=buildings,
                rates=engine.run_state.rates if engine else None,
            )

    @staticmethod
    def _add_seeds(task):
        from src.tasks.onetime.home_daily_task import HomeDailyTask

        HomeDailyTask._add_seeds(task)
