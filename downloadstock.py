# -*- coding: utf-8 -*-
"""
文件名：downloadstock.py  （优化提速版 + refresh-only 子命令）

关键改动
- 交易日历全局缓存（按交易所），每票只做列表切片，不再重复 trade_cal
- 先判定是否有“新交易日”再决定是否调 pro_bar
- 令牌桶限速 + 抖动，避免瞬时触顶；默认每分钟 N 个令牌，按秒级补充
- read_sql 统一使用 SQLAlchemy engine，消除 pandas 告警
- 增量 + 无原表时，支持 warm-start（仅近 N 个交易日），默认 400
- 【修复】load_existing_adj_factor 使用 SQLAlchemy 2.x 安全参数写法，解决 ArgumentError
- 【新增】--refresh-only 子命令：批量补建 + 刷新所有 mv_qfq_* 物化视图
"""

import os, re, sys, time, math, logging, argparse, random, threading
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Callable
from decimal import Decimal, ROUND_HALF_UP, ROUND_HALF_EVEN, ROUND_DOWN, InvalidOperation
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date
from contextlib import closing
import numpy as np

# === 计算“今天”的 YYYYMMDD（A 股口径：北京时间） ===
try:
    from zoneinfo import ZoneInfo  # Python 3.9+
    _TODAY_YMD = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
except Exception:
    _TODAY_YMD = datetime.now().strftime("%Y%m%d")

import pandas as pd
import tushare as ts
from sqlalchemy import create_engine, text as sa_text
import psycopg2
from psycopg2.extras import execute_values


# ===================== 1) 配置与参数 =====================

@dataclass
class Config:
    # --- 数据库连接 ---
    db_host: str = os.getenv("PG_HOST", "127.0.0.1")
    db_port: int = int(os.getenv("PG_PORT", "5432"))
    db_name: str = os.getenv("PG_DB", "postgres")
    db_user: str = os.getenv("PG_USER", "postgres")
    db_pass: str = os.getenv("PG_PASS", "liuyudims83")
    schema:  str = os.getenv("PG_SCHEMA", "public")

    # --- TuShare token ---
    tushare_token: str = os.getenv("TUSHARE_TOKEN", "5f37df276dab4fff9a3783499fd18174ec34caf4a84dc1e953c7d987")

    # --- 股票列表来源 ---
    source_table: str = os.getenv("SOURCE_TABLE", "Stocklist")
    ts_code_column: str = os.getenv("TS_CODE_COLUMN", "ts_code")
    where: str = os.getenv("SOURCE_WHERE", "")

    # --- 时间窗口与锚点 ---
    start_date: str = os.getenv("START_DATE", "19900101")
    end_date:   str = os.getenv("END_DATE",   _TODAY_YMD)

    # --- 模式：全量/增量 ---
    mode: str = os.getenv("MODE", "incremental")           # 'full' 或 'incremental'
    resume_if_exists: bool = os.getenv("RESUME_IF_EXISTS","true").lower() in ("1","true","yes")

    # --- 输出形态：视图/物化视图/落表 ---
    create_views: bool = os.getenv("CREATE_VIEWS","true").lower() in ("1","true","yes")
    materialized: bool = os.getenv("MATERIALIZED","true").lower() in ("1","true","yes")
    persist_qfq: bool  = os.getenv("PERSIST_QFQ","false").lower() in ("1","true","yes")

    # --- 表名规则 ---
    table_naming: str = os.getenv("TABLE_NAMING", "numeric")  # 'numeric' 或 'prefixed'
    table_prefix: str = os.getenv("TABLE_PREFIX", "stock_")

    # --- 精度与舍入 ---
    round_mode: str = os.getenv("ROUND_MODE", "HALF_UP")   # HALF_UP/HALF_EVEN/DOWN
    precision_2_cols: List[str] = None
    precision_4_cols: List[str] = None

    # --- 性能：并发/限速/切片/重试 ---
    max_workers: int = int(os.getenv("MAX_WORKERS", "12"))
    max_calls_per_minute: int = int(os.getenv("MAX_CALLS_PER_MINUTE", "500"))
    max_rows_per_call: int = int(os.getenv("MAX_ROWS_PER_CALL", "6000"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "5"))
    backoff_base: float = float(os.getenv("RETRY_BACKOFF_SEC", "1.5"))

    # --- 重算策略（落表用） ---
    resync_mode: str = os.getenv("RESYNC_MODE","from_first_diff")  # 'from_first_diff' 或 'full'

    # --- 其它 ---
    progress: bool = os.getenv("PROGRESS","true").lower() in ("1","true","yes")
    progress_every: int = int(os.getenv("PROGRESS_EVERY","1"))
    verbose: bool = os.getenv("VERBOSE","true").lower() in ("1","true","yes")
    dry_run: bool = os.getenv("DRY_RUN","false").lower() in ("1","true","yes")

    # --- 增量首次入库的 warm-start（最近 N 个交易日） ---
    warm_start_days: int = int(os.getenv("WARM_START_DAYS", "400"))

    # --- 刷新子命令参数 ---
    refresh_only: bool = False
    refresh_concurrently: bool = True   # 有唯一索引则并发刷新，不阻塞读


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="TuShare未复权+因子 → 本地统一锚点前复权 → 增量更新/自动重算/刷新视图",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # DB/TuShare
    p.add_argument("--db-host"); p.add_argument("--db-port", type=int)
    p.add_argument("--db-name"); p.add_argument("--db-user"); p.add_argument("--db-pass"); p.add_argument("--schema")
    p.add_argument("--tushare-token")
    # 列表与窗口
    p.add_argument("--source-table"); p.add_argument("--ts-code-column"); p.add_argument("--where")
    p.add_argument("--start-date"); p.add_argument("--end-date")
    # 模式与表名
    p.add_argument("--mode", choices=["full","incremental"]); p.add_argument("--resume-if-exists", choices=["true","false"])
    p.add_argument("--table-naming", choices=["numeric","prefixed"]); p.add_argument("--table-prefix")
    # 输出路线
    p.add_argument("--create-views", choices=["true","false"])
    p.add_argument("--materialized", choices=["true","false"])
    p.add_argument("--persist-qfq", choices=["true","false"])
    # 精度
    p.add_argument("--round-mode", choices=["HALF_UP","HALF_EVEN","DOWN"])
    p.add_argument("--precision-2-cols"); p.add_argument("--precision-4-cols")
    # 性能
    p.add_argument("--max-workers", type=int); p.add_argument("--max-calls-per-minute", type=int)
    p.add_argument("--max-rows-per-call", type=int); p.add_argument("--max-retries", type=int); p.add_argument("--backoff-base", type=float)
    # 其它
    p.add_argument("--progress", choices=["true","false"]); p.add_argument("--progress-every", type=int)
    p.add_argument("--verbose", choices=["true","false"]); p.add_argument("--dry-run", choices=["true","false"])
    p.add_argument("--resync-mode", choices=["from_first_diff","full"])
    p.add_argument("--warm-start-days", type=int)

    # 刷新/补建 MV 子命令
    p.add_argument("--refresh-only", action="store_true", help="仅补建/刷新 mv_qfq_* 物化视图，不下载数据")
    p.add_argument("--refresh-concurrently", choices=["true","false"], help="使用 CONCURRENTLY 刷新（需唯一索引）")

    args = p.parse_args()
    cfg = Config()
    for k, v in vars(args).items():
        if v is None: continue
        if k in ("refresh_only",):  # bool flag
            setattr(cfg, k, bool(v))
            continue
        if v in ("true","false"):
            setattr(cfg, k.replace("-","_"), v == "true")
        else:
            setattr(cfg, k.replace("-","_"), v)

    # 精度列默认
    if cfg.precision_2_cols is None:
        cfg.precision_2_cols = ['open','high','low','close','pre_close','change','pct_chg','vol']
    elif isinstance(cfg.precision_2_cols, str):
        cfg.precision_2_cols = [x.strip() for x in cfg.precision_2_cols.split(",") if x.strip()]

    if cfg.precision_4_cols is None:
        cfg.precision_4_cols = ['amount', 'adj_factor']
    elif isinstance(cfg.precision_4_cols, str):
        cfg.precision_4_cols = [x.strip() for x in cfg.precision_4_cols.split(",") if x.strip()]
    return cfg


# ===================== 2) 日志/连接/工具 =====================

def init_logging(verbose: bool):
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="[%(levelname)s] %(message)s")

def build_pg(host: str, port: int, db: str, user: str, pwd: str):
    uri = f"postgresql+psycopg2://{user}:{pwd}@{host}:{port}/{db}"
    engine = create_engine(uri, pool_pre_ping=True)
    conn_kwargs = dict(host=host, port=port, dbname=db, user=user, password=pwd,
                       options="-c client_encoding=UTF8")

    def conn_factory():
        conn = psycopg2.connect(**conn_kwargs)
        conn.autocommit = False
        return conn

    with engine.connect() as cx:
        dbn, hostip, hostport, sp = cx.execute(
            sa_text("SELECT current_database(), inet_server_addr(), inet_server_port(), current_setting('search_path')")
        ).fetchone()
        logging.info("连接落点：db=%s host=%s port=%s search_path=%s", dbn, hostip, hostport, sp)
    return engine, conn_factory

def print_progress(i: int, total: int, t0: float, every: int, enabled: bool):
    if not enabled or every <= 0: return
    if i % every != 0 and i != total: return
    bar_len = 30
    pct = (i / total) * 100 if total > 0 else 100.0
    filled = int(bar_len * i / total) if total > 0 else bar_len
    bar = "#" * filled + "-" * (bar_len - filled)
    elapsed = time.time() - t0
    eta = (elapsed / i * (total - i)) if i > 0 and total > 0 else 0
    print(f"\r进度 [{bar}] {i}/{total} ({pct:5.1f}%) | 已用 {elapsed:6.1f}s | 预计剩余 {eta:6.1f}s", end="", flush=True)
    if i == total: print()

ROUND_MAP = {"HALF_UP": ROUND_HALF_UP, "HALF_EVEN": ROUND_HALF_EVEN, "DOWN": ROUND_DOWN}

def quantize_value(x, q: Decimal, mode):
    if pd.isna(x): return x
    try:
        return float(Decimal(str(x)).quantize(q, rounding=mode))
    except (InvalidOperation, ValueError):
        return x

def quantize_per_column(df: pd.DataFrame, precision_map: Dict[str, int], round_mode: str) -> pd.DataFrame:
    if df.empty: return df
    mode = ROUND_MAP.get(round_mode, ROUND_HALF_UP)
    for col, places in precision_map.items():
        if col not in df.columns: continue
        q = Decimal('1') if places <= 0 else Decimal('0.' + '0'*(places-1) + '1')
        df[col] = df[col].apply(lambda x: quantize_value(x, q, mode))
    return df

def ts_code_to_table(ts_code: str, naming: str, prefix: str) -> str:
    m = re.search(r"(\d{6})", ts_code)
    if not m: return ""
    num = m.group(1)
    return f"{prefix}{num}" if naming == "prefixed" else num

def exchange_from_ts_code(ts_code: str) -> str:
    u = ts_code.upper()
    if ".SZ" in u: return "SZSE"
    if ".SH" in u: return "SSE"
    return "SSE"


# ===================== 3) 交易日历缓存与切片 =====================

class TradeCalendarCache:
    """按交易所缓存交易日历，进程内共享"""
    def __init__(self, pro, end_date: str):
        self.pro = pro
        self.end_date = end_date
        self.cache: Dict[str, List[str]] = {}

    def get_days(self, exchange: str, start_date: str) -> List[str]:
        if exchange not in self.cache:
            cal = self.pro.trade_cal(exchange=exchange, start_date="19900101", end_date=self.end_date, is_open="1")
            days = cal["cal_date"].astype(str).tolist()
            days.sort()
            self.cache[exchange] = days
        all_days = self.cache[exchange]
        # 截取 >= start_date 的部分（避免每票再次请求）
        return [d for d in all_days if d >= start_date]

def chunk_by_trading_days(days: List[str], max_rows_per_call: int) -> List[Tuple[str,str]]:
    res = []; n=len(days)
    for i in range(0, n, max_rows_per_call):
        res.append((days[i], days[min(i+max_rows_per_call, n)-1]))
    return res


# ===================== 4) 限速（令牌桶 + 抖动） =====================

class TokenBucketLimiter:
    """
    令牌桶：桶容量=每分钟额度，按秒补充；每次 acquire 消耗 1 令牌，不足则睡到下一个令牌可用
    加入 10~60ms 抖动，减少“节拍重叠”导致的突发
    """
    def __init__(self, rate_per_min: int):
        self.capacity = max(1, rate_per_min)
        self.tokens = float(self.capacity)  # 初始满桶
        self.refill_rate_per_sec = self.capacity / 60.0
        self.last = time.time()
        self._lock = threading.Lock()

    def acquire(self):
        with self._lock:
            now = time.time()
            # 补充
            elapsed = now - self.last
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate_per_sec)
            self.last = now
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                jitter = random.uniform(0.01, 0.06)
            else:
                need = 1.0 - self.tokens
                wait = need / self.refill_rate_per_sec + random.uniform(0.02, 0.08)
                jitter = max(0.0, wait)
                self.last = time.time() + jitter
                self.tokens = max(0.0, self.tokens - 1.0)
        time.sleep(jitter)


# ===================== 5) 读股票列表 =====================

def read_ts_codes(engine, schema: str, table: str, col: str, where: str) -> List[str]:
    sql=f'SELECT "{col}" FROM "{schema}"."{table}"'
    if where: sql+=f" WHERE {where}"
    df=pd.read_sql(sql, engine)
    return df[col].dropna().astype(str).str.strip().drop_duplicates().tolist()


# ===================== 6) 拉未复权+因子、清洗、锚点、本地前复权 =====================

def fetch_unadj_with_factor(ts_code: str, chunks: List[Tuple[str,str]], limiter: TokenBucketLimiter,
                            pro, max_retries: int, backoff_base: float) -> pd.DataFrame:
    frames=[]
    for (s,e) in chunks:
        attempt=0
        while True:
            try:
                limiter.acquire()
                df = ts.pro_bar(ts_code=ts_code, adj='none', start_date=s, end_date=e, freq='D', adjfactor='True')
                if df is not None and not df.empty: frames.append(df)
                break
            except Exception as ex:
                attempt+=1
                if attempt>max_retries:
                    logging.exception("下载失败 %s %s~%s: %s", ts_code,s,e,ex); raise
                sleep_s=(backoff_base**attempt) * (1.0 + random.uniform(-0.15, 0.15))
                logging.warning("下载失败重试(%s %s~%s 第%d次) %.2fs: %s", ts_code,s,e,attempt,sleep_s,ex)
                time.sleep(max(0.2, sleep_s))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    if "adj_factor" not in df.columns: df["adj_factor"]=pd.NA
    df = df.dropna(subset=["adj_factor"])
    keep=["ts_code","trade_date","open","high","low","close","pre_close","change","pct_chg","vol","amount","adj_factor"]
    for c in keep:
        if c not in df.columns: df[c]=pd.NA
    df=df[keep].copy()
    num_cols=["open","high","low","close","pre_close","change","pct_chg","vol","amount","adj_factor"]
    for c in num_cols: df[c]=pd.to_numeric(df[c], errors="coerce")
    df["trade_date"]=pd.to_datetime(df["trade_date"], format="%Y%m%d", errors="coerce").dt.date
    df=df.dropna(subset=["trade_date"]).sort_values("trade_date").drop_duplicates(subset=["trade_date"], keep="last")
    return df.reset_index(drop=True)

def find_anchor_trade_date(df: pd.DataFrame, end_date_str: str) -> pd.Timestamp:
    end_ts=pd.to_datetime(end_date_str, format="%Y%m%d")
    ser=pd.to_datetime(df["trade_date"])
    mask=ser<=end_ts
    return (ser[mask].max() if mask.any() else ser.min())

def apply_local_qfq(df: pd.DataFrame, anchor_ts: pd.Timestamp) -> pd.DataFrame:
    if df.empty: return df
    tmp=df.copy()
    tmp["trade_date_ts"]=pd.to_datetime(tmp["trade_date"])
    tmp=tmp.sort_values("trade_date_ts").reset_index(drop=True)
    tmp["adj_factor"]=tmp["adj_factor"].ffill().bfill()
    m=(tmp["trade_date_ts"]==anchor_ts)
    if not m.any(): m=(tmp["trade_date_ts"]<=anchor_ts)
    F_star=tmp.loc[m,"adj_factor"].iloc[-1]
    if pd.isna(F_star) or F_star==0: raise ValueError("锚点 F* 无效")
    ratio=tmp["adj_factor"]/F_star
    for col in ["open","high","low","close","pre_close"]:
        tmp[col]=tmp[col]*ratio
    tmp["change"]=tmp["close"]-tmp["pre_close"]
    tmp["pct_chg"]=(tmp["close"]/tmp["pre_close"]-1.0)*100.0
    return tmp.drop(columns=["trade_date_ts"])


# ===================== 7) PG：建表/UPSERT/视图 =====================

def normalize_pg_value(v):
    if v is None:
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if isinstance(v, pd.Timedelta):
        return v.to_pytimedelta()
    if isinstance(v, (datetime, date, Decimal, int)):
        return v
    if isinstance(v, float):
        return None if math.isnan(v) else v
    if pd.isna(v):
        return None
    return v

def ensure_raw_table(conn, schema: str, table: str):
    with conn.cursor() as cur:
        cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}";')
        cur.execute(
            f'CREATE TABLE IF NOT EXISTS "{schema}"."{table}" ('
            ' trade_date date PRIMARY KEY,'
            ' open NUMERIC(20,2), high NUMERIC(20,2), low NUMERIC(20,2), close NUMERIC(20,2),'
            ' pre_close NUMERIC(20,2), change NUMERIC(20,2), pct_chg NUMERIC(20,2),'
            ' vol NUMERIC(20,2), amount NUMERIC(20,4), adj_factor NUMERIC(20,4)'
            ');'
        )
    conn.commit()

def upsert_raw(conn, schema: str, table: str, df: pd.DataFrame, batch: int=2000) -> int:
    if df.empty: return 0
    cols=["trade_date","open","high","low","close","pre_close","change","pct_chg","vol","amount","adj_factor"]
    rec=[tuple(normalize_pg_value(df[c].iloc[i]) for c in cols) for i in range(len(df))]
    sql=(f'INSERT INTO "{schema}"."{table}"({",".join(cols)}) VALUES %s '
         'ON CONFLICT (trade_date) DO UPDATE SET '
         + ", ".join([f'{c}=EXCLUDED.{c}' for c in cols if c!="trade_date"]) + ';')
    total=len(rec); n=(total+batch-1)//batch; w=0
    with conn.cursor() as cur:
        for b in range(n):
            s=b*batch; e=min(s+batch,total)
            execute_values(cur, sql, rec[s:e])
            w+=e-s
        conn.commit()
    return w

def ensure_qfq_table(conn, schema: str, table: str):
    with conn.cursor() as cur:
        cur.execute(
            f'CREATE TABLE IF NOT EXISTS "{schema}"."{table}" ('
            ' trade_date date PRIMARY KEY,'
            ' open NUMERIC(20,2), high NUMERIC(20,2), low NUMERIC(20,2), close NUMERIC(20,2),'
            ' pre_close NUMERIC(20,2), change NUMERIC(20,2), pct_chg NUMERIC(20,2),'
            ' vol NUMERIC(20,2), amount NUMERIC(20,4), adj_factor NUMERIC(20,4)'
            ');'
        )
    conn.commit()

def upsert_qfq(conn, schema: str, table: str, df: pd.DataFrame, batch: int=2000) -> int:
    if df.empty: return 0
    cols=["trade_date","open","high","low","close","pre_close","change","pct_chg","vol","amount","adj_factor"]
    rec=[tuple(normalize_pg_value(df[c].iloc[i]) for c in cols) for i in range(len(df))]
    sql=(f'INSERT INTO "{schema}"."{table}"({",".join(cols)}) VALUES %s '
         'ON CONFLICT (trade_date) DO UPDATE SET '
         + ", ".join([f'{c}=EXCLUDED.{c}' for c in cols if c!="trade_date"]) + ';')
    total=len(rec); n=(total+batch-1)//batch; w=0
    with conn.cursor() as cur:
        for b in range(n):
            s=b*batch; e=min(s+batch,total)
            execute_values(cur, sql, rec[s:e])
            w+=e-s
        conn.commit()
    return w

def ensure_qfq_matview(conn, schema: str, mv_name: str, raw_table: str, anchor_date: str):
    q = f'''
    CREATE MATERIALIZED VIEW IF NOT EXISTS "{schema}"."{mv_name}" AS
    WITH base AS (
      SELECT
        trade_date,
        adj_factor,
        open, high, low, close, pre_close, change, pct_chg, vol, amount
      FROM "{schema}"."{raw_table}"
    ),
    anchor AS (
      SELECT adj_factor AS f_star
      FROM "{schema}"."{raw_table}"
      WHERE trade_date = (
        SELECT MAX(trade_date) FROM "{schema}"."{raw_table}"
        WHERE trade_date <= DATE '{anchor_date[:4]}-{anchor_date[4:6]}-{anchor_date[6:8]}'
      )
      LIMIT 1
    )
    SELECT
      b.trade_date,
      ROUND((b.open      * b.adj_factor / a.f_star)::numeric, 2) AS open,
      ROUND((b.high      * b.adj_factor / a.f_star)::numeric, 2) AS high,
      ROUND((b.low       * b.adj_factor / a.f_star)::numeric, 2) AS low,
      ROUND((b.close     * b.adj_factor / a.f_star)::numeric, 2) AS close,
      ROUND((b.pre_close * b.adj_factor / a.f_star)::numeric, 2) AS pre_close,
      ROUND(((b.close * b.adj_factor / a.f_star) - (b.pre_close * b.adj_factor / a.f_star))::numeric, 2) AS change,
      ROUND( ((b.close * b.adj_factor / a.f_star) / NULLIF((b.pre_close * b.adj_factor / a.f_star),0) - 1)*100, 2) AS pct_chg,
      ROUND(b.vol::numeric, 2) AS vol,
      ROUND(b.amount::numeric, 4) AS amount,
      ROUND(b.adj_factor::numeric, 4) AS adj_factor
    FROM base b CROSS JOIN anchor a
    WITH DATA;
    '''
    with conn.cursor() as cur:
        cur.execute(q)
    conn.commit()

def refresh_matview(conn, schema: str, mv_name: str):
    with conn.cursor() as cur:
        cur.execute(f'REFRESH MATERIALIZED VIEW "{schema}"."{mv_name}";')
    conn.commit()

def refresh_matview_concurrently(conn, schema: str, mv_name: str):
    with conn.cursor() as cur:
        cur.execute(f'REFRESH MATERIALIZED VIEW CONCURRENTLY "{schema}"."{mv_name}";')
    conn.commit()

def ensure_mv_unique_index(conn, schema: str, mv_name: str):
    with conn.cursor() as cur:
        cur.execute(f'CREATE UNIQUE INDEX IF NOT EXISTS "{mv_name}_udx" ON "{schema}"."{mv_name}"(trade_date);')
    conn.commit()

def rescale_qfq_table(conn, schema: str, qfq_table: str, scale: float):
    if math.isclose(scale, 1.0, rel_tol=1e-12, abs_tol=1e-12): return
    with conn.cursor() as cur:
        cur.execute(
            f'UPDATE "{schema}"."{qfq_table}" SET '
            f' open=open*%s, high=high*%s, low=low*%s, close=close*%s, pre_close=pre_close*%s,'
            f' change=(close*%s - pre_close*%s),'
            f' pct_chg=(CASE WHEN pre_close*%s!=0 THEN ((close*%s)/(pre_close*%s)-1)*100 ELSE NULL END);',
            (scale,scale,scale,scale,scale, scale,scale, scale,scale,scale)
        )
    conn.commit()


# ===================== 8) 因子比较 =====================

def load_existing_adj_factor(engine, schema: str, raw_table: str, until_date: str) -> pd.DataFrame:
    date_iso = f"{until_date[:4]}-{until_date[4:6]}-{until_date[6:8]}"
    sql = sa_text(
        f'SELECT trade_date, adj_factor FROM "{schema}"."{raw_table}" '
        f'WHERE trade_date <= DATE :until ORDER BY trade_date;'
    )
    return pd.read_sql(sql, engine, params={"until": date_iso})

def compare_factor_series(df_old: pd.DataFrame, df_new: pd.DataFrame, tol: float=1e-10) -> Tuple[str, Optional[float], Optional[pd.Timestamp]]:
    if df_old.empty or df_new.empty: return ('none', None, None)
    mrg=pd.merge(df_old, df_new, on="trade_date", how="inner", suffixes=("_old","_new")).dropna()
    if mrg.empty: return ('none', None, None)
    r=(mrg["adj_factor_new"]/mrg["adj_factor_old"]).astype(float)
    c=r.iloc[0]
    if (r - c).abs().max() <= tol:
        return ('scale', float(c), None)
    first_date = pd.to_datetime(mrg.loc[(r - c).abs().idxmax(),"trade_date"])
    return ('change', None, first_date)


# ===================== 9) 单只股票流水线 =====================

def process_symbol(engine, conn_factory: Callable[[], psycopg2.extensions.connection], pro, ts_code: str,
                   cfg: Config, limiter: TokenBucketLimiter, cal_cache: TradeCalendarCache) -> Tuple[str, int]:
    base = ts_code_to_table(ts_code, cfg.table_naming, cfg.table_prefix)
    if not base:
        logging.warning("跳过无效 ts_code: %s", ts_code); return "", 0
    raw_table = f'raw_{base}'
    qfq_table = f'qfq_{base}'
    mv_qfq   = f'mv_qfq_{base}'

    with closing(conn_factory()) as conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass(%s);", (f'{cfg.schema}."{raw_table}"',))
                exists = cur.fetchone()[0] is not None

            if exists and cfg.mode == "incremental" and cfg.resume_if_exists:
                df_max = pd.read_sql(f'SELECT MAX(trade_date) AS m FROM "{cfg.schema}"."{raw_table}";', engine)
                m = df_max["m"].iloc[0]
                start = (pd.to_datetime(m) + pd.Timedelta(days=1)).strftime("%Y%m%d") if pd.notna(m) else cfg.start_date
            else:
                if cfg.mode == "incremental" and not exists and cfg.warm_start_days > 0:
                    exch = exchange_from_ts_code(ts_code)
                    days_all = cal_cache.get_days(exch, "19900101")
                    if days_all:
                        start = days_all[-min(cfg.warm_start_days, len(days_all))]
                    else:
                        start = cfg.start_date
                else:
                    start = cfg.start_date

            end = cfg.end_date

            # 用“全局缓存”的交易日历，先判断是否真的有新交易日
            exchange = exchange_from_ts_code(ts_code)
            days = cal_cache.get_days(exchange, start)
            if not days:
                logging.info("无新交易日 %s %s~%s（直接跳过）", ts_code, start, end)
                return base, 0

            if exists and cfg.mode == "incremental" and cfg.resume_if_exists:
                df_max = pd.read_sql(f'SELECT MAX(trade_date) AS m FROM "{cfg.schema}"."{raw_table}";', engine)
                m = df_max["m"].iloc[0]
                if pd.notna(m):
                    last_cache_day = pd.to_datetime(days[-1], format="%Y%m%d")
                    if last_cache_day <= pd.to_datetime(m):
                        logging.info("无增量 %s（库内已到最新交易日）", ts_code)
                        anchor_date_str = pd.to_datetime(end, format="%Y%m%d").strftime("%Y%m%d")
                        if cfg.create_views and cfg.materialized and not cfg.persist_qfq:
                            ensure_qfq_matview(conn, cfg.schema, mv_qfq, raw_table, anchor_date_str)
                            try:
                                ensure_mv_unique_index(conn, cfg.schema, mv_qfq)
                                refresh_matview_concurrently(conn, cfg.schema, mv_qfq)
                            except Exception:
                                refresh_matview(conn, cfg.schema, mv_qfq)
                        return base, 0

            # 切片
            chunks = chunk_by_trading_days(days, cfg.max_rows_per_call)

            # 下载 & 清洗 & 精度量化
            raw = fetch_unadj_with_factor(ts_code, chunks, limiter, pro, cfg.max_retries, cfg.backoff_base)
            clean = prepare_df(raw)
            if clean.empty:
                logging.info("清洗后无数据 %s（可能停牌/退市/无增量）", ts_code)
                return base, 0
            precision_map = {c: 2 for c in cfg.precision_2_cols}; precision_map.update({c: 4 for c in cfg.precision_4_cols})
            clean = quantize_per_column(clean, precision_map, cfg.round_mode)
            if cfg.dry_run:
                logging.info("DRY-RUN %s:\n%s", ts_code, clean.head().to_string(index=False)); return base, 0

            # 写 raw
            ensure_raw_table(conn, cfg.schema, raw_table)
            w_raw = upsert_raw(conn, cfg.schema, raw_table, clean, batch=2000)

            # 因子变化检测（≤锚点）
            anchor_ts = find_anchor_trade_date(clean, end)
            anchor_date_str = anchor_ts.strftime("%Y%m%d")
            old_factor = load_existing_adj_factor(engine, cfg.schema, raw_table, anchor_date_str)
            new_factor = clean.loc[pd.to_datetime(clean["trade_date"]) <= anchor_ts, ["trade_date", "adj_factor"]].copy()
            status, scale, first_diff = compare_factor_series(old_factor, new_factor, tol=1e-10)

            # 路线 A：物化视图
            if cfg.create_views and cfg.materialized and not cfg.persist_qfq:
                ensure_qfq_matview(conn, cfg.schema, mv_qfq, raw_table, anchor_date_str)
                try:
                    ensure_mv_unique_index(conn, cfg.schema, mv_qfq)
                    refresh_matview_concurrently(conn, cfg.schema, mv_qfq)
                except Exception:
                    refresh_matview(conn, cfg.schema, mv_qfq)
                logging.info("[MV] %s REFRESH 完成；因子状态=%s%s", mv_qfq, status, f", scale≈{scale:.12f}" if scale else "")
                return base, w_raw

            # 路线 B：落表
            ensure_qfq_table(conn, cfg.schema, qfq_table)
            if status == 'scale' and scale is not None:
                rescale_qfq_table(conn, cfg.schema, qfq_table, scale)
                old_max = old_factor["trade_date"].max() if not old_factor.empty else None
                inc = clean.loc[pd.to_datetime(clean["trade_date"]) > (pd.to_datetime(old_max) if old_max is not None else pd.Timestamp.min)]
                if not inc.empty:
                    qfq_inc = apply_local_qfq(inc, anchor_ts)
                    qfq_inc = quantize_per_column(qfq_inc, precision_map, cfg.round_mode)
                    upsert_qfq(conn, cfg.schema, qfq_table, qfq_inc, batch=2000)
                logging.info("[QFQ] %s 常数缩放 scale≈%.12f，已整体重标并写入增量", qfq_table, scale)
                return base, int(w_raw)

            if status in ('none', 'change'):
                if status == 'change' and cfg.resync_mode == 'from_first_diff' and first_diff is not None:
                    cutoff = first_diff
                    need = clean.loc[pd.to_datetime(clean["trade_date"]) <= cutoff].copy()
                    tail = clean.loc[pd.to_datetime(clean["trade_date"]) > cutoff].copy()
                    qfq_need = apply_local_qfq(need, anchor_ts)
                    qfq_tail = apply_local_qfq(tail, anchor_ts)
                    qfq_all = pd.concat([qfq_need, qfq_tail], ignore_index=True)
                else:
                    qfq_all = apply_local_qfq(clean, anchor_ts)
                qfq_all = quantize_per_column(qfq_all, precision_map, cfg.round_mode)
                upsert_qfq(conn, cfg.schema, qfq_table, qfq_all, batch=2000)
                logging.info("[QFQ] %s 已按策略(%s)重算完成", qfq_table, cfg.resync_mode)
                return base, int(w_raw)

            return base, int(w_raw)
        except Exception:
            try:
                conn.rollback()
            except Exception as rollback_err:
                logging.warning("回滚失败 %s: %s", ts_code, rollback_err)
            raise


# ===================== 10) 列表/批量：补建 + 刷新 MV =====================

def list_raw_tables(engine, schema: str) -> List[str]:
    sql = sa_text("""
        SELECT tablename
        FROM pg_tables
        WHERE schemaname = :schema AND tablename ~ '^raw_\\d{6}$'
        ORDER BY tablename
    """)
    with engine.connect() as cx:
        rows = cx.execute(sql, {"schema": schema}).fetchall()
    return [r[0] for r in rows]

def ensure_and_refresh_mv_for_raw(conn_factory: Callable[[], psycopg2.extensions.connection], schema: str,
                                  raw_table: str, anchor_date: str, concurrently: bool=True):
    num6 = re.sub(r'^raw_', '', raw_table)
    mv_name = f"mv_qfq_{num6}"
    with closing(conn_factory()) as conn:
        try:
            ensure_qfq_matview(conn, schema, mv_name, raw_table, anchor_date)
            try:
                ensure_mv_unique_index(conn, schema, mv_name)
                if concurrently:
                    refresh_matview_concurrently(conn, schema, mv_name)
                else:
                    refresh_matview(conn, schema, mv_name)
            except Exception as e:
                logging.warning("并发刷新失败，回退普通刷新：%s (%s)", mv_name, e)
                refresh_matview(conn, schema, mv_name)
            return mv_name
        except Exception:
            try:
                conn.rollback()
            except Exception as rollback_err:
                logging.warning("MV 回滚失败 %s: %s", mv_name, rollback_err)
            raise


# ===================== 11) 主函数（并发调度） =====================

def main():
    cfg=parse_args(); init_logging(cfg.verbose)
    logging.info("本次 end_date 解析为：%s（默认=北京时间今天；可用 --end-date 覆盖）", cfg.end_date)
    logging.info("配置：%s", cfg)

    # 连接 PG
    engine, conn_factory = build_pg(cfg.db_host, cfg.db_port, cfg.db_name, cfg.db_user, cfg.db_pass)

    # ---- 子命令：仅刷新/补建 MV ----
    if cfg.refresh_only:
        if not cfg.create_views or not cfg.materialized:
            logging.warning("--refresh-only 需要物化视图路径（create_views/materialized）。已继续执行。")
        raw_tables = list_raw_tables(engine, cfg.schema)
        total = len(raw_tables)
        if total == 0:
            logging.info("未发现任何 raw_****** 表，跳过。"); return
        logging.info("发现 %d 个原始表，开始补建/刷新 mv_qfq_*（锚点=%s）", total, cfg.end_date)

        t0=time.time()
        ok=0
        def worker(raw_name):
            mv = ensure_and_refresh_mv_for_raw(conn_factory, cfg.schema, raw_name, cfg.end_date, cfg.refresh_concurrently)
            return mv

        with ThreadPoolExecutor(max_workers=max(1, cfg.max_workers)) as ex:
            futs=[ex.submit(worker, r) for r in raw_tables]
            for i,f in enumerate(as_completed(futs),1):
                try:
                    mvname = f.result()
                    ok += 1
                    logging.info("[MV OK] %4d/%d %s", i, total, mvname)
                except Exception as e:
                    logging.exception("[MV ERR] %s", e)
                print_progress(i, total, t0, cfg.progress_every, cfg.progress)
        logging.info("MV 补建/刷新完成：%d/%d", ok, total)

        # 释放资源
        try: engine.dispose()
        except: pass
        return

    # ---- 正常下载/增量路径 ----

    # 初始化 TuShare
    ts.set_token(cfg.tushare_token)
    pro = ts.pro_api(cfg.tushare_token)

    # 股票列表
    codes = read_ts_codes(engine, cfg.schema, cfg.source_table, cfg.ts_code_column, cfg.where)
    total=len(codes)
    if total==0:
        logging.warning("无 ts_code"); return

    limiter=TokenBucketLimiter(cfg.max_calls_per_minute)
    cal_cache = TradeCalendarCache(pro, cfg.end_date)

    ok=0; t0=time.time()
    with ThreadPoolExecutor(max_workers=cfg.max_workers) as ex:
        futs=[ex.submit(process_symbol, engine, conn_factory, pro, code, cfg, limiter, cal_cache) for code in codes]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                base, w = fut.result()
                if w>0: ok+=1
                logging.info("[OK] %4d/%d %s 写入raw=%d", i, total, base or "-", w)
            except Exception as e:
                logging.exception("[ERR] 任务失败：%s", e)
            print_progress(i, total, t0, cfg.progress_every, cfg.progress)

    # 释放资源
    try: engine.dispose()
    except: pass

    logging.info("完成：成功股票=%d/%d", ok, total)


if __name__ == "__main__":
    main()
