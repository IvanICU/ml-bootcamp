"""mlbootcamp — the LIVE bridge between you and the one `atom` table.
Notebook 里 `import mlbootcamp as ml`,你每跑一次检查,尝试就实时写回 DB。

  ml.next()             下一个没过的主线任务(本质/练法/要求/你写什么)
  ml.show("dpo")        某个任务的全部
  ml.status()           进度:主线 X/75 过了
  ml.save("dpo", src)   把你当前的解存进 my_code 列
  ml.check("dpo", ok, code=None)   记录这次尝试(pass/fail/时间/代码)→ attempt_log 列;ok=True 则标 passed
"""
import sqlite3, json, datetime, os, threading, queue

DB=os.path.join(os.path.dirname(os.path.abspath(__file__)),"ml_calculus.db")
def _c():
    x=sqlite3.connect(DB, timeout=30)      # busy_timeout: retry up to 30s on a locked db instead of raising
    x.row_factory=sqlite3.Row
    x.execute("PRAGMA journal_mode=WAL")   # readers don't block the writer; safe for the single-file bootcamp DB
    return x
def _now(): return datetime.datetime.now().isoformat(timespec="seconds")

def _row(slug):
    c=_c(); r=c.execute("SELECT * FROM atom WHERE slug=?",(slug,)).fetchone(); c.close(); return r

# --- telemetry on its OWN db file, so logging a cell run NEVER waits on the content db's write lock ---
TDB=os.path.join(os.path.dirname(os.path.abspath(__file__)),"ml_telemetry.db")
_tinit=False
def _tc():
    global _tinit
    x=sqlite3.connect(TDB, timeout=3)          # short wait: telemetry is best-effort, must never hang a cell
    if not _tinit:
        x.execute("PRAGMA journal_mode=WAL"); x.execute("PRAGMA synchronous=NORMAL")
        x.execute("PRAGMA wal_autocheckpoint=200")   # keep the WAL small; it was growing unbounded
        x.execute("CREATE TABLE IF NOT EXISTS governance(id INTEGER PRIMARY KEY,atom_slug TEXT,kind TEXT,"
                  "value TEXT,attrs TEXT,updated_at TEXT)"); x.commit(); _tinit=True
    return x

_LC={}   # per-session lesson cache — parse each lesson JSON once, not on every ml.grade call
def _lesson(slug):
    if slug not in _LC:
        c=_c(); r=c.execute("SELECT lesson FROM atom WHERE slug=?",(slug,)).fetchone(); c.close()
        _LC[slug]=json.loads(r[0]) if r and r[0] else None
    return _LC[slug]

# NON-BLOCKING telemetry: the cell enqueues a record (O(1), in-memory) and returns instantly;
# a daemon thread drains the queue and writes to the telemetry db OFF the cell's critical path.
_Q=queue.Queue(maxsize=20000); _writer_on=False
def _writer():
    conn=None
    while True:
        rec=_Q.get()
        try:
            if conn is None: conn=_tc()
            conn.execute("INSERT INTO governance(atom_slug,kind,value,attrs,updated_at) VALUES(?,?,?,?,?)",rec)
            conn.commit()
        except Exception:
            conn=None                 # reset connection on any error; telemetry is best-effort
        finally:
            _Q.task_done()
def _log(atom_slug,kind,value,attrs):
    global _writer_on
    if not _writer_on:
        threading.Thread(target=_writer,daemon=True).start(); _writer_on=True
    try: _Q.put_nowait((atom_slug,kind,value,attrs,_now()))
    except Exception: pass            # queue full or any error -> drop the record, never block the cell

def next():
    c=_c()
    r=c.execute("SELECT * FROM atom WHERE pt_tier='main' AND passed=0 ORDER BY pt_order LIMIT 1").fetchone()
    c.close()
    if not r: print("🎉 主线全过了"); return
    _print_task(r)

def show(slug):
    r=_row(slug)
    if not r: print("没这个 atom:",slug); return
    _print_task(r)

def _print_task(r):
    o=f"#{r['pt_order']} " if r['pt_order'] else ""
    print(f"\n━━ {o}{r['slug']} — {r['title']} ━━")
    print(f"层: {r['pt_tier']}   练法: {r['practice_mode']}   已过: {'✅' if r['passed'] else '▢'}  (尝试 {r['attempt_count']} 次)")
    if r['body']:          print(f"\n本质: {r['body'].strip().splitlines()[0][:200]}")
    if r['requirement']:   print(f"要求: {r['requirement']}")
    if r['you_write']:     print(f"\n你写: {r['you_write'][:300]}")
    if r['machine_check']: print(f"机器判: {r['machine_check'][:300]}")
    if r['derives_from'] and r['derives_from']!='[]':
        print(f"前置: {', '.join(json.loads(r['derives_from']))}")
    print(f"\n→ 写完跑:  ml.check('{r['slug']}', ok=<你的检查表达式>)")

def status():
    c=_c()
    tot=c.execute("SELECT count(*) FROM atom WHERE pt_tier='main'").fetchone()[0]
    ok=c.execute("SELECT count(*) FROM atom WHERE pt_tier='main' AND passed=1").fetchone()[0]
    tries=c.execute("SELECT sum(attempt_count) FROM atom").fetchone()[0] or 0
    nx=c.execute("SELECT slug,pt_order FROM atom WHERE pt_tier='main' AND passed=0 ORDER BY pt_order LIMIT 1").fetchone()
    c.close()
    print(f"主线: {ok}/{tot} 过   总尝试: {tries}")
    if nx: print(f"下一个: #{nx['pt_order']} {nx['slug']}   (ml.next() 看详情)")

def save(slug, code):
    c=_c(); cur=c.execute("UPDATE atom SET my_code=? WHERE slug=?",(code,slug)); c.commit(); c.close()
    if cur.rowcount==0: print("没这个 atom:",slug); return
    print(f"存了 {slug} 的代码 ({len(code)} 字符)")

def check(slug, ok, code=None):
    """记录这次尝试:历史进 governance(kind='attempt'),当前状态更新 atom 列。实时写回。
    attempt_count/passed/first_passed_at 用单条原子 UPDATE...RETURNING 算出(而不是 Python
    里先 SELECT 再算 +1 再 UPDATE)—— 后者在两个进程/两个 notebook kernel 并发对同一个 slug
    调用 check() 时会丢更新(实测:3 个并发进程各 30 次 attempt,governance 里如实记了 90 条,
    但旧写法算出的 attempt_count 只剩 30,丢了 60 次)。"""
    try: ok=bool(ok)
    except Exception as e:   # e.g. ok=(pred==target) with no .all()/.item() — a non-scalar array/tensor
        print(f"ok 不能转成单个 True/False({e})。多元素的 array/tensor 先 .all()/.item() 再传进来。"); return None
    c=_c()
    exists=c.execute("SELECT 1 FROM atom WHERE slug=?",(slug,)).fetchone()
    if not exists: print("没这个 atom:",slug); c.close(); return None
    now=_now()
    cur=c.execute(
        """UPDATE atom SET
             attempt_count = attempt_count + 1,
             last_attempt_at = ?,
             passed = CASE WHEN ? THEN 1 ELSE passed END,
             first_passed_at = CASE WHEN ? AND passed = 0 THEN ? ELSE first_passed_at END
           WHERE slug = ?
           RETURNING attempt_count""",
        (now, ok, ok, now, slug))
    new_count=cur.fetchone()[0]
    # 历史 → governance(过程日志表),和上面的 UPDATE 同一个连接/同一笔事务,一起提交或一起回滚
    c.execute("INSERT INTO governance(atom_slug,kind,value,attrs,updated_at) VALUES(?,?,?,?,?)",
              (slug,"attempt","pass" if ok else "fail",
               json.dumps({"ts":now,"code":(code or "")[:4000]},ensure_ascii=False),now))
    c.commit(); c.close()
    print(f"{'✅ 过了' if ok else '❌ 没过'} — {slug}(第 {new_count} 次尝试,已写回 DB)")
    if not ok: print("  再试。写完再 ml.check;卡住把你写的贴给我,我只指错行。")
    return ok

def trace(slug):
    """LIVE telemetry, the good way. Registers an IPython hook so EVERY cell you run in this notebook
    logs {your source, wall-ms, ok/err, timestamp} to governance (kind='exec') — automatically, no
    per-cell wrapping. Call once from the setup cell: ml.trace('slug'). A future agent reconstructs
    your whole session: what you typed per cell, how long each took, which errored, your pace. Best-
    effort: telemetry must NEVER break your lesson."""
    try:
        from IPython import get_ipython
        ip=get_ipython()
    except Exception:
        ip=None
    if ip is None:
        print("(not in IPython — telemetry off)"); return
    ip._ml_slug=slug
    for ev,fn in getattr(ip,"_ml_hooks",[]):     # drop old hooks so a reload swaps in fresh code (no kernel restart)
        try: ip.events.unregister(ev,fn)
        except Exception: pass
    import time
    st={}
    def _pre(info):
        st["t0"]=time.time(); st["src"]=getattr(info,"raw_cell","") or ""
    def _post(result=None):
        try:
            dt=int((time.time()-st.get("t0",time.time()))*1000)
            e=getattr(result,"error_in_exec",None) or getattr(result,"error_before_exec",None)
            err=type(e).__name__ if e is not None else None
            _log(getattr(ip,"_ml_slug","?"),"exec","err" if err else "ok",
                 json.dumps({"ms":dt,"err":err,"src":st.get("src","")[:4000],"ts":_now()},ensure_ascii=False))
        except Exception:
            pass
    ip.events.register("pre_run_cell",_pre)
    ip.events.register("post_run_cell",_post)
    ip._ml_hooks=[("pre_run_cell",_pre),("post_run_cell",_post)]; ip._ml_traced=True
    print(f"📡 live telemetry ON for {slug} (non-blocking) — recorded off your cell's critical path.")

def grade(slug, n):
    """HIDDEN check — never shows the answer. Pulls cell n's assertions from the DB and runs them against
    YOUR notebook variables. On PASS: the cell's reveal prints (post-hoc, you already solved it). On FAIL:
    just 'not yet' — no assert message, no answer. Stuck? paste your code and I point to the wrong line, I
    never hand you the solution. Also logs per-cell telemetry. Rendered as: ml.grade('slug', n)."""
    try:
        from IPython import get_ipython
        ns=get_ipython().user_ns
    except Exception:
        ns=globals()
    L=_lesson(slug)
    if not L:
        print("(no lesson for",slug,")"); return
    try:
        check=L[n].get("check","")
    except Exception:
        print("(no check at cell",n,")"); return
    now=_now(); ok=True; ename=None
    try:
        exec(check, dict(ns))              # dict(ns): reads your vars, but its writes can't pollute your namespace
    except AssertionError:
        ok=False; ename="AssertionError"
        print(f"❌ not yet — cell {n}. Reason it through; or paste your code and I'll point to the wrong line (no answers).")
    except Exception as e:
        ok=False; ename=type(e).__name__
        print(f"⚠ cell {n} errored: {ename}. Fix the error shown above your code, then re-run.")
    if ok:
        print(f"✅ cell {n}")
    _log(slug,"cell","pass" if ok else "fail",json.dumps({"cell":n,"ts":now,"err":ename},ensure_ascii=False))
    # no return value -> no distracting `Out[..]: True/False` echo in the notebook

def step(slug, n, fn):
    """Per-CELL telemetry (live). Runs one task cell's checks, logs pass/fail + timestamp to
    governance (kind='cell', attrs.cell=n), then re-raises on failure so the learner still sees the
    error. This is how a future agent reconstructs the learner's PACE (gaps between consecutive cell
    timestamps) and WHERE they struggled (a logged 'fail' before a 'pass' on the same cell n). The
    final ml.check cell still logs the lesson-level pass; intermediate assert-cells were invisible
    until this. Telemetry must NEVER break the lesson, so the DB write is best-effort."""
    now=_now(); ok=True; ename=None
    try:
        fn()
    except Exception as e:
        ok=False; ename=type(e).__name__
        raise
    finally:
        try:
            c=_c()
            c.execute("INSERT INTO governance(atom_slug,kind,value,attrs,updated_at) VALUES(?,?,?,?,?)",
                      (slug,"cell","pass" if ok else "fail",
                       json.dumps({"cell":n,"ts":now,"err":ename},ensure_ascii=False),now))
            c.commit(); c.close()
        except Exception:
            pass
    return ok

def attempts(slug):
    c=_c()
    # governance.id 这一列从来没被写入过(check() 的 INSERT 不传 id,列声明也不是
    # INTEGER PRIMARY KEY,所以不是 rowid 别名)—— 每行 id 都是 NULL,ORDER BY id 等于没排序,
    # 实测顺序不可靠。改用 updated_at(真实时间戳)+ rowid(插入顺序,同秒打平用)。
    rows=c.execute("SELECT value,attrs,updated_at FROM governance WHERE atom_slug=? AND kind='attempt' ORDER BY updated_at, rowid",(slug,)).fetchall()
    c.close()
    for a in rows:
        print(f"  {a['updated_at']}  {'✅' if a['value']=='pass' else '❌'}")
