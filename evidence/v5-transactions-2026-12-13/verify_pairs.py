from pathlib import Path
import json,sqlite3
root=Path(".")
out={}
for directory in ("web_off","web_rules","web_semantic","refinement/web_rules","refinement/paired/web_rules","refinement/paired/web_semantic"):
    p=root/directory
    db=sqlite3.connect("file:"+str(p/"service.sqlite3")+"?mode=ro",uri=True)
    expected={}
    for f in sorted(p.glob("*.json")):
        for row in json.loads(f.read_bytes())["cases"]:
            key=tuple(t["user"] for t in row["turns"])
            assert key not in expected
            expected[key]=row
    assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
    assert db.execute("PRAGMA foreign_key_check").fetchall()==[]
    sessions=db.execute("SELECT id,revision,pending,selected FROM sessions").fetchall()
    turns=tickets=handoffs=0
    for sid,n,pend,selection in sessions:
        def stmt(query):return db.execute(query,(sid,)).fetchall()
        history=stmt("SELECT user_text,result FROM turns WHERE session=? ORDER BY n")
        r=expected.pop(tuple(t[0] for t in history))
        assert n==len(history)==r["retries"]
        assert [json.loads(t[1]) for t in history]==r["turns"]
        assert (pend,selection)==(r["pending"],r["selected"])
        assert stmt("SELECT id,at,label,cents,eligible FROM trades WHERE session=? ORDER BY id")==[
            ("T1001","11-30 09:10","会员月费",2990,1),("T1002","11-30 09:12","会员月费",2990,1),
            ("T1003","11-28 15:40","已撤销预授权",990,0)]
        rows=stmt("SELECT id,trade,status FROM tickets WHERE session=? ORDER BY id")
        assert rows==[(x["id"],x["trade"],x["status"]) for x in r["tickets"]]
        assert rows==[(t["receipt"]["id"],t["receipt"]["trade"],t["receipt"]["status"]) for t in r["turns"] if t["event"]=="created"]
        hs=stmt("SELECT n,summary FROM handoffs WHERE session=? ORDER BY n")
        assert [x[0] for x in hs]==[x["n"] for x in r["handoffs"]]
        for i,record in hs:
            turn=r["turns"][i-1]
            assert turn["event"]=="handoff" and json.loads(record)==turn["receipt"]
            assert turn["receipt"]["authorization"]["user_turn"]==i
        turns+=n;tickets+=len(rows);handoffs+=len(hs)
    db.close()
    assert not expected
    out[directory]=dict(sessions=len(sessions),turns=turns,retries=turns,tickets=tickets,handoffs=handoffs)
print(json.dumps(out,indent=2))
