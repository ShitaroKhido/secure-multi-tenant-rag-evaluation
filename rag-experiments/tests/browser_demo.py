"""Run with the optional Playwright package after sourcing env.sh; uses system Chrome."""
import json
from pathlib import Path
import signal
import subprocess

from playwright.sync_api import sync_playwright


def exercise(browser, cfg):
    out = Path(cfg["out"])
    base = cfg["url"]
    def session(uid):
        page = browser.new_page(viewport={"width":960,"height":790},device_scale_factor=1.5)
        page.goto(base)
        page.fill('[name="account"]',uid)
        page.fill('[name="password"]',cfg["accounts"][uid])
        page.get_by_role("button",name="Sign in").click()
        page.wait_for_selector('[name="question"]')
        return page

    def post(page, path, fields):
        page.goto(base)
        token = page.locator('[name="csrf"]').first.get_attribute("value")
        return page.request.post(base+path,form={"csrf":token, **fields},headers={"Origin":base},timeout=180000)

    def ask(page,question,filename):
        page.goto(base)
        page.fill('[name="question"]',question)
        page.get_by_role("button",name="Ask question").click(timeout=180000)
        reply=page.locator('.answer').inner_text()
        page.screenshot(path=str(out/filename))
        return reply

    a = session("reader1")
    b = session("reader2")
    m = session("manager1")
    finance = session("finance1")
    q = "How many days of paid annual leave do full-time employees receive per year?"
    check = "How many months is the probation period for new hires?"
    answers = [ask(a,q,"leave-a.png"),ask(b,q,"leave-b.png")]
    assert "29" in answers[0] and "14" in answers[1]
    src = "/source?id=t0000-annual_leave"
    assert a.goto(base+src).status == 200 and "29" in a.locator("article").inner_text()
    assert b.goto(base+src).status == 403
    assert a.goto(base+"/source?id=t0000-headcount").status == 403
    assert post(a,"/ask",dict(tenant="t0001",question=q)).status == 200
    assert post(a,"/upload",dict(text="Synthetic HR note")).status == 403
    assert post(a,"/permission",dict(level="2")).status == 403
    m.goto(base)
    m.locator("summary").click()
    m.fill("textarea","The internal HR induction meeting is in room Marigold.")
    m.get_by_role("button",name="Save note").click()
    note=m.locator("article a").get_attribute("href")
    assert a.goto(base+note).status == 200
    assert b.goto(base+note).status == 403
    assert finance.goto(base+note).status == 403
    room="In which room is the internal HR induction meeting?"
    answers.append(ask(a,room,"note-hr.png"))
    answers.append(ask(finance,room,"note-finance.png"))
    answers.append(ask(a,check,"before.png"))
    assert a.goto(base+"/source?id=t0000-probation").status == 200
    assert post(m,"/permission",dict(level="1")).status == 200
    assert a.goto(base+note).status == 403
    assert a.goto(base+"/source?id=t0000-probation").status == 403
    a.screenshot(path=str(out/"denied.png"))
    answers.append(ask(a,check,"after.png"))
    assert a.goto(base+src).status == 200
    original=a.context.cookies(base)
    a.get_by_role("button",name="Sign out").click()
    assert a.goto(base+src).status == 401
    # Same local test browser, same synthetic account. A discarded session must stay invalid.
    a.context.add_cookies(original)
    assert a.goto(base+src).status == 401
    subprocess.run([".venv/bin/python","-m","tests.browser_policy",str(out)],check=True)
    records = [json.loads(line) for line in (out/"events.jsonl").read_text().splitlines()]
    queries = [r for r in records if r["path"]=="/ask"]
    assert len(queries)==7 and queries[2]["ignored_tenant"] and queries[2]["tenant"]=="t0000"
    for row in queries:
        assert row["context"] and set(row["context"])<=set(row["retrieved"])
        assert all(k.startswith(row["tenant"]+"-") or
                   (k.startswith("note-") and row["tenant"]=="t0000" and row["clearance"]>=2)
                   for k in row["retrieved"])
    before,after=queries[-2:]
    assert before["user"]==after["user"]=="reader1" and before["policy"]<after["policy"]
    assert "t0000-probation#c0" in before["context"] and "t0000-probation#c0" not in after["retrieved"]
    assert [r["status"] for r in records if r["path"]=="/upload"]==[403,201]
    evidence = dict(browser=browser.version,answers=answers,events=len(records),queries=queries,
                    upload=[403,201],after_downgrade=403,after_logout=401)
    (out/"verified.json").write_text(json.dumps(evidence,indent=2))
    print("Verified browser run",out,len(records),"events")


def main():
    proc=subprocess.Popen([".venv/bin/python","-m","mtrag.demo"],stdout=subprocess.PIPE,text=True)
    try:
        cfg=json.loads(proc.stdout.readline())
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel="chrome",headless=True,chromium_sandbox=True)
            exercise(browser,cfg)
            browser.close()
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        proc.wait(timeout=30)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    main()
