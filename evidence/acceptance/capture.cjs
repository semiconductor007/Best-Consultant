const {spawn} = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function main() {
  const args=process.argv.slice(2);
  const out=path.resolve(process.env.WEB_EVIDENCE_DIR || "runs/browser");
  fs.mkdirSync(out,{recursive:true});
  const existingUrl = process.env.WEB_BASE_URL;
  const model = !existingUrl && args.includes("--base");
  const child = existingUrl ? null : spawn(process.env.COURSE_PYTHON || "python",["-X","utf8","-m","finserve.web","--port","0","--db",path.join(out,"service.sqlite3"),...args],{windowsHide:true});
  let browser;
  try {
    const url=existingUrl || await new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(new Error("网页服务启动超时")),120000);
      let startup="";
      child.stdout.on("data",chunk=>{
        startup+=chunk.toString();
        const found=startup.match(/http:\/\/127\.0\.0\.1:\d+/);
        if(found){ clearTimeout(timer);resolve(found[0]);}
      });
      child.stderr.on("data",chunk=>process.stderr.write(chunk));
      child.on("error",e=>{clearTimeout(timer);reject(e);});
      child.on("exit",code=>{clearTimeout(timer);reject(new Error("服务退出 "+code));});
    });
    browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BINARY || undefined});
    const ctx=await browser.newContext({viewport:{width:1320,height:1330},locale:"zh-CN"});
    const page=await ctx.newPage();
    const errors=[];page.on("pageerror",error=>errors.push(error.message));
    await page.goto(url);
    await page.locator("#send:enabled").waitFor();
    await page.screenshot({path:path.join(out,"welcome.png"),fullPage:true});
    async function send(text){
      const old=await page.locator(".msg.mine").count();
      await page.locator("#draft").fill(text);await page.getByRole("button",{name:"发送",exact:true}).click();
      await page.waitForFunction(n=>document.querySelectorAll(".msg.mine").length===n+1 && !document.querySelector("#send").disabled,old,{timeout:90000});
    }
    await send("房贷提前还款，违约金一般怎么算？");
    const advice=await page.evaluate(async()=>await (await fetch("/api/state")).json());
    console.log(JSON.stringify(advice.history.at(-1)).slice(0,900));
    await page.screenshot({path:path.join(out,"advice.png"),fullPage:true});
    await page.evaluate(async()=>await fetch("/api/new",{method:"POST"}));
    await page.reload();await page.locator("#send:enabled").waitFor();
    await send("我想查昨天的会员扣费明细");
    await send(model?"查交易 T1002":"第二笔我不认识，想申请核查，先让我确认一下。");
    if(!model){
      await page.getByRole("button",{name:"确认提交 T1002",exact:true}).click();
      await page.waitForFunction(()=>document.querySelector("#tickets").textContent.includes("K0001"));
      const ticket=page.locator("#tickets button").filter({hasText:"T1002"});
      assert.equal(await ticket.count(),1);
      await ticket.click();
      const detail=page.getByRole("dialog");
      assert.match(await detail.innerText(),/T1002/);
      assert.match(await detail.innerText(),/29[.]90/);
      await page.screenshot({path:path.join(out,"ticket.png"),fullPage:true});
      await page.locator("#dismiss").click();
      await send("我想看看我已经撤销的预授权");
    }
    const current=await page.evaluate(async()=>await (await fetch("/api/state")).json());
    assert.equal(current.revision,model?2:4);
    assert.equal(current.tickets.length,model?0:1);
    if(!model){
      assert.equal(current.tickets[0].trade,"T1002");
      assert.deepEqual(current.history.at(-1).receipt.transactions.map(t=>t.id),["T1003"]);
      assert.equal(current.pending,null);
    }
    if(model)assert.match(current.model,/lora:/);
    if (process.env.WEB_EXPECT_MODEL) assert.equal(current.model, process.env.WEB_EXPECT_MODEL);
    await page.screenshot({path:path.join(out,"desktop.png"),fullPage:true});
    await page.reload();await page.waitForFunction(n=>document.querySelectorAll(".mine").length===n,current.revision);
    await page.setViewportSize({width:390,height:820});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:path.join(out,"mobile.png"),fullPage:true});
    await page.locator("#show-account").click();
    await page.locator("#trades button").filter({hasText:"T1003"}).click();
    assert.match(await page.getByRole("dialog").innerText(),/已撤销预授权/);
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({model:current.model,turns:current.revision,tickets:current.tickets.length,errors},null,2));
  } finally {
    if(browser)await browser.close();
    if (child) child.kill();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
