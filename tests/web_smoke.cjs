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
    const ctx=await browser.newContext({viewport:{width:1180,height:860},locale:"zh-CN"});
    const page=await ctx.newPage();
    const errors=[];page.on("pageerror",error=>errors.push(error.message));
    await page.goto(url);
    await page.waitForFunction(()=>!document.querySelector("#model").textContent.includes("正在连接"));
    async function send(text){
      const old=await page.locator(".msg.mine").count();
      await page.locator("#draft").fill(text);await page.getByRole("button",{name:"发送",exact:true}).click();
      await page.waitForFunction(n=>document.querySelectorAll(".msg.mine").length===n+1,old,{timeout:90000});
    }
    await send("我想查昨天的扣款明细");
    await send(model?"查交易 T1002":"请为 T1002 提交核查");
    if(!model){
      await page.getByRole("button",{name:"确认提交 T1002",exact:true}).click();
      await page.waitForFunction(()=>document.querySelector("#tickets").textContent.includes("K0001"));
      await send("帮我查一下工单进度");
    }
    const current=await page.evaluate(async()=>await (await fetch("/api/state")).json());
    assert.equal(current.revision,model?2:4);
    assert.equal(current.tickets.length,model?0:1);
    if(model)assert.match(current.model,/lora:/);
    if (process.env.WEB_EXPECT_MODEL) assert.equal(current.model, process.env.WEB_EXPECT_MODEL);
    await page.screenshot({path:path.join(out,"desktop.png"),fullPage:true,
      style:".messages{height:auto;max-height:none;overflow:visible;}"});
    await page.reload();await page.waitForFunction(n=>document.querySelectorAll(".mine").length===n,current.revision);
    await page.setViewportSize({width:390,height:820});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:path.join(out,"mobile.png"),fullPage:true});
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({model:current.model,turns:current.revision,tickets:current.tickets.length,errors},null,2));
  } finally {
    if(browser)await browser.close();
    if (child) child.kill();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
