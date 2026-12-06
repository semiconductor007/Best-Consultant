"use strict";
const el = id => document.getElementById(id);
let state, sending=false, retry=null;
function element(tag,text,className) {
  const node=document.createElement(tag);
  if(text!==undefined)node.textContent=text;
  if(className)node.className=className;
  return node;
}
async function api(url, options) {
  const response=await fetch(url,options);
  const data=await response.json();
  if(!response.ok) throw new Error(data.error || "请求失败");
  return data;
}
function bubble(who,text,mine) {
  const outer=element("div",undefined,mine?"msg mine":"msg");
  outer.append(element("span",who,"who"),element("p",text,"bubble"));return outer;
}
function row(title,detail,right) {
  const node=element("div",undefined,"row"),left=element("div");
  left.append(element("strong",title),element("small",detail));
  node.append(left,element("span",right,"amount"));return node;
}
function display(data) {
  state=data;
  el("model").textContent=data.model==="rules"?"规则联调模式":data.model;
  const messages=el("messages");messages.replaceChildren();
  if(!data.history.length)messages.append(element("p","可以在这里查询扣费、了解核查流程或跟进已有工单。","welcome"));
  for(const turn of data.history)messages.append(bubble("你",turn.user,true),bubble("客服",turn.reply,false));
  messages.scrollTop=messages.scrollHeight;
  el("trades").replaceChildren(...data.transactions.map(t=>row(t.label,t.id+" · "+t.at,(t.cents/100).toFixed(2)+" 元")));
  el("tickets").replaceChildren(...(data.tickets.length?data.tickets.map(t=>row(t.id,t.trade,t.status)):[element("p","暂无核查工单","muted")]));
  el("confirm").replaceChildren();
  if(data.pending) {
    const button=element("button","确认提交 "+data.pending);
    button.onclick=()=>send("确认提交 "+data.pending);el("confirm").append(button);
  }
}
async function send(text) {
  if(sending||!state||!text.trim())return;
  sending=true;el("send").disabled=true;el("new").disabled=true;el("status").textContent="处理中…";
  const revision=state.revision;
  if(!retry||retry.revision!==revision||retry.text!==text)retry={text,revision,requestId:crypto.randomUUID()};
  try {
    const data=await api("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(retry)});
    display(data.state);el("draft").value="";el("status").textContent="";retry=null;
  } catch(error) {
    el("status").textContent=error.message;
    try {display(await api("/api/state"));} catch {}
  } finally {sending=false;el("send").disabled=false;el("new").disabled=false;el("draft").focus();}
}
el("form").onsubmit=event=>{event.preventDefault();send(el("draft").value.trim());};
el("draft").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();el("form").requestSubmit();}};
el("new").onclick=async()=>{try {display(await api("/api/new",{method:"POST"}));retry=null;el("draft").value="";el("status").textContent="";}catch(e){el("status").textContent=e.message;}};
api("/api/state").then(display).catch(e=>el("status").textContent=e.message);
