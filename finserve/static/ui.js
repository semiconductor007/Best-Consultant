"use strict";
const el=id=>document.getElementById(id);
let state, sending=false, retry=null;
const ns="http://www.w3.org/2000/svg";

const symbols={
  school:"M2 9 12 4 22 9 12 14Z M6 11v6q6 4 12 0v-6M22 9v7",
  help:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4.5 2.6Q12 12.3 12 14m0 3v.2",
  plus:"M5 12h14M12 5v14",
  close:"m6 6 12 12M18 6 6 18",
  next:"m9 5 7 7-7 7",
  receipt:"M5 3h14v18l-3.5-2-3.5 2-3.5-2L5 21ZM8.5 8h7m-7 4H14",
  file:"M14 3H5v18h14V8Zm0 0v5h5M9 12h6m-6 4h4",
  bank:"M2 9 12 3 22 9ZM5 12v6m5-6v6m4-6v6m5-6v6M2 21h20",
  phone:"M7 2h10q2 0 2 2v16q0 2-2 2H7q-2 0-2-2V4q0-2 2-2Zm3 3h4m-3 14h2",
  send:"M21 3 3 10.5l7.5 3L14 21Zm0 0L10.5 13.5",
  wallet:"M19 8V5q0-2-2-1L5 6Q3 6.4 3 9v9q0 2 2 2h14q2 0 2-2V10q0-2-2-2H4m17 4h-5a2 2 0 0 0 0 4h5",
  crown:"m3 7 5 4 4-7 4 7 5-4-2 10H5ZM6 20h12",
  reverse:"M4 10a8.5 8.5 0 1 1 1.2 7.2M4 4.5V10h5.5M12 8v5l3 1.5",
  headset:"M3 14v-3a9 9 0 0 1 18 0v4q0 6-6 6h-3M3 12h4v6H5q-2 0-2-2ZM21 12h-4v6h2q2 0 2-2Z",
  shield:"M12 2q6 3.5 9 3.5V11q0 7-9 11-9-4-9-11V5.5Q6 5.5 12 2Zm-4 9 3 3 5-5",
  calendar:"M4 7q0-2 2-2h12q2 0 2 2v11q0 2-2 2H6q-2 0-2-2ZM8 3v3m8-3v3M4 10h16",
  spark:"M12 3l2.2 6.2L20.5 11l-6.3 1.8L12 19l-2.2-6.2L3.5 11l6.3-1.8Z",
  copy:"M9 9h10v11H9ZM5 15H4q-1 0-1-1V4q0-1 1-1h10q1 0 1 1v1",
  check:"m5 12.5 4.5 4.5L19 7.5"
};

function element(tag,text,cls){
  const e=document.createElement(tag);
  if(text!==undefined)e.textContent=text;
  if(cls)e.className=cls;
  return e;
}
function svgNode(tag,attrs){
  const node=document.createElementNS(ns,tag);
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
  return node;
}
function icon(name,slot=element("i")){
  const svg=svgNode("svg",{viewBox:"0 0 24 24",fill:"none",stroke:"currentColor","stroke-width":1.75,"stroke-linecap":"round","stroke-linejoin":"round","aria-hidden":true});
  svg.append(svgNode("path",{d:symbols[name]}));
  slot.append(svg);
  return slot;
}
document.querySelectorAll("[data-i]").forEach(i=>icon(i.dataset.i,i));

// Guilloché fine wave filigree on the signature private-banking account card.
for(let n=0;n<38;n++){
  const d="M"+(30+n*5.2)+" 178 C240 "+(132+n*2.8)+" 286 "+(164-n*4.1)+" 438 "+(86-n*2.9);
  const gold=n%9===0;
  el("waves").append(svgNode("path",{
    d,
    stroke:gold?"#e8c77f":"#ffffff",
    opacity:gold?.22:.065+n*.0024,
    "stroke-width":gold?.95:.75,
    fill:"none"
  }));
}

function action(text,cls,onclick){
  const b=element("button",text,cls);
  b.type="button";
  b.onclick=onclick;
  return b;
}

function updateCharCount(){
  const draft=el("draft");
  const counter=el("char-count");
  if(!draft||!counter)return;
  const len=draft.value.length;
  counter.textContent=len+" / "+draft.maxLength;
  counter.classList.toggle("warn",len>=1000);
}

function makeRequestId(){
  if(globalThis.crypto && typeof crypto.randomUUID==="function")return crypto.randomUUID();
  return Date.now().toString(36)+"-"+Math.random().toString(36).slice(2,10);
}

function bubble(who,text,mine,turnNum){
  const outer=element("div",undefined,mine?"msg mine":"msg");
  outer.setAttribute("aria-label",who);
  if(!mine){
    const avatar=element("span",undefined,"avatar");
    const bot=svgNode("svg",{"aria-hidden":true});
    bot.append(svgNode("use",{href:"#bot"}));
    avatar.append(bot);
    outer.append(avatar);
  }
  const body=element("div",undefined,"content");
  if(!mine && turnNum!=null){
    const head=element("div",undefined,"msg-head");
    head.append(element("span","小澜","msg-name"),element("span","第 "+turnNum+" 轮","turn-tag"),copyButton(text));
    body.append(head);
  }
  body.append(element("p",text,"bubble"));
  outer.append(body);
  return outer;
}

function thinkingBubble(){
  const outer=element("div",undefined,"msg thinking");
  outer.setAttribute("aria-label","小澜正在思考");
  const avatar=element("span",undefined,"avatar");
  const bot=svgNode("svg",{"aria-hidden":true});
  bot.append(svgNode("use",{href:"#bot"}));
  avatar.append(bot);
  const body=element("div",undefined,"content");
  const p=element("div",undefined,"bubble");
  const dots=element("span",undefined,"dots");
  dots.append(element("span"),element("span"),element("span"));
  p.append(dots,element("span","小澜正在分析问题并核对账户记录…"));
  body.append(p);
  outer.append(avatar,body);
  return outer;
}

function copyButton(text){
  const btn=element("button",undefined,"copy-btn");
  btn.type="button";
  btn.setAttribute("aria-label","复制回复内容");
  const ic=icon("copy");
  const label=element("span","复制");
  btn.append(ic,label);
  btn.onclick=async()=>{
    try{
      await navigator.clipboard.writeText(text);
      btn.classList.add("copied");
      ic.replaceChildren();
      icon("check",ic);
      label.textContent="已复制";
      setTimeout(()=>{
        btn.classList.remove("copied");
        ic.replaceChildren();
        icon("copy",ic);
        label.textContent="复制";
      },1600);
    }catch{}
  };
  return btn;
}

async function api(url, options){
  const response=await fetch(url,options);
  const data=await response.json();
  if(!response.ok) throw new Error(data.error || "请求失败");
  return data;
}

function diagChip(text,cls){
  return element("span",text,"diag-chip "+cls);
}

function metaLine(turn){
  const box=element("div",undefined,"meta");
  if(turn.strategy)box.append(diagChip(turn.strategy,"diag-strategy"));
  if(turn.generation){
    if(turn.generation.used_model)box.append(diagChip("模型生成","diag-model"));
    else if(turn.generation.fallback)box.append(diagChip("护栏回退","diag-fallback"));
    else box.append(diagChip("受保护业务","diag-guard"));
    if(turn.generation.planner && turn.generation.planner.v8_mode)
      box.append(diagChip("融合: "+turn.generation.planner.v8_mode,"diag-fusion"));
    if(turn.generation.kb_ids && turn.generation.kb_ids.length)
      box.append(diagChip("依据 "+turn.generation.kb_ids.join(", "),"diag-kb"));
  }else if(turn.event){
    box.append(diagChip(turn.event,"diag-guard"));
  }
  if(typeof turn.latency_s==="number")
    box.append(element("span",turn.latency_s.toFixed(2)+"s","diag-time"));
  return box.childElementCount?box:null;
}

function money(t){return (t.cents/100).toFixed(2)}

function row(title,detail,right,type,open,tag,tagClass){
  const node=open?action("","row",open):element("div",undefined,"row");
  const tile=element("span",undefined,"tile "+type);
  tile.append(icon(({trade:"crown",reversed:"reverse",ticket:"file",handoff:"headset"})[type]));
  const label=element("div",undefined,"row-main");
  const heading=element("strong",title);
  if(tag)heading.append(element("span",tag,"trade-tag "+(tagClass||"tag-ticket")));
  const sub=element("small");
  if(typeof detail==="string")sub.textContent=detail;
  else sub.append(...detail);
  label.append(heading,sub);
  const rightCls=type==="trade"?"amount":type==="reversed"?"amount reversed-amt":type==="handoff"?"pill handoff-pill":"pill";
  node.append(tile,label,element("span",right,rightCls));
  if(open){
    const chev=icon("next");
    chev.className="chev";
    node.append(chev);
  }
  return node;
}

function empty(text,name){
  const p=element("p",undefined,"muted");
  p.append(icon(name),element("span",text));
  return p;
}

function modal(title,...nodes){
  el("detail-title").textContent=title;
  el("info").replaceChildren(...nodes);
  if(!el("detail").open)el("detail").showModal();
  else el("dismiss").focus({preventScroll:true});
  el("detail").scrollTop=0;
}

function pair(k,v){
  const p=element("div",undefined,"pair");
  p.append(element("span",k),element("b",v));
  return p;
}

function detailLink(label,value,open){
  const link=action("","pair detail-link",open);
  link.append(element("span",label),element("b",value),icon("next"));
  link.setAttribute("aria-haspopup","dialog");
  return link;
}

// Only receipts that explicitly refer to this ticket belong in its history.
function ticketRecords(t){
  const list=element("ol",undefined,"activity");
  const belongs=r=>r?.id===t.id && r.trade===t.trade;
  function item(turn,title,description){
    const entry=element("li");
    const head=element("strong",title);
    if(turn.turn!=null)head.append(element("span","第 "+turn.turn+" 轮"));
    entry.append(head,element("p",description));
    list.append(entry);
  }
  state.history.forEach((turn,index)=>{
    const r=turn.receipt;
    if(turn.event==="created" && belongs(r)){
      const prior=state.history[index-1];
      if(prior?.event==="await_confirmation" && prior.receipt?.transaction===t.trade)
        item(prior,"申请核查",prior.user);
      item(turn,"工单创建",turn.reply);
    }else if(turn.event==="existing_ticket" && belongs(r)){
      item(turn,"已有工单",turn.reply);
    }else if(turn.event==="lookup_tickets"){
      const record=r?.tickets?.find(belongs);
      if(record)item(turn,"查询进度","查询时状态为"+record.status+"。");
    }
  });
  return list.childElementCount?list:empty("当前会话暂无相关回执","file");
}

function ticketTitle(t,trade){
  return trade?trade.label+" · "+trade.id:"交易 "+t.trade;
}
function ticketNumber(t){
  const line=element("small","工单号 ","ticket-number");
  line.append(element("span",t.id));
  return line;
}
function ticketRow(t){
  const trade=state.transactions.find(x=>x.id===t.trade);
  const subtitle=trade?trade.at+" · ¥"+money(trade):"暂无交易明细";
  const button=row(ticketTitle(t,trade),subtitle,t.status,"ticket",()=>showTicket(t));
  button.querySelector(".row-main").append(ticketNumber(t));
  button.setAttribute("aria-haspopup","dialog");
  return button;
}

function showTicket(t){
  const trade=state.transactions.find(x=>x.id===t.trade);
  const card=element("div",undefined,"ticket-card");
  const tile=element("span",undefined,"tile ticket");
  tile.append(icon("file"));
  const title=element("div");
  title.append(element("strong",ticketTitle(t,trade)),ticketNumber(t));
  card.append(tile,title,element("span",t.status,"pill"));
  const rows=[card];
  if(trade){
    rows.push(
      pair("交易金额","¥ "+money(trade)),
      pair("交易时间",trade.at),
      detailLink("关联交易","查看交易明细",()=>showTrade(trade))
    );
  }else{
    rows.push(pair("关联交易",t.trade));
  }
  rows.push(element("h3","办理记录"),ticketRecords(t));
  if(t.status==="已受理")rows.push(element("p","已收到核查申请，暂未返回核查结论。","ticket-note"));
  modal("工单详情",...rows);
}

// This view only reads the account list. It never submits a trade or changes the conversation.
function showTrade(t){
  const rows=[
    element("p","¥ "+money(t),"price"),
    pair("交易名称",t.label),
    pair("交易编号",t.id),
    pair("交易时间",t.at)
  ];
  const ticket=state.tickets.find(x=>x.trade===t.id);
  if(ticket)rows.push(detailLink("核查工单",ticket.status+" · 查看详情",()=>showTicket(ticket)));
  else if(t.eligible===0 || t.eligible===false)rows.push(pair("核查工单","不支持申请"));
  else rows.push(pair("核查资格","可申请核查（需二次确认）"));
  rows.push(element("p","教学演示环境 · 此明细来自当前虚拟账户。","hint"));
  const draft=el("draft");
  const ask=action("将交易编号填入对话","primary",()=>{
    el("detail").close();
    closeAccount();
    draft.value=draft.value.trim()?draft.value+" "+t.id:"帮我查一下交易 "+t.id+" 的明细";
    updateCharCount();
    draft.focus();
  });
  ask.disabled=sending || draft.value.length+1+t.id.length>draft.maxLength;
  modal("交易明细",...rows,ask);
}

function showHandoff(h){
  const rows=[];
  if(h.turn!=null)rows.push(pair("触发轮次","第 "+h.turn+" 轮"));
  if(h.receipt && typeof h.receipt==="object"){
    for(const [k,v] of Object.entries(h.receipt)){
      if(v==null || v==="")continue;
      const text=Array.isArray(v)?v.join("、"):typeof v==="object"?JSON.stringify(v):String(v);
      rows.push(pair(k,text));
    }
  }
  if(h.user)rows.push(element("h3","用户原话"),element("p",h.user));
  if(h.reply)rows.push(element("h3","交接说明"),element("p",h.reply,"ticket-note"));
  modal("人工交接记录",...rows);
}

function openHelp(){
  const model=element("small",state?.runtime?.badge||state?.model||"正在连接");
  model.id="model";
  modal("服务说明",
    element("h3","教学演示环境"),
    element("p","澜屿银行为虚构品牌，账户和交易均为教学数据。请勿输入真实账号、密码或验证码。"),
    element("h3","如何核对交易？"),
    element("p","点开账户中的交易记录即可查看明细。咨询时可带上交易编号，办理核查前请核对金额和编号。新会话将切换至独立的演示账户。"),
    element("h3","智能客服"),
    element("p","咨询回复可能有误，请以账户记录与实际工单状态为准。开启「策略与依据」可以查看每轮的策略规划、生成方式与知识库依据。"),
    element("h3","运行信息"),
    model
  );
}
el("help").onclick=openHelp;
el("engine-pill").onclick=openHelp;
el("dismiss").onclick=()=>el("detail").close();
el("detail").onclick=e=>{
  if(e.target!==el("detail"))return;
  const r=e.target.getBoundingClientRect();
  if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();
};

function closeAccount(){
  el("account").classList.remove("open");
  el("shade").hidden=true;
  document.querySelector(".chat").inert=false;
  document.querySelector(".mast").inert=false;
  el("show-account").setAttribute("aria-expanded","false");
}
el("show-account").onclick=()=>{
  el("account").classList.add("open");
  el("shade").hidden=false;
  el("show-account").setAttribute("aria-expanded","true");
  document.querySelector(".chat").inert=true;
  document.querySelector(".mast").inert=true;
  el("hide-account").focus();
};
el("hide-account").onclick=el("shade").onclick=()=>{closeAccount();el("show-account").focus()};
document.addEventListener("keydown",e=>{
  if(e.key==="Escape"&&!el("detail").open&&!el("shade").hidden)el("hide-account").click();
});
matchMedia("(max-width: 940px)").addEventListener("change",closeAccount);

const welcomeCards=[
  {
    tag:"账单明细核查",
    title:"帮我查一下昨天的会员扣费明细",
    desc:"核对会员扣费时间、金额与核查资格",
    prompt:"帮我查一下昨天的会员扣费明细",
    icon:"receipt",
    cls:""
  },
  {
    tag:"工单进度追踪",
    title:"我想查询已提交的核查工单进度",
    desc:"查看当前虚拟账户已受理核查工单与状态",
    prompt:"我想查询已提交的核查工单进度",
    icon:"file",
    cls:"ic-ticket"
  },
  {
    tag:"金融政策咨询",
    title:"提前还房贷需要注意什么？",
    desc:"了解房贷提前还款违约金规则与办理要点",
    prompt:"提前还房贷需要注意什么？",
    icon:"bank",
    cls:"ic-loan"
  },
  {
    tag:"故障排障与人工交接",
    title:"App 还款页闪退怎么办？",
    desc:"体验多轮安抚排障与异常问题转人工交接",
    prompt:"App 重装三次还是点开还款页就闪退，急死我了！",
    icon:"phone",
    cls:"ic-tech"
  }
];

function welcome(){
  const w=element("div",undefined,"welcome");
  const badge=element("span",undefined,"welcome-badge");
  badge.append(icon("spark"),element("span","全天候智能金融服务台"));
  w.append(
    badge,
    element("h2","您好，我是小澜"),
    element("p","我可以帮您核对账单明细、跟进核查工单，也可以解答房贷、账户与金融服务问题。")
  );

  const pillars=element("div",undefined,"welcome-pillars");
  for(const [icName,text] of [
    ["receipt","实时核对虚拟账单"],
    ["shield","敏感办理二次确认"],
    ["spark","双模型策略与依据可查"]
  ]){
    const p=element("span",undefined,"pillar");
    p.append(icon(icName),element("span",text));
    pillars.append(p);
  }
  w.append(pillars);

  const grid=element("div",undefined,"welcome-grid");
  for(const item of welcomeCards){
    const btn=action("","suggest",()=>send(item.prompt));
    const icWrap=element("span",undefined,"suggest-ic "+item.cls);
    icWrap.append(icon(item.icon));
    const body=element("span",undefined,"suggest-body");
    body.append(
      element("span",item.tag,"suggest-tag"),
      element("span",item.title,"suggest-title"),
      element("span",item.desc,"suggest-desc")
    );
    const arrow=icon("next");
    arrow.className="suggest-arrow";
    btn.append(icWrap,body,arrow);
    grid.append(btn);
  }
  w.append(grid);
  return w;
}

function updateEnginePill(data){
  const pill=el("engine-pill");
  if(!pill)return;
  const badge=data.runtime?.badge||"";
  const limited=data.runtime?.degraded || data.model==="rules";
  if(!badge || limited){
    pill.hidden=true;
    return;
  }
  let text="智能策略引擎";
  if(badge.includes("Qwen3-14B") && badge.includes("bert"))text="Qwen3-14B · RT-BERT";
  else if(badge.includes("Qwen"))text="Qwen3-14B";
  pill.replaceChildren(icon("spark"),element("span",text));
  pill.hidden=false;
}

function display(data,preserveScroll=false){
  state=data;
  const limited=data.runtime?.degraded || data.model==="rules";
  el("online").classList.toggle("waiting",!!limited);
  el("online").textContent=limited?"受限模式":"在线";
  updateEnginePill(data);

  const messages=el("messages");
  const prevTop=messages.scrollTop;
  const hasHistory=Boolean(data.history && data.history.length);
  el("chat-panel").classList.toggle("is-empty",!hasHistory);
  messages.replaceChildren();

  if(!hasHistory){
    messages.append(welcome());
  }else{
    for(const turn of data.history){
      const userMsg=bubble("你",turn.user,true);
      const bot=bubble("小澜",turn.reply,false,turn.turn);
      const receipts=turn.event==="lookup_tickets" ? turn.receipt?.tickets :
        ["created","existing_ticket"].includes(turn.event) ? [turn.receipt] : [];
      const actions=element("div",undefined,"msg-actions");
      for(const receipt of receipts||[]){
        const ticket=data.tickets.find(t=>t.id===receipt?.id&&t.trade===receipt.trade);
        if(!ticket)continue;
        const link=action("查看 "+ticket.trade+" 的核查工单","ticket-link",()=>showTicket(ticket));
        link.append(icon("next"));
        link.setAttribute("aria-haspopup","dialog");
        actions.append(link);
      }
      if(actions.childElementCount)bot.lastChild.append(actions);
      if(el("diag").checked){
        const meta=metaLine(turn);
        if(meta)bot.lastChild.append(meta);
      }
      messages.append(userMsg,bot);
    }
  }
  messages.scrollTop=preserveScroll?prevTop:messages.scrollHeight;

  const handoffs=data.history.filter(t=>t.event==="handoff"&&t.receipt);
  el("nt").textContent=data.transactions.length;
  el("nk").textContent=data.tickets.length;
  el("nh").textContent=handoffs.length;
  el("tickets-sub").textContent=data.tickets.length?data.tickets.length+" 笔":"";
  el("handoffs-sub").textContent=handoffs.length?handoffs.length+" 次":"";

  el("trades").replaceChildren(...(data.transactions.length?data.transactions.map(t=>{
    const ineligible=t.eligible===0||t.eligible===false;
    const hasTicket=data.tickets.some(ticket=>ticket.trade===t.id);
    const tag=hasTicket?"已建单":ineligible?"已撤销":"可核查";
    const tagCls=hasTicket?"tag-ticket":ineligible?"tag-ineligible":"tag-eligible";
    const detailNodes=[element("span",t.id,"trade-id-code"),document.createTextNode(" · "+t.at)];
    return row(t.label,detailNodes,"¥ "+money(t),ineligible?"reversed":"trade",()=>showTrade(t),tag,tagCls);
  }):[empty("暂无交易记录","receipt")]));

  el("tickets").replaceChildren(...(data.tickets.length?data.tickets.map(ticketRow):[empty("暂无核查工单","file")]));

  el("handoffs").replaceChildren(...(handoffs.length?handoffs.map(h=>{
    const btn=row(
      h.receipt["用户诉求"]||"人工交接",
      h.receipt["待办"]||"待人工跟进",
      "第 "+h.turn+" 轮",
      "handoff",
      ()=>showHandoff(h)
    );
    btn.setAttribute("aria-haspopup","dialog");
    return btn;
  }):[empty("暂无人工交接","headset")]));

  const flowGuide=el("flow-guide");
  if(flowGuide)flowGuide.hidden=(data.tickets.length>0 || handoffs.length>0);

  el("confirm").replaceChildren();
  if(data.pending){
    const info=element("div",undefined,"confirm-info");
    info.append(
      icon("shield"),
      element("strong","待确认核查 "+data.pending),
      element("span","请核对右侧交易金额与编号后决定是否提交")
    );
    const btns=element("div",undefined,"confirm-btns");
    const button=action("确认提交 "+data.pending,"primary",()=>send("确认提交 "+data.pending));
    const cancel=action("暂缓办理","secondary",()=>send("先别提交，暂缓办理"));
    btns.append(button,cancel);
    el("confirm").append(info,btns);
  }
}

function busy(on,note=""){
  sending=on;
  el("draft").readOnly=on;
  el("diag").disabled=on;
  document.querySelectorAll("#send,#new,#chips button,#confirm button,.suggest").forEach(b=>b.disabled=on);
  el("status").classList.toggle("busy",on);
  el("status").textContent=note;
}

async function send(text){
  if(sending||!state||!text.trim())return;
  const revision=state.revision;
  if(!retry||retry.revision!==revision||retry.text!==text)
    retry={text,revision,requestId:makeRequestId()};
  busy(true,"小澜正在处理…");
  const messages=el("messages");
  const wasEmpty=el("chat-panel").classList.contains("is-empty");
  if(wasEmpty){
    el("chat-panel").classList.remove("is-empty");
    messages.replaceChildren();
  }
  const outgoing=bubble("你",text,true);
  const pendingNode=thinkingBubble();
  messages.append(outgoing,pendingNode);
  messages.scrollTop=messages.scrollHeight;
  let error="";
  try{
    const data=await api("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(retry)});
    display(data.state);
    el("draft").value="";
    updateCharCount();
    retry=null;
  }catch(ex){
    error=ex.message;
    outgoing.remove();
    pendingNode.remove();
    try{display(await api("/api/state"));}catch{}
  }finally{
    busy(false,error);
    if(!el("detail").open&&el("shade").hidden&&matchMedia("(pointer:fine)").matches)el("draft").focus();
  }
}

el("form").onsubmit=event=>{event.preventDefault();send(el("draft").value.trim())};
el("draft").addEventListener("input",updateCharCount);
el("draft").onkeydown=e=>{
  if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){
    e.preventDefault();
    el("form").requestSubmit();
  }
};
el("new").onclick=async()=>{
  if(sending)return;
  busy(true,"正在新建会话…");
  try{
    display(await api("/api/new",{method:"POST"}));
    retry=null;
    el("draft").value="";
    updateCharCount();
    busy(false);
  }catch(e){
    busy(false,e.message);
  }
};
el("diag").onchange=()=>{if(state&&!sending)display(state,true)};
el("chips").onclick=e=>{const btn=e.target.closest(".chip");if(btn?.dataset.text)send(btn.dataset.text)};

updateCharCount();
busy(true,"正在连接…");
api("/api/state").then(data=>{display(data);busy(false)}).catch(()=>{
  el("online").textContent="连接失败";
  el("status").textContent="连接失败，请刷新重试";
  el("status").classList.remove("busy");
});
