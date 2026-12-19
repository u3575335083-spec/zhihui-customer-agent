"use strict";
const byId = id => document.getElementById(id);
const chat = byId("chat"), input = byId("message"), reset = byId("reset");
const stages = ["意图识别", "任务规划", "规则校验", "工具路由", "业务执行", "生成回复"];
let sid = sessionStorage.getItem("zh-session") || crypto.randomUUID();
let busy = false, pending = null;
sessionStorage.setItem("zh-session", sid);

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

function trace(rows) {
  const list = byId("trace");
  list.classList.toggle("done", !!rows);
  list.replaceChildren();
  stages.forEach((stage, i) => {
    const item = el("li");
    item.append(el("span", String(i + 1)), el("b", stage), el("small", rows?.[i].detail || "—"));
    list.append(item);
  });
  byId("phase").textContent = rows ? "本轮完成" : "等待提问";
}

function bubble(text, mine = false, sources = []) {
  const row = el("div", "", mine ? "row me" : "row");
  const body = el("div", text, "bubble");
  if (!mine) row.append(el("span", "智汇", "avatar"));
  for (const src of sources) {
    body.append(el("span", "参考  ·  " + src.id + "  " + src.title, "source"));
  }
  row.append(body);
  chat.append(row);
  chat.scrollTop = chat.scrollHeight;
  return body;
}

function invalidate(reason) {
  if (!pending) return;
  clearInterval(pending.timer);
  pending.controls.replaceChildren(el("small", reason));
  pending = null;
}

function addPreview(body, res) {
  const controls = el("div", "", "actions");
  const yes = el("button", "确认模拟退款", "submit");
  const no = el("button", "取消");
  const timer = el("small");
  const details = {order_id: res.order_id, confirmation_token: res.confirmation_token};
  yes.onclick = () => request({...details, action: "confirm_refund"}, "确认模拟退款 " + res.order_id);
  no.onclick = () => request({...details, action: "cancel_refund"}, "取消预览 " + res.order_id);
  controls.append(yes, no, timer);
  body.append(controls);
  const tick = () => {
    const left = Math.ceil(res.expires_at - Date.now() / 1000);
    if (left <= 0) invalidate("预览已过期，请重新申请。");
    else timer.textContent = left + " 秒后失效";
  };
  pending = {controls, timer: setInterval(tick, 1000)};
  tick();
  chat.scrollTop = chat.scrollHeight;
}

async function request(payload, label) {
  if (busy) return;
  busy = true;
  invalidate("本次预览已关闭");
  byId("examples").hidden = true;
  bubble(label, true);
  reset.disabled = byId("send").disabled = true;
  byId("phase").textContent = "处理中";
  try {
    const reply = await fetch("/api/chat", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({session_id: sid, ...payload})
    });
    const data = await reply.json();
    if (!reply.ok) throw new Error(data.error || "请检查输入。");
    const body = bubble(data.message, false, data.sources);
    trace(data.trace);
    if (data.requires_confirmation) addPreview(body, data);
  } catch (err) {
    bubble("请求未完成，请检查本地服务。 " + err.message);
    trace();
  } finally {
    reset.disabled = byId("send").disabled = busy = false;
    input.focus({preventScroll: true});
  }
}

function ask(text) {
  if (text.trim()) request({message: text.trim()}, text.trim());
}
byId("form").onsubmit = event => {
  event.preventDefault();
  if (busy || !input.value.trim()) return;
  ask(input.value);
  input.value = "";
};
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("form").requestSubmit();
  }
});
document.querySelectorAll("[data-ask]").forEach(b => b.onclick = () => ask(b.dataset.ask));
reset.onclick = () => {
  invalidate("已关闭");
  sessionStorage.removeItem("zh-session");
  location.reload();
};
trace();
fetch("/api/orders").then(r => r.json()).then(({orders}) => {
  for (const [id, order] of Object.entries(orders)) {
    const button = el("button", "", "order");
    const label = el("span");
    label.append(el("b", order.product), el("small", id + "   ·   ¥" + order.price));
    button.append(label, el("em", order.state));
    button.onclick = () => ask(id);
    byId("orders").append(button);
  }
  fetch("/api/health").then(r => r.json()).then(info => {
    byId("health").textContent = info.planner ? info.mode + " · " + info.planner : "本地演示";
  }).catch(() => { byId("health").textContent = "已连接"; });
}).catch(() => {
  byId("health").textContent = "未连接";
  byId("health").className = "online error";
});
