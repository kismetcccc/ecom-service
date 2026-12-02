// CR-06/07/08：执行实际页面脚本，用隔离 DOM/网络替身验证异步行为。
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('app/server/static/index.html', 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

function page() {
  const nodes = new Map();
  const node = id => {
    if (!nodes.has(id)) nodes.set(id, {
      value: '', style: {}, lastElementChild: {}, classList: {add() {}},
      children: [], listeners: {},
      addEventListener(type, action) {this.listeners[type] = action;}, focus() {}, close() {},
      replaceChildren(...children) {this.children = children;},
      append(...children) {this.children.push(...children);},
      appendChild(child) {this.children.push(child); return child;},
      prepend(...children) {this.children.unshift(...children);},
      setAttribute() {}, showModal() {},
      remove() {}, scrollHeight: 10,
    });
    return nodes.get(id);
  };
  const storage = () => {
    const values = new Map();
    return {getItem: key => values.get(key) || null, setItem: (key, value) => values.set(key, value), removeItem: key => values.delete(key)};
  };
  const pending = [];
  const requests = [];
  const messages = [];
  const progress = [];
  const context = vm.createContext({
    Headers, AbortController, AbortSignal, ReadableStream, TextDecoder, console,
    localStorage: storage(), sessionStorage: storage(),
    setTimeout: () => 1, clearTimeout() {}, setInterval() {},
    document: {getElementById: node, createElement: () => node(Symbol()), querySelectorAll: () => [], querySelector: () => null},
    fetch: (url, options) => {
      if (url === '/health/ready') return Promise.resolve(new Response(JSON.stringify({active_sessions: 0, capabilities: {}})));
      requests.push(options);
      return new Promise(resolve => pending.push(resolve));
    },
    record: (role, text) => {
      messages.push({role, text});
      const bubble = {classList: {add() {}}, setAttribute() {}, set textContent(label) {progress.push(label);}};
      return {remove() {}, classList: {add() {}}, querySelector: () => bubble};
    },
  });
  vm.runInContext(script, context);
  const renderMessage = vm.runInContext('addMessage', context);
  vm.runInContext("addMessage = record; state.token = 'token-a';", context);
  return {context, pending, requests, messages, progress, node, renderMessage};
}

test('shipping excerpt review displays a policy-specific label only for verified facts', () => {
  const {renderMessage} = page();
  for (const [reason, status, label] of [
    ['VERIFIED_SHIPPING_POLICY', 'skipped', '已核对运费原文'],
    ['DETERMINISTIC_ORDER_READ', 'skipped', '仅展示查询记录，政策与诊断结论待核实'],
    ['REVIEW_TIMEOUT', 'unavailable', '质检超时：已展示查询记录，诊断结论待核实'],
  ]) {
    const article = renderMessage('assistant', '答复', {
      intent: 'policy_consult', confidence: 0.99, requires_human: false,
      quality_review: {mode: 'enforce', facts_only: true, status, reason_code: reason},
    });
    const body = article.children[1];
    assert.equal(body.children[1].children[0].textContent, '意图：政策咨询');
    assert.equal(body.children[2].textContent, label);
  }
});

function beginStream(p) {
  let stream;
  const response = new Response(new ReadableStream({start(controller) {stream = controller;}}), {
    headers: {'Content-Type': 'application/x-ndjson'},
  });
  p.pending.shift()(response);
  return stream;
}

test('chat streams progress before one final reply across split UTF-8 and JSON boundaries', async () => {
  const p = page();
  const done = vm.runInContext("sendMessage('question')", p.context);
  assert.equal(p.requests[0].headers.get('Accept'), 'application/x-ndjson');
  const stream = beginStream(p);
  const encode = line => new TextEncoder().encode(line);
  stream.enqueue(encode('{"type":"accepted","mode":"multi"}\n{"type":"status","stage":"review"}\n'));
  await new Promise(setImmediate);
  assert.deepEqual(p.progress, ['请求已接收', '正在核对答复']);
  const reply = encode('{"type":"final","data":{"result":{"reply":"已核对"}}}\n');
  for (const byte of reply) stream.enqueue(Uint8Array.of(byte));
  stream.close();
  await done;
  assert.equal(p.messages.filter(m => m.text === '已核对').length, 1);
});

test('missing final or in-band error restores draft without issuing a second POST', async () => {
  for (const end of ['', '{"private":"unfinished', '{"type":"error","detail":"审核暂不可用","status":502,"request_id":"req-3"}\n']) {
    const p = page();
    const done = vm.runInContext("sendMessage('check this')", p.context);
    const stream = beginStream(p);
    stream.enqueue(new TextEncoder().encode('{"type":"accepted"}\n' + end));
    stream.close();
    await done;
    assert.equal(p.node('message').value, 'check this');
    assert.equal(p.requests.length, 1);
    assert.ok(p.messages.some(m => m.text.includes(end.includes('req-3') ? 'req-3' : '传输不完整')));
    assert.ok(!p.messages.some(m => m.text.includes('unfinished')));
  }
});

test('deadline still covers the body after the streaming headers and acceptance arrive', async () => {
  const p = page();
  const deadline = new AbortController();
  p.context.AbortSignal = {timeout: () => deadline.signal, any: signals => AbortSignal.any(signals)};
  const done = vm.runInContext("sendMessage('slow question')", p.context);
  const stream = beginStream(p);
  const signal = p.requests[0].signal;
  signal.addEventListener('abort', () => stream.error(signal.reason), {once: true});
  stream.enqueue(new TextEncoder().encode('{"type":"accepted"}\n'));
  await new Promise(setImmediate);
  deadline.abort(new DOMException('deadline', 'TimeoutError'));
  await done;
  assert.equal(p.node('message').value, 'slow question');
  assert.equal(p.requests.length, 1);
  assert.ok(p.messages.some(m => m.text.includes('后端可能仍在处理')));
});

test('switching account aborts a stream without unlocking its successor or displaying old progress', async () => {
  const p = page();
  const old = vm.runInContext("sendMessage('old question')", p.context);
  const stream = beginStream(p);
  stream.enqueue(new TextEncoder().encode('{"type":"accepted"}\n'));
  await new Promise(setImmediate);
  vm.runInContext("state.userId='new-user'; state.token='new-token'; clearScreen()", p.context);
  assert.ok(p.requests[0].signal.aborted);
  const next = vm.runInContext("sendMessage('new question')", p.context);
  stream.enqueue(new TextEncoder().encode('{"type":"status","stage":"memory"}\n{"type":"final","data":{"result":{"reply":"old reply"}}}\n'));
  stream.close();
  await old;
  assert.ok(!p.progress.includes('正在整理本轮记忆'));
  assert.ok(!p.messages.some(m => m.text === 'old reply'));
  assert.ok(vm.runInContext('state.busy', p.context));
  p.pending.shift()(new Response(JSON.stringify({result: {reply: 'new reply'}})));
  await next;
  assert.ok(p.messages.some(m => m.text === 'new reply'));
});

test('late chat response is ignored after a session switch', async () => {
  const p = page();
  const sent = vm.runInContext("sendMessage('question')", p.context);
  vm.runInContext("state.sessionId = 'another'; clearScreen();", p.context);
  p.pending.shift()(new Response(JSON.stringify({result: {reply: 'old private answer'}})));
  await sent;
  assert.equal(p.messages.some(m => m.text.includes('old private answer')), false);
  assert.equal(vm.runInContext('state.busy', p.context), false);
});

test('upstream failure preserves login and restores the draft', async () => {
  const p = page();
  const sent = vm.runInContext("sendMessage('retry this question')", p.context);
  p.pending.shift()(new Response(JSON.stringify({detail: 'upstream unavailable'}), {status: 502}));
  await sent;
  assert.equal(vm.runInContext('state.token', p.context), 'token-a');
  assert.equal(p.node('message').value, 'retry this question');
  assert.equal(p.node('send-btn').disabled, false);
});

test('refund requires explicit acknowledgement and suppresses duplicate submit', async () => {
  const p = page();
  vm.runInContext(`state.userId = 'owner'; renderRefundPreview({order_id:'ORD-1', amount:10,
    reason:'test', preview_token:'opaque', expires_at: Date.now()/1000+600}, state.viewVersion, 'owner');`, p.context);
  const content = p.node('dialog-body').children;
  const label = content.find(n => n.textContent?.startsWith('我已核对'));
  const checkbox = label.children[0];
  const submit = content.find(n => n.textContent === '明确确认并提交');
  assert.equal(submit.disabled, true);
  await submit.listeners.click();
  assert.equal(p.pending.length, 0);
  checkbox.checked = true;
  checkbox.listeners.change();
  assert.equal(submit.disabled, false);
  const sent = submit.listeners.click();
  await submit.listeners.click();
  assert.equal(p.pending.length, 1);
  assert.equal(vm.runInContext("sessionStorage.getItem('xiaofei-refund-owner')", p.context), 'opaque');
  p.pending.shift()(new Response(JSON.stringify({application_id:'RF-1', order_id:'ORD-1', status:'processing'})));
  await sent;
  assert.equal(vm.runInContext("sessionStorage.getItem('xiaofei-refund-owner')", p.context), null);
  assert.ok(p.messages.some(m => m.text.includes('RF-1')));
});

test('uncertain refund keeps original token and offers read-only resolution', async () => {
  const p = page();
  vm.runInContext(`state.userId = 'owner'; renderRefundPreview({order_id:'ORD-1', amount:10,
    reason:'test', preview_token:'opaque', expires_at: Date.now()/1000+600}, state.viewVersion, 'owner');`, p.context);
  const content = p.node('dialog-body').children;
  const checkbox = content.find(n => n.textContent?.startsWith('我已核对')).children[0];
  const submit = content.find(n => n.textContent === '明确确认并提交');
  checkbox.checked = true;
  const sent = submit.listeners.click();
  p.pending.shift()(new Response(JSON.stringify({detail:'unavailable'}), {status:503}));
  await sent;
  assert.equal(vm.runInContext("sessionStorage.getItem('xiaofei-refund-owner')", p.context), 'opaque');
  assert.equal(submit.disabled, true);
  assert.ok(p.node('dialog-body').children.some(n => n.textContent === '核实本次申请'));
});

test('expired refund preview cannot submit', async () => {
  const p = page();
  vm.runInContext(`renderRefundPreview({order_id:'ORD-1', amount:10, reason:'test',
    preview_token:'opaque', expires_at:1}, state.viewVersion, 'owner');`, p.context);
  const content = p.node('dialog-body').children;
  content.find(n => n.textContent?.startsWith('我已核对')).children[0].checked = true;
  await content.find(n => n.textContent === '明确确认并提交').listeners.click();
  assert.equal(p.pending.length, 0);
});

test('late refund receipt is hidden after account switch', async () => {
  const p = page();
  vm.runInContext(`state.userId='owner'; renderRefundPreview({order_id:'ORD-1', amount:10,
    reason:'test', preview_token:'opaque', expires_at:Date.now()/1000+600}, state.viewVersion, 'owner');`, p.context);
  const content = p.node('dialog-body').children;
  content.find(n => n.textContent?.startsWith('我已核对')).children[0].checked = true;
  const sent = content.find(n => n.textContent === '明确确认并提交').listeners.click();
  vm.runInContext("state.userId='other'; clearScreen();", p.context);
  p.pending.shift()(new Response(JSON.stringify({application_id:'PRIVATE-RF', order_id:'ORD-1', status:'processing'})));
  await sent;
  assert.equal(p.messages.some(m => m.text.includes('PRIVATE-RF')), false);
});
