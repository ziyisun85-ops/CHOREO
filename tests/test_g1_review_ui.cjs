// Browser-independent checks of review navigation, verdict defaults and the shared timeline.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

class Element {
  constructor(tag='DIV') {
    this.tagName=tag; this.children=[]; this.listeners={}; this.value='';
    this.disabled=false; this.paused=true; this.ended=false; this.readyState=2;
    this.duration=3; this.currentTime=0; this.attributes={}; this.textContent='';
  }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children=children; }
  addEventListener(name, callback) { this.listeners[name]=callback; }
  querySelectorAll(query) {
    const inputs=this.children.flatMap(label=>label.children||[]).filter(x=>x.tagName==='INPUT');
    return query==='input:checked'?inputs.filter(x=>x.checked):inputs;
  }
  get selectedOptions() { return this.children.filter(x=>x.value===this.value); }
  pause() { this.paused=true; }
  play() { this.paused=false; return Promise.resolve(); }
  load() {}
  removeAttribute(name) { delete this.attributes[name]; if(name==='src')this.src=''; }
  getAttribute(name) { return name==='src'?this.src:this.attributes[name]; }
}

const elements=new Map();
const get=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id)};
const assets=['sm_aaa','sm_bbb'].map((id,i)=>({asset_id:id,action_id:'动作'+i,semantic_text:i?'':'抬左手',version:'v'+i,review:null,tracker_available:!i}));
const details=Object.fromEntries(assets.map((a,i)=>[a.asset_id,{...a,fps:30,num_frames:91,dof:23,duration_s:3,tracker:{available:!i,reason:i?'无匹配证据':'输入已匹配',sha256:i?undefined:'trace0',trial:{metrics:{maje:.1}}},source_files_sha256:{'qpos.npy':'qpos0'}}]));
const snapshot={library_root:'/current/skills',assets,counts:{total:2,reviewed:0,accepted:0,with_tracking:1,errors:0}};
const saved=[];
let override=null;
const context=vm.createContext({
  document:{getElementById:get,createElement:tag=>new Element(tag.toUpperCase()),createTextNode:text=>({textContent:text}),addEventListener(){}},
  window:{confirm:()=>true,addEventListener(){}}, AbortController,
  fetch:async(url,options={})=>{
    if(override)return override(url,options);
    let data;
    if(url==='/api/state'||url==='/api/refresh')data=snapshot;
    else if(url==='/api/session')data={token:'test-session'};
    else if(url.startsWith('/api/assets/'))data=details[url.split('/').at(-1)];
    else if(url==='/api/audit'){
      const payload=JSON.parse(options.body);saved.push(payload);
      data={...payload,status:payload.semantic==='pass'&&payload.tracking==='pass'&&payload.physical==='pass'?'accepted':'needs_information',reviewed_at:'test-time'};
    } else throw Error('Unexpected request '+url);
    return {ok:true,json:async()=>JSON.parse(JSON.stringify(data))};
  }
});
get('filter').value='all';
const html=fs.readFileSync(path.join(__dirname,'../source_adapter/g1_review.html'),'utf8');
const match=html.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(match);
const source=match[1].replace(/\nload\(true\);\s*$/,'\n');
assert.notEqual(source,match[1]);
vm.runInContext(source,context);
const run=source=>vm.runInContext(source,context);
const settle=()=>new Promise(resolve=>setImmediate(resolve));

(async()=>{
  await run('load(true)'); await settle();
  assert.equal(run('current.asset_id'),'sm_aaa');
  assert.equal(get('semantic').value,'unknown');
  assert.equal(get('tracking').value,'unknown');
  assert.equal(saved.length,0);
  assert.match(get('reference').src,/\/reference\/v0\/clip\.mp4$/);
  assert.match(get('tracker').src,/\/tracker\/v0\/clip\.mp4$/);

  get('play').disabled=false;
  await run('toggle()');
  assert.equal(get('reference').paused,false);
  assert.equal(get('tracker').paused,false);
  get('reference').currentTime=2;
  get('tracker').duration=1;
  run('syncTime()');
  assert.equal(get('tracker').currentTime,1); // Never loop a failed trace to fill the reference.
  assert.match(get('trackState').textContent,/已结束/);
  run('stop()');

  for(const id of ['semantic','tracking','physical'])get(id).value='pass';
  await run('save(true)'); await settle();
  assert.equal(saved[0].version,'v0');
  assert.equal(saved[0].trace_sha256,'trace0');
  assert.equal(run('current.asset_id'),'sm_bbb');
  assert.equal(get('tracking').disabled,true);
  assert.equal(get('physical').disabled,true);
  assert.equal(get('semantic').value,'unknown');
  assert.equal(get('semanticText').value,'');
  assert.equal(get('tracker').src,'');
  assert.match(get('counts').textContent,/已记录 1/);

  let release;
  override=async url=>{
    const data=details[url.split('/').at(-1)];
    if(data.asset_id==='sm_aaa')await new Promise(resolve=>{release=resolve});
    return {ok:true,json:async()=>JSON.parse(JSON.stringify(data))};
  };
  const slow=run("openAsset('sm_aaa')");
  await run("openAsset('sm_bbb')");
  release();await slow;
  assert.equal(run('current.asset_id'),'sm_bbb'); // A late response cannot replace the selected asset.
  assert.equal(get('tracking').disabled,true);
  console.log('G1 review UI: defaults, paired sources, shared timeline, save/next and response ordering passed.');
})().catch(error=>{console.error(error);process.exitCode=1});
