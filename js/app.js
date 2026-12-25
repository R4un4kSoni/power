/* ============================================================================
   LIMITLESS — JJK Gesture Lab
   Fresh detection engine: CPU MediaPipe HandLandmarker + dropout coasting +
   rotation-invariant finger classification + time-based gesture hysteresis.
   ============================================================================ */
const video=document.getElementById('video'),canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d'),screenEl=document.getElementById('screen');
const $=id=>document.getElementById(id);

const CONFIG={
  cdns:[
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21',
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0',
    'https://unpkg.com/@mediapipe/tasks-vision@1.5.0'
  ],
  model:'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  detectConfidence:.4, presenceConfidence:.4, trackingConfidence:.3,
  handCoastMs:350,      // keep last hand through brief detection dropouts
  switchHoldMs:110,     // ignore 1-frame gesture outliers before switching
  gestureHoldMs:180,    // hold a pose this long before activating
  releaseHoldMs:650,    // no-hand grace before releasing a power
  smoothStillRate:4,    // adaptive landmark filter: steady hand -> very calm
  smoothBaseRate:12,    // slow hand -> smooth but responsive
  smoothSpeedGain:24,   // fast hand -> low lag
  renderRate:34,        // 60fps visual interpolation toward filtered detections
  fxRate:14, fxSpeedGain:12
};

let stream=null, landmarker=null, running=false, sending=false, pump=0, raf=0, lastTs=0, lastRenderAt=0;
let stable='none', stableSince=0, pending='none', pendingSince=0, activePower='none', toastTimer=0;
const cooldowns=Object.create(null);
let powerAnchor={x:.5,y:.5}, powerSize=1, powerRot=0, lastFxAt=0;
let currentPerHand=[], displayGesture='none';
let smoothHands=[], visualHands=[], prevHands=[], lastSmoothAt=0, lastGoodHands=[], lastGoodAt=0, transientError=false;
let detectCanvas=null, detectCtx=null;
let viewW=1, viewH=1, viewTransform=null;

/* ---------- UI helpers ---------- */
function setStatus(text,on=false){
  const t=$('statusText'),dot=$('statusDot');
  if(t)t.textContent=text;
  if(dot){dot.style.background=on?'#88f0cc':'#73798a';dot.style.boxShadow=on?'0 0 12px #88f0cc':'none'}
}
function showDiag(msg,info=false){
  const d=$('diag');if(!d)return;
  d.textContent=msg;d.classList.toggle('info',info);d.classList.add('show');
}
function hideDiag(){const d=$('diag');if(d){d.classList.remove('show','info');d.textContent=''}}
function showToast(title,sub){
  $('toastTitle').textContent=title;$('toastSub').textContent=sub;
  $('toast').classList.add('show');clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$('toast').classList.remove('show'),1600);
}
function clamp(v,min,max){return Math.max(min,Math.min(max,v))}
function dist(a,b){return Math.hypot(a.x-b.x,a.y-b.y,(a.z||0)-(b.z||0))}

/* ---------- 1. Tracking backend (CPU delegate, no WebGL texture uploads) ---------- */
let loadError='';
async function initTracker(){
  if(landmarker)return landmarker;
  for(const base of CONFIG.cdns){
    try{
      const mod=await import(base+'/vision_bundle.mjs');
      const fileset=await mod.FilesetResolver.forVisionTasks(base+'/wasm');
      landmarker=await mod.HandLandmarker.createFromOptions(fileset,{
        baseOptions:{modelAssetPath:CONFIG.model,delegate:'CPU'},
        runningMode:'VIDEO',numHands:2,
        minHandDetectionConfidence:CONFIG.detectConfidence,
        minHandPresenceConfidence:CONFIG.presenceConfidence,
        minTrackingConfidence:CONFIG.trackingConfidence
      });
      return landmarker;
    }catch(e){loadError=e.message||String(e)}
  }
  throw new Error('Hand model could not load'+(loadError?' ('+loadError+')':'')+'. Check your connection and reload.');
}

/* ---------- 2. Landmark conditioning: light range check + dropout coast + easing ---------- */
function usable(l){
  if(!l||l.length<21)return false;
  const palm=l[9], palmSize=dist(l[0],palm);
  if(palm.x<0.015||palm.x>0.985||palm.y<0.015||palm.y>0.985)return false; // palm outside frame
  return palmSize>=0.022 && palmSize<=0.75; // ignore tiny far-away specks / lens-sized blobs
}
function conditionHands(raw){
  const good=(raw||[]).filter(usable);
  if(good.length){lastGoodHands=good;lastGoodAt=performance.now();return good}
  if(lastGoodHands.length&&performance.now()-lastGoodAt<CONFIG.handCoastMs)return lastGoodHands;
  lastGoodHands=[];
  return [];
}
/* Adaptive, frame-rate independent landmark filter (One-Euro style):
   heavy smoothing while the hand is still, minimal lag when moving fast. */
function smoothLandmarks(found,now){
  if(!found.length){smoothHands=[];prevHands=[];lastSmoothAt=0;return []}
  const dt=lastSmoothAt?clamp((now-lastSmoothAt)/1000,.008,.12):1/30;
  lastSmoothAt=now;
  if(smoothHands.length!==found.length){
    smoothHands=found.map(h=>h.map(p=>({x:p.x,y:p.y,z:p.z||0})));
    prevHands=smoothHands.map(h=>h.map(p=>({...p})));
    return smoothHands;
  }
  const used=new Set();
  const next=found.map(h=>{
    let best=-1,bd=Infinity;
    smoothHands.forEach((s,i)=>{
      if(used.has(i))return;
      const d=Math.hypot(h[9].x-s[9].x,h[9].y-s[9].y);
      if(d<bd){bd=d;best=i}
    });
    if(best>=0)used.add(best);
    const prev=best>=0?smoothHands[best]:h;
    const oldPalm=best>=0?prevHands[best][9]:prev[9];
    const speed=Math.hypot((h[9].x-oldPalm.x)/dt,(h[9].y-oldPalm.y)/dt);
    const rate=speed<.08?CONFIG.smoothStillRate:CONFIG.smoothBaseRate+CONFIG.smoothSpeedGain*speed;
    const a=clamp(1-Math.exp(-rate*dt),.04,.95);
    return h.map((p,j)=>({
      x:prev[j].x+(p.x-prev[j].x)*a,
      y:prev[j].y+(p.y-prev[j].y)*a,
      z:(prev[j].z||0)+((p.z||0)-(prev[j].z||0))*a
    }));
  });
  prevHands=smoothHands;
  smoothHands=next;
  return next;
}
/* Interpolate display landmarks every animation frame toward the latest
   filtered detection, so canvas/effects never step at the detector's rate. */
function interpolateVisualHands(dt=1/60){
  if(visualHands.length!==smoothHands.length){
    visualHands=smoothHands.map(h=>h.map(p=>({...p})));
    return visualHands;
  }
  const used=new Set(),a=1-Math.exp(-CONFIG.renderRate*dt);
  visualHands=smoothHands.map(h=>{
    let best=-1,bd=Infinity;
    visualHands.forEach((v,i)=>{
      if(used.has(i))return;
      const d=Math.hypot(h[9].x-v[9].x,h[9].y-v[9].y);
      if(d<bd){bd=d;best=i}
    });
    if(best>=0)used.add(best);
    const prev=best>=0?visualHands[best]:h;
    return h.map((p,j)=>({
      x:prev[j].x+(p.x-prev[j].x)*a,
      y:prev[j].y+(p.y-prev[j].y)*a,
      z:(prev[j].z||0)+((p.z||0)-(prev[j].z||0))*a
    }));
  });
  return visualHands;
}

/* ---------- 3. Rotation-invariant finger/gesture classifier ---------- */
function fingerStates(l){
  const wrist=l[0];
  return [[5,6,8],[9,10,12],[13,14,16],[17,18,20]].map(([mcp,pip,tip])=>{
    const v1x=l[pip].x-l[mcp].x, v1y=l[pip].y-l[mcp].y;
    const v2x=l[tip].x-l[pip].x, v2y=l[tip].y-l[pip].y;
    const cos=(v1x*v2x+v1y*v2y)/((Math.hypot(v1x,v1y)*Math.hypot(v2x,v2y))||1);
    const reach=dist(l[tip],wrist)/Math.max(dist(l[mcp],wrist),1e-4);
    return cos>.35 && reach>1.25;
  });
}
function classify(l){
  if(!l||l.length<21)return 'none';
  const [index,middle,ring,pinky]=fingerStates(l);
  const palm=Math.max(dist(l[0],l[9]),1e-4);
  const count=[index,middle,ring,pinky].filter(Boolean).length;
  const pinch=dist(l[4],l[8])/palm<.38 && !middle && !ring && !pinky && dist(l[8],l[0])/palm>1.05;
  const thumbOut=dist(l[4],l[0])/palm>1.4 && dist(l[4],l[5])/palm>.72;

  if(count>=4)return 'open';                                       // Gojo Blue
  if(pinch)return 'pinch';                                         // Gojo Blue condensed
  if(index&&middle&&ring&&!pinky)return 'three';                   // Nanami Ratio
  if(index&&middle&&!ring&&!pinky)return 'two';                    // Gojo Red
  if(index&&!middle&&!ring&&pinky)return 'horns';                  // Sukuna Shrine
  if(!index&&!middle&&!ring&&pinky)return 'pinky';                 // Nobara Resonance
  if(index&&!middle&&!ring&&!pinky)return thumbOut?'gun':'point';  // Yuji / Inumaki
  if(count===0)return thumbOut?'thumb':'fist';                     // Megumi / reset
  return 'other';
}

/* ---------- 4. Powers (2nd-commit roster) ---------- */
const POWER_CLASSES=['power-blue','power-red','power-purple','power-charge','power-blue-max','power-sukuna','power-yuji','power-megumi','power-nanami','power-nobara','power-mahito','power-jogo','power-hakari','power-void','power-inumaki','power-todo','power-yuta','power-choso','power-maki'];
const POWER_INFO={
  blue:{type:'GOJO / LAPSE: BLUE',name:'Satoru Gojo — Cursed Technique Lapse: Blue',desc:'Attraction field active. Space collapses inward toward a singularity.',mode:'BLUE ACTIVE',toast:'BLUE',sub:'CURSED TECHNIQUE LAPSE',color:'#70a9ff'},
  charge:{type:'GOJO / BLUE (CONDENSED)',name:'Gojo — Blue: Condensed Core',desc:'Cursed energy compressed into a dense attracting core.',mode:'BLUE CHARGING',toast:'BLUE',sub:'CURSED ENERGY CONDENSING',color:'#8fd2ff'},
  red:{type:'GOJO / REVERSAL: RED',name:'Satoru Gojo — Cursed Technique Reversal: Red',desc:'Repulsive force unleashed. Divergence blasts outward.',mode:'RED ACTIVE',toast:'RED',sub:'CURSED TECHNIQUE REVERSAL',color:'#ff5d73'},
  purple:{type:'GOJO / HOLLOW PURPLE',name:'Satoru Gojo — Hollow Purple',desc:'Blue and Red collide into an imaginary mass that erases its path.',mode:'HOLLOW PURPLE',toast:'HOLLOW PURPLE',sub:'IMAGINARY TECHNIQUE',color:'#d28cff'},
  void:{type:'GOJO / DOMAIN EXPANSION',name:'Satoru Gojo — Unlimited Void',desc:'Infinite information floods the target. The domain of the Limitless.',mode:'DOMAIN: VOID',toast:'UNLIMITED VOID',sub:'DOMAIN EXPANSION',color:'#dbe6ff'},
  sukuna:{type:'SUKUNA / CLEAVE & DISMANTLE',name:'Ryomen Sukuna — Malevolent Shrine',desc:'Invisible slashes carve the space. The King of Curses attacks.',mode:'SUKUNA ACTIVE',toast:'MALEVOLENT SHRINE',sub:'CLEAVE / DISMANTLE',color:'#ff4a5f'},
  yuji:{type:'YUJI / DIVERGENT FIST',name:'Yuji Itadori — Divergent Fist / Black Flash',desc:'Cursed energy impact lags behind the punch for a double hit.',mode:'YUJI ACTIVE',toast:'DIVERGENT FIST',sub:'BLACK FLASH IMPACT',color:'#ff6a9a'},
  megumi:{type:'MEGUMI / TEN SHADOWS',name:'Megumi Fushiguro — Ten Shadows Technique',desc:'Shikigami shadows surge. A dark summons emerges from the void.',mode:'TEN SHADOWS',toast:'TEN SHADOWS',sub:'SHIKIGAMI SUMMON',color:'#49e3b3'},
  nanami:{type:'NANAMI / RATIO TECHNIQUE',name:'Kento Nanami — Ratio Technique',desc:'A forced weak point appears at 7:3. Precise critical strike.',mode:'RATIO 7:3',toast:'RATIO TECHNIQUE',sub:'COLLAPSE',color:'#f2c45a'},
  nobara:{type:'NOBARA / STRAW DOLL',name:'Nobara Kugisaki — Straw Doll Technique',desc:'Resonance nails curse energy into the target.',mode:'RESONANCE',toast:'RESONANCE',sub:'STRAW DOLL TECHNIQUE',color:'#ff7ab0'},
  mahito:{type:'MAHITO / IDLE TRANSMUTATION',name:'Mahito — Idle Transfiguration',desc:'The shape of the soul is distorted with a touch.',mode:'SOUL TOUCH',toast:'IDLE TRANSMUTATION',sub:'SOUL RESHAPE',color:'#b49bff'},
  jogo:{type:'JOGO / DISASTER FLAMES',name:'Jogo — Disaster Flames',desc:'Volcanic cursed flames erupt with overwhelming heat.',mode:'MAX METEOR',toast:'DISASTER FLAMES',sub:'MAXIMUM: METEOR',color:'#ff8a3d'},
  hakari:{type:'HAKARI / JACKPOT',name:'Kinji Hakari — Idle Death Gamble',desc:'Jackpot hit. Unlimited cursed energy and fever-mode momentum.',mode:'JACKPOT',toast:'JACKPOT',sub:'IDLE DEATH GAMBLE',color:'#9dff5a'},
  inumaki:{type:'INUMAKI / CURSED SPEECH',name:'Toge Inumaki — Cursed Speech',desc:'A spoken command carries cursed force. Words become power.',mode:'CURSED SPEECH',toast:'CURSED SPEECH',sub:'BLAST AWAY',color:'#7ad7ff'},
  todo:{type:'TODO / BOOGIE WOOGIE',name:'Aoi Todo — Boogie Woogie',desc:'A clap swaps positions. Disorienting spatial switch activated.',mode:'BOOGIE WOOGIE',toast:'BOOGIE WOOGIE',sub:'POSITION SWAP',color:'#f0b36a'},
  yuta:{type:'YUTA / RIKA',name:'Yuta Okkotsu — Rika & Copy',desc:'Boundless cursed energy surges as Rika manifests beside you.',mode:'RIKA MANIFEST',toast:'RIKA',sub:'COPY / CURSED ENERGY SURGE',color:'#ffb3d9'},
  choso:{type:'CHOSO / BLOOD MANIPULATION',name:'Choso — Blood Manipulation',desc:'Converged blood pierces at lethal speed.',mode:'PIERCING BLOOD',toast:'PIERCING BLOOD',sub:'BLOOD MANIPULATION',color:'#d84a5a'},
  maki:{type:'MAKI / HEAVENLY RESTRICTION',name:'Maki Zenin — Heavenly Restriction',desc:'No cursed energy, pure physical dominance and cursed tools.',mode:'ZERO CURSED ENERGY',toast:'MAKI',sub:'HEAVENLY RESTRICTION',color:'#cfd6e6'},
  idle:{type:'JJK / STANDBY',name:'Jujutsu Kaisen — Technique Select',desc:'Pick a gesture to manifest a character technique. Use the guide below.',mode:'STANDBY',toast:'',sub:'',color:'#70a9ff'}
};
const GESTURE_ACTION={
  purple:'purple',void:'void',jogo:'jogo',mahito:'mahito',hakari:'hakari',
  todo:'todo',yuta:'yuta',choso:'choso',maki:'maki',
  open:'blue',pinch:'charge',two:'red',three:'nanami',pinky:'nobara',
  point:'inumaki',gun:'yuji',thumb:'megumi',horns:'sukuna',fist:'release'
};
const TWO_HAND=['purple','void','jogo','mahito','hakari','todo','yuta','choso','maki'];
const LABELS={open:'Open palm (Gojo Blue)',pinch:'Pinch (Gojo Blue core)',two:'Two fingers (Gojo Red)',three:'Three fingers (Nanami Ratio)',horns:'Horns (Sukuna)',pinky:'Pinky up (Nobara Resonance)',point:'Pointing (Inumaki Cursed Speech)',gun:'Finger gun (Yuji Divergent Fist)',thumb:'Thumb up (Megumi Ten Shadows)',fist:'Fist (Release)',other:'Hand in view',none:'Waiting…',purple:'Both hands up (Hollow Purple)',void:'Open + fist (Unlimited Void)',jogo:'Two-fingers + point (Jogo Flames)',mahito:'Both pinch (Mahito)',hakari:'Both fists (Hakari Jackpot)',todo:'Thumb + fist (Todo Boogie Woogie)',yuta:'Both thumbs up (Yuta/Rika)',choso:'Point + pinky (Choso Piercing Blood)',maki:'Two-fingers + fist (Maki)'};

const POWER_CLASS_BY_NAME={
  blue:'power-blue',charge:'power-charge',red:'power-red',purple:'power-purple',sukuna:'power-sukuna',
  yuji:'power-yuji',megumi:'power-megumi',nanami:'power-nanami',nobara:'power-nobara',mahito:'power-mahito',
  jogo:'power-jogo',hakari:'power-hakari',void:'power-void',inumaki:'power-inumaki',todo:'power-todo',
  yuta:'power-yuta',choso:'power-choso',maki:'power-maki'
};
function clearPowers(){screenEl.classList.remove(...POWER_CLASSES,'bursting');}
function setPower(name,{silent=false}={}){
  const info=POWER_INFO[name]||POWER_INFO.idle;
  const changed=name!==activePower;
  activePower=name;
  clearPowers();
  const cls=POWER_CLASS_BY_NAME[name];
  if(cls) screenEl.classList.add(cls);
  document.documentElement.style.setProperty('--blue',info.color);
  if(!silent && name!=='idle' && info.toast) showToast(info.toast,info.sub);
  return changed;
}
function releasePower(){
  if(activePower==='none' || activePower==='idle') { activePower='none'; resetFxTransform(); return; }
  clearPowers();
  activePower='none';
  document.documentElement.style.setProperty('--blue','#70a9ff');
  resetFxTransform();
}
function activate(name){
  const now=Date.now();
  const fresh=now-(cooldowns[name]||0)>=900;
  if(name===activePower && !fresh) return;
  screenEl.classList.remove('bursting'); void screenEl.offsetWidth; screenEl.classList.add('bursting');
  if(fresh) cooldowns[name]=now;
  setPower(name,{silent:!fresh});
}

/* ---------- 5. Posture control & overlay rendering ---------- */
/* Map raw camera landmarks into the mirrored, object-fit:cover screen box so
   both the drawn hand overlay and the power effect align with the visible hand. */
function updateViewTransform(){
  const rect=screenEl.getBoundingClientRect();
  viewW=Math.max(rect.width,1); viewH=Math.max(rect.height,1);
  const vw=video.videoWidth||640, vh=video.videoHeight||480;
  const scale=Math.max(viewW/vw, viewH/vh);
  const dw=vw*scale, dh=vh*scale;
  viewTransform={ox:(viewW-dw)/2, oy:(viewH-dh)/2, dw, dh, w:viewW, h:viewH};
}
function videoToScreen(l){
  if(!viewTransform) updateViewTransform();
  const t=viewTransform;
  return l.map(p=>({
    x:1-(t.ox+p.x*t.dw)/t.w,
    y:(t.oy+p.y*t.dh)/t.h,
    z:p.z||0
  }));
}
function setFxFromLandmarks(list,mode,now){
  if(!list||!list.length){resetFxTransform();lastFxAt=now;return}
  let rawX,rawY,ang,size;
  if(mode==='two'&&list.length>=2){
    const [h1,h2]=list.slice().sort((a,b)=>a[9].x-b[9].x);
    const a=h1[9],b=h2[9];
    rawX=(a.x+b.x)/2;rawY=(a.y+b.y)/2;
    ang=Math.atan2(b.y-a.y,b.x-a.x)*180/Math.PI;
    size=clamp(.75+Math.hypot(b.x-a.x,b.y-a.y)*1.8,.7,1.9);
  }else{
    const l=list[0],palm=l[9],wrist=l[0];
    rawX=palm.x;rawY=palm.y;
    ang=clamp(Math.atan2(palm.y-wrist.y,palm.x-wrist.x)*180/Math.PI+90,-70,70);
    size=clamp(.55+dist(l[0],palm)*3.2,.65,1.8);
  }
  // Time-based adaptive easing: calm when still, tight when moving fast.
  const dt=lastFxAt?clamp((now-lastFxAt)/1000,.004,.1):1/60;
  lastFxAt=now;
  const speed=Math.hypot(rawX-powerAnchor.x,rawY-powerAnchor.y)/dt;
  const a=clamp(1-Math.exp(-(CONFIG.fxRate+CONFIG.fxSpeedGain*speed)*dt),.05,.95);
  const ar=clamp(1-Math.exp(-CONFIG.fxRate*.6*dt),.03,.6);
  powerAnchor.x+=(rawX-powerAnchor.x)*a;
  powerAnchor.y+=(rawY-powerAnchor.y)*a;
  powerSize+=(size-powerSize)*a;
  powerRot+=(((ang-powerRot+540)%360)-180)*ar;
  applyFxTransform();
}
function applyFxTransform(){
  const layer=$('fxLayer');if(!layer)return;
  const rect=screenEl.getBoundingClientRect();
  layer.style.setProperty('--px',((powerAnchor.x-.5)*rect.width).toFixed(1)+'px');
  layer.style.setProperty('--py',((powerAnchor.y-.5)*rect.height).toFixed(1)+'px');
  layer.style.setProperty('--ps',powerSize.toFixed(3));
  layer.style.setProperty('--pr',powerRot.toFixed(1)+'deg');
}
function resetFxTransform(){powerAnchor={x:.5,y:.5};powerSize=1;powerRot=0;lastFxAt=0;applyFxTransform()}

const PALETTE=(g)=>({
  blue:['#dff2ff','#8ec8ff','rgba(120,185,255,.85)','#4aa6ff'],
  red:['#ffd8de','#ff6a7e','rgba(255,120,140,.9)','#ff4d6a'],
  purple:['#f2d9ff','#c77dff','rgba(214,150,255,.9)','#c86dff'],
  sukuna:['#ffd7da','#ff5a6a','rgba(255,110,120,.92)','#ff3a4f'],
  yuji:['#ffd9e8','#ff7aac','rgba(255,130,170,.9)','#ff4f8b'],
  megumi:['#d9fff2','#64e8bf','rgba(100,230,185,.9)','#2fd6a6'],
  nanami:['#fff0bf','#f2c45a','rgba(242,196,90,.92)','#d39a1a'],
  nobara:['#ffdcec','#ff8fbe','rgba(255,140,185,.9)','#ff5a96'],
  mahito:['#e8ddff','#b59aff','rgba(185,160,255,.9)','#8f72ff'],
  jogo:['#ffe2c7','#ff9a55','rgba(255,150,90,.92)','#ff6a1f'],
  hakari:['#ecffd4','#b5ff6a','rgba(170,255,110,.92)','#7dff4a'],
  void:['#f2f5ff','#d0d9ff','rgba(210,220,255,.92)','#dbe6ff'],
  inumaki:['#dff6ff','#8ad9ff','rgba(130,210,255,.92)','#5bc7ff']
}[g]||['#dff2ff','#8ec8ff','rgba(120,185,255,.85)','#4aa6ff']);

function handColorKey(g,gesture){
  if(TWO_HAND.includes(gesture))return ({purple:'purple',void:'void',jogo:'jogo',mahito:'mahito',hakari:'hakari',todo:'nanami',yuta:'purple',choso:'sukuna',maki:'void'})[gesture];
  return ({open:'blue',pinch:'blue',two:'red',three:'nanami',pinky:'nobara',point:'inumaki',gun:'yuji',thumb:'megumi',horns:'sukuna',fist:'red'})[g]||'blue';
}
function drawHands(found,perHand,gesture){
  const links=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
  found.forEach((hand,idx)=>{
    const g=per[idx]||'other',key=handColorKey(g,gesture),[c0,c1,stroke,glow]=PALETTE(key);
    ctx.lineWidth=3;ctx.strokeStyle=stroke;ctx.shadowColor=glow;ctx.shadowBlur=12;
    for(const [a,b] of links){ctx.beginPath();ctx.moveTo(hand[a].x*viewW,hand[a].y*viewH);ctx.lineTo(hand[b].x*viewW,hand[b].y*viewH);ctx.stroke()}
    ctx.shadowBlur=0;
    for(const [i,p] of hand.entries()){
      const core=[4,8,12,16,20].includes(i);
      ctx.beginPath();ctx.arc(p.x*viewW,p.y*viewH,core?5:3.5,0,Math.PI*2);
      ctx.fillStyle=core?c0:c1;ctx.fill();
    }
    if(['open','pinch','two','three','pinky','point','gun','thumb','horns'].includes(g)||TWO_HAND.includes(gesture)){
      const palm=hand[9],cx=palm.x*viewW,cy=palm.y*viewH;
      const r=(['purple','void','hakari','yuta'].includes(gesture))?58:(g==='pinch'?28:46);
      const grad=ctx.createRadialGradient(cx,cy,0,cx,cy,r);
      if(['purple','void','mahito'].includes(key)){
        grad.addColorStop(0,'rgba(255,245,255,.98)');grad.addColorStop(.22,'rgba(220,150,255,.85)');grad.addColorStop(.5,'rgba(120,60,255,.35)');grad.addColorStop(1,'rgba(120,60,255,0)');
      }else if(['red','sukuna','nobara','jogo'].includes(key)){
        grad.addColorStop(0,'rgba(255,242,240,.96)');grad.addColorStop(.25,'rgba(255,120,120,.78)');grad.addColorStop(.55,'rgba(190,30,40,.3)');grad.addColorStop(1,'rgba(190,30,40,0)');
      }else{
        grad.addColorStop(0,'rgba(235,248,255,.95)');grad.addColorStop(.25,'rgba(120,190,255,.75)');grad.addColorStop(.55,'rgba(40,100,255,.28)');grad.addColorStop(1,'rgba(40,100,255,0)');
      }
      ctx.fillStyle=grad;ctx.beginPath();ctx.arc(cx,cy,r,0,Math.PI*2);ctx.fill();
      ctx.strokeStyle=stroke;ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(cx,cy,r*.62+Math.sin(Date.now()/120)*3,0,Math.PI*2);ctx.stroke();
    }
  });
  if(found.length>=2&&TWO_HAND.includes(gesture)){
    const a=found[0][9],b=found[1][9],cx=(a.x+b.x)/2*viewW,cy=(a.y+b.y)/2*viewH;
    const g=ctx.createRadialGradient(cx,cy,0,cx,cy,95);
    g.addColorStop(0,'#fff8ff');g.addColorStop(.2,'rgba(230,160,255,.9)');g.addColorStop(.45,'rgba(140,70,255,.4)');g.addColorStop(1,'rgba(70,30,180,0)');
    ctx.fillStyle=g;ctx.beginPath();ctx.arc(cx,cy,95,0,Math.PI*2);ctx.fill();
    ctx.strokeStyle='rgba(255,255,255,.75)';ctx.lineWidth=2;ctx.beginPath();ctx.arc(cx,cy,52+Math.sin(Date.now()/100)*5,0,Math.PI*2);ctx.stroke();
  }
}

/* ---------- 6. Gesture state machine ---------- */
function resolveGesture(raw,perHand){
  if(!raw.length || !perHand.length) return 'none';
  const count=(g)=>perHand.filter(x=>x===g).length;
  const has=(g)=>perHand.includes(g);
  if(raw.length>=2){
    if(count('open')>=2) return 'purple';
    if(has('open')&&has('fist')) return 'void';
    if(has('two')&&has('point')) return 'jogo';
    if(count('pinch')>=2) return 'mahito';
    if(count('fist')>=2) return 'hakari';
    if(has('thumb')&&has('fist')) return 'todo';
    if(count('thumb')>=2) return 'yuta';
    if(has('point')&&has('pinky')) return 'choso';
    if(has('two')&&has('fist')) return 'maki';
  }
  return perHand[0] || 'none';
}
/* ---------- 6. Detection & rendering (decoupled for 60fps smooth visuals) ---------- */
function onDetection(results){
  const now=performance.now();
  const filtered=smoothLandmarks(results.multiHandLandmarks||[],now);
  currentPerHand=filtered.map(classify);
  const gesture=resolveGesture(filtered,currentPerHand);

  $('handTag').textContent=filtered.length===0?'NO HAND':filtered.length===1?'1 HAND DETECTED':'2 HANDS DETECTED';

  // Debounce: a new pose must persist briefly before replacing the current one.
  if(gesture===stable){pending=gesture;pendingSince=now}
  else if(gesture!==pending){pending=gesture;pendingSince=now}
  else if(now-pendingSince>=CONFIG.switchHoldMs){stable=gesture;stableSince=now}
  displayGesture=stable;
  $('gestureRead').textContent=LABELS[stable]||'Hand in view';

  const held=now-stableSince;
  if(stable!=='none'&&held>=CONFIG.gestureHoldMs){
    const action=GESTURE_ACTION[stable];
    if(action==='release') releasePower();
    else if(action) activate(action);
  }else if(stable==='none'&&held>=CONFIG.releaseHoldMs){
    releasePower();
  }
}
function render(now){
  if(!running)return;
  const frameNow = now || performance.now();
  const renderDt = lastRenderAt ? clamp((frameNow-lastRenderAt)/1000,.004,.1) : 1/60;
  lastRenderAt = frameNow;
  raf=requestAnimationFrame(render);
  updateViewTransform();
  const dpr=Math.min(window.devicePixelRatio||1,2);
  const bw=Math.round(viewW*dpr), bh=Math.round(viewH*dpr);
  if(canvas.width!==bw||canvas.height!==bh){canvas.width=bw;canvas.height=bh}
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,viewW,viewH);

  const found=interpolateVisualHands(renderDt).map(videoToScreen);
  drawHands(found,currentPerHand,displayGesture);
  const activeGesture = displayGesture!=='none' && found.length>0;
  if(activeGesture && found.length>=2 && TWO_HAND.includes(displayGesture)) setFxFromLandmarks(found,'two',frameNow);
  else if(activeGesture) setFxFromLandmarks([found[0]],'single',frameNow);
  else if(lastFxAt!==0) resetFxTransform();
}

/* ---------- 7. Main loop & lifecycle ---------- */
async function loop(){
  if(!running)return;
  if(video.readyState>=2&&video.videoWidth>0&&!sending){
    sending=true;
    try{
      const ts=Math.max(performance.now(),lastTs+1);lastTs=ts;
      // Downscale for faster CPU inference; landmarks are normalized so drawing is unaffected.
      const sw=video.videoWidth, sh=video.videoHeight;
      const scale=sw>480?480/sw:1;
      const dw=Math.max(1,Math.round(sw*scale)), dh=Math.max(1,Math.round(sh*scale));
      if(!detectCanvas){detectCanvas=document.createElement('canvas');detectCtx=detectCanvas.getContext('2d',{willReadFrequently:true});}
      if(detectCanvas.width!==dw||detectCanvas.height!==dh){detectCanvas.width=dw;detectCanvas.height=dh;}
      detectCtx.drawImage(video,0,0,dw,dh);
      const res=landmarker.detectForVideo(detectCanvas,ts);
      onDetection({multiHandLandmarks:conditionHands(res.landmarks)});
      if(transientError){transientError=false;hideDiag()}
    }catch(e){transientError=true;showDiag('Hand tracking failed: '+(e.message||e));console.error(e)}
    finally{sending=false}
  }
  // Fallback if requestAnimationFrame is throttled (background tab / power saving).
  if(running&&performance.now()-lastRenderAt>50)render(performance.now());
  pump=setTimeout(loop,12);
}
async function start(){
  try{
    $('startBtn').disabled=true;
    showDiag('Loading hand tracking model… (first load may take a moment)',true);
    await initTracker();
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('Camera unavailable: open this page over HTTPS or localhost.');
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:640},height:{ideal:480},frameRate:{ideal:30}},audio:false});
    video.srcObject=stream;await video.play();
    running=true;screenEl.classList.add('active');
    $('stopBtn').disabled=false;
    hideDiag();setStatus('Hand tracking is on (2 hands)',true);
    loop();raf=requestAnimationFrame(render);
  }catch(e){
    const msg=e.name==='NotAllowedError'?'Camera permission was denied':e.message||'Could not start camera';
    setStatus(msg,false);showDiag(msg);console.error(e);
    $('startBtn').disabled=false;
  }
}
function stop(){
  running=false;sending=false;lastTs=0;lastRenderAt=0;transientError=false;hideDiag();clearTimeout(pump);cancelAnimationFrame(raf);
  if(stream)stream.getTracks().forEach(t=>t.stop());
  stream=null;video.srcObject=null;ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,canvas.width,canvas.height);
  clearPowers();activePower='none';stable='none';stableSince=0;pending='none';pendingSince=0;displayGesture='none';
  currentPerHand=[];smoothHands=[];visualHands=[];prevHands=[];lastSmoothAt=0;lastFxAt=0;lastGoodHands=[];lastGoodAt=0;
  screenEl.classList.remove('active','bursting');
  $('handTag').textContent='NO HAND';
  $('startBtn').disabled=false;$('stopBtn').disabled=true;
  $('gestureRead').textContent='Waiting…';
  document.documentElement.style.setProperty('--blue','#70a9ff');
  resetFxTransform();setStatus('Camera is off');
}
$('startBtn').addEventListener('click',start);$('stopBtn').addEventListener('click',stop);window.addEventListener('beforeunload',stop);

(() => {
  const guide = document.getElementById('guide'), btn = document.getElementById('guideBtn');
  if(!guide||!btn) return;
  const setOpen = (open) => {
    guide.classList.toggle('open', open);
    guide.setAttribute('aria-hidden', String(!open));
    btn.setAttribute('aria-expanded', String(open));
  };
  btn.addEventListener('click', () => setOpen(!guide.classList.contains('open')));
  const close=$('closeGuide'); if(close) close.addEventListener('click', () => setOpen(false));
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setOpen(false); });
})();

/* ---------- Fancy cursor (desktop pointer devices) ---------- */
(() => {
  const root = document.getElementById('cursor');
  if(!root || !window.matchMedia('(pointer:fine)').matches) return;
  const ring = root.querySelector('.cursor-ring');
  const dot = root.querySelector('.cursor-dot');
  let mx = innerWidth/2, my = innerHeight/2, rx = mx, ry = my, raf = 0;

  const render = () => {
    rx += (mx - rx) * 0.18;
    ry += (my - ry) * 0.18;
    ring.style.transform = `translate(${rx}px, ${ry}px) translate(-50%, -50%)`;
    dot.style.transform = `translate(${mx}px, ${my}px) translate(-50%, -50%)`;
    raf = requestAnimationFrame(render);
  };

  window.addEventListener('pointermove', (e) => {
    mx = e.clientX; my = e.clientY;
    root.classList.add('visible');
    const hover = e.target.closest('button, a, input, select, textarea, [role="button"], .gesture');
    root.classList.toggle('hover', !!hover);
    if(!raf) raf = requestAnimationFrame(render);
  }, {passive:true});
  window.addEventListener('pointerdown', () => root.classList.add('down'));
  window.addEventListener('pointerup', () => root.classList.remove('down'));
  window.addEventListener('pointerleave', () => root.classList.remove('visible'));
  window.addEventListener('blur', () => root.classList.remove('visible','down'));
})();