const video=document.getElementById('video'),canvas=document.getElementById('overlay'),ctx=canvas.getContext('2d'),screenEl=document.getElementById('screen');
const $=id=>document.getElementById(id);
function setText(id,value){const el=$(id);if(el)el.textContent=value;}
function setColor(id,value){const el=$(id);if(el)el.style.color=value;}
function showDiag(msg,info=false){
  let d=$('diag');
  if(!d){d=document.createElement('div');d.id='diag';d.className='diag';screenEl.appendChild(d)}
  d.textContent=msg;d.classList.toggle('info',info);d.classList.add('show');
}
function hideDiag(){const d=$('diag');if(d){d.classList.remove('show','info');d.textContent=''}}
const VISION_CDNS=['https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21','https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0','https://unpkg.com/@mediapipe/tasks-vision@1.5.0'];
const MODEL_URL='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
let handLandmarker=null, loadError='';
async function ensureHands(){
  if(handLandmarker)return true;
  for(const base of VISION_CDNS){
    try{
      const mod=await import(base+'/vision_bundle.mjs');
      const fileset=await mod.FilesetResolver.forVisionTasks(base+'/wasm');
      handLandmarker=await mod.HandLandmarker.createFromOptions(fileset,{
        baseOptions:{modelAssetPath:MODEL_URL,delegate:'CPU'},
        runningMode:'VIDEO',numHands:2,
        minHandDetectionConfidence:.55,minHandPresenceConfidence:.6,minTrackingConfidence:.5
      });
      return true;
    }catch(e){loadError=e.message||String(e)}
  }
  return false;
}
let stream=null,running=false,sending=false,raf=0,fxRaf=0,fxTimer=0,fxLast=0,lastVideoTime=-1,lastTs=0,stable='none',stableFrames=0,activePower='none',toastTimer=0,cooldowns={};
// Reject hands outside the usable camera range (at the frame edge, mostly cropped,
// or too far away to be a real hand) and require a few consistent frames.
function validHand(l){
  if(!l || l.length<21) return false;
  const palm=l[9];
  if(palm.x<0.05||palm.x>0.95||palm.y<0.05||palm.y>0.95) return false;
  let out=0,minX=1,maxX=0,minY=1,maxY=0;
  for(const p of l){
    minX=Math.min(minX,p.x);maxX=Math.max(maxX,p.x);
    minY=Math.min(minY,p.y);maxY=Math.max(maxY,p.y);
    if(p.x<-0.02||p.x>1.02||p.y<-0.02||p.y>1.02) out++;
  }
  if(out>2) return false;
  if(maxX-minX<0.055 || maxY-minY<0.055) return false;
  const palmSize=dist(l[0],palm);
  return palmSize>=0.045 && palmSize<=0.55;
}
let validFrames=0, emptyFrames=0, confirmedHands=[];
function filterHands(hands){
  const good=(hands||[]).filter(validHand);
  if(good.length){
    validFrames++;emptyFrames=0;
    if(validFrames>=3) confirmedHands=good;
  }else{
    validFrames=0;emptyFrames++;
    if(emptyFrames>=2) confirmedHands=[];
  }
  return confirmedHands;
}
let powerAnchor={x:0.5,y:0.5}, powerSize=1, powerRot=0;      // eased effect transform
let targetAnchor={x:0.5,y:0.5}, targetSize=1, targetRot=0;  // tracked target
let glowAnchor={x:0.5,y:0.5}, glowSize=1;                   // slower parallax aura
let smoothHands=[], rodState='idle', rodPrevTouch=false, rodPrevFist=false; // cleave blade state
const EASE=0.18, GLOW_EASE=0.06, LANDMARK_EASE=0.45;
const lerp=(a,b,t)=>a+(b-a)*t;
function lerpAngle(a,b,t){const d=((b-a+540)%360)-180;return a+d*t;}
function smoothLandmarks(found){
  if(!found.length){smoothHands=[];return []}
  if(smoothHands.length!==found.length){smoothHands=found.map(h=>h.map(p=>({x:p.x,y:p.y,z:p.z||0})));return smoothHands}
  const used=new Set();
  smoothHands=found.map(h=>{
    let best=-1,bd=Infinity;
    smoothHands.forEach((s,i)=>{
      if(used.has(i))return;
      const d=Math.hypot(h[9].x-s[9].x,h[9].y-s[9].y);
      if(d<bd){bd=d;best=i}
    });
    if(best>=0)used.add(best);
    const prev=best>=0?smoothHands[best]:h;
    return h.map((p,j)=>({x:lerp(prev[j].x,p.x,LANDMARK_EASE),y:lerp(prev[j].y,p.y,LANDMARK_EASE),z:lerp(prev[j].z||0,p.z||0,LANDMARK_EASE)}));
  });
  return smoothHands;
}
function setFxFromLandmarks(landmarksList, mode='single'){
  if(!landmarksList || !landmarksList.length){ resetFxTransform(); return; }
  let rawX,rawY,ang,size;
  if(mode==='two' && landmarksList.length>=2){
    const a=landmarksList[0][9], b=landmarksList[1][9];
    rawX=(a.x+b.x)/2; rawY=(a.y+b.y)/2;
    ang=Math.atan2(b.y-a.y,b.x-a.x)*180/Math.PI;
    size=clamp(0.75+Math.hypot(b.x-a.x,b.y-a.y)*1.8,0.7,1.9);
  } else {
    const l=landmarksList[0], palm=l[9], wrist=l[0];
    rawX=palm.x; rawY=palm.y;
    ang=clamp(Math.atan2(palm.y-wrist.y,palm.x-wrist.x)*180/Math.PI+90,-70,70);
    size=clamp(0.55+handSpread(l)*3.2,0.65,1.8);
  }
  // MediaPipe sees the unmirrored camera frame; the preview is CSS-mirrored.
  // Using raw X directly puts the effect opposite the hand you see on screen.
  targetAnchor={x:rawX,y:rawY};
  targetRot=ang; targetSize=size;
}
const POWER_CLASSES=['power-blue','power-red','power-purple','power-void','power-sukuna','power-dismantle','power-blackhole','power-blade'];
const POWER_INFO={
  blue:{type:'GOJO / LAPSE: BLUE',name:'Satoru Gojo — Cursed Technique Lapse: Blue',desc:'Attraction field active. Space collapses inward toward a singularity.',mode:'BLUE ACTIVE',toast:'BLUE',sub:'CURSED TECHNIQUE LAPSE',color:'#70a9ff'},
  red:{type:'GOJO / REVERSAL: RED',name:'Satoru Gojo — Cursed Technique Reversal: Red',desc:'Repulsive force unleashed. Divergence blasts outward.',mode:'RED ACTIVE',toast:'RED',sub:'CURSED TECHNIQUE REVERSAL',color:'#ff5d73'},
  purple:{type:'GOJO / HOLLOW PURPLE',name:'Satoru Gojo — Hollow Purple',desc:'Blue and Red collide into an imaginary mass that erases its path.',mode:'HOLLOW PURPLE',toast:'HOLLOW PURPLE',sub:'IMAGINARY TECHNIQUE',color:'#d28cff'},
  void:{type:'GOJO / DOMAIN EXPANSION',name:'Satoru Gojo — Unlimited Void',desc:'Both hands channel the Limitless. Infinite information floods the target.',mode:'DOMAIN: VOID',toast:'UNLIMITED VOID',sub:'DOMAIN EXPANSION',color:'#dbe6ff'},
  shrine:{type:'SUKUNA / MALEVOLENT SHRINE',name:'Ryomen Sukuna — Malevolent Shrine',desc:'The King of Curses opens his domain. Slashing energy fills the area.',mode:'SHRINE ACTIVE',toast:'MALEVOLENT SHRINE',sub:'CURSED TECHNIQUE',color:'#ff4a5f'},
  dismantle:{type:'SUKUNA / DISMANTLE',name:'Ryomen Sukuna — Dismantle',desc:'Invisible cuts sweep outward, severing everything in their path.',mode:'DISMANTLE',toast:'DISMANTLE',sub:'SLASHING TECHNIQUE',color:'#ff3a4f'},
  blackhole:{type:'ANOMALY / BLACK HOLE',name:'Black Hole — Singularity',desc:'Two open palms meet and collapse space into an event horizon.',mode:'SINGULARITY',toast:'BLACK HOLE',sub:'EVENT HORIZON',color:'#9fb0ff'},
  blade:{type:'SUKUNA / CLEAVE BLADE',name:'Ryomen Sukuna — Cleave Blade',desc:'A glowing cleave blade follows both open hands. Close both fists to dismiss it.',mode:'BLADE ACTIVE',toast:'CLEAVE BLADE',sub:'CONTROLLED SLASH',color:'#ff4a5f'},
  idle:{type:'JJK / STANDBY',name:'Jujutsu Kaisen — Technique Select',desc:'Pick a gesture to manifest a character technique. Use the guide below.',mode:'STANDBY',toast:'',sub:'',color:'#70a9ff'}
};
const GESTURE_POWER={index:'blue',two:'red',shrine:'shrine',purple:'purple',void:'void',dismantle:'dismantle',blackhole:'blackhole'};

function setStatus(text,on=false){
  setText('statusText',text);
  const dot=$('statusDot');
  if(dot){dot.style.background=on?'#88f0cc':'#73798a';dot.style.boxShadow=on?'0 0 12px #88f0cc':'none'}
  setText('cameraTag',on?'CAMERA LIVE':'CAMERA OFFLINE');
}
function dist(a,b){return Math.hypot(a.x-b.x,a.y-b.y,(a.z||0)-(b.z||0))}
function handAngle(l){ // roll angle of hand (radians) using wrist -> middle_mcp
  if(!l) return 0; const a=l[0], b=l[9]; return Math.atan2(b.y-a.y, b.x-a.x);
}
function handSpread(l){ // rough openness/size for scaling control
  if(!l) return 0.2; return dist(l[0], l[9]);
}
function clamp(v,min,max){return Math.max(min, Math.min(max,v));}
function applyFxTransform(){
  const layer=$('fxLayer'); if(!layer) return;
  powerAnchor.x=lerp(powerAnchor.x,targetAnchor.x,EASE);
  powerAnchor.y=lerp(powerAnchor.y,targetAnchor.y,EASE);
  powerSize=lerp(powerSize,targetSize,EASE);
  powerRot=lerpAngle(powerRot,targetRot,EASE);
  glowAnchor.x=lerp(glowAnchor.x,targetAnchor.x,GLOW_EASE);
  glowAnchor.y=lerp(glowAnchor.y,targetAnchor.y,GLOW_EASE);
  glowSize=lerp(glowSize,targetSize,GLOW_EASE);
  const rect=screenEl.getBoundingClientRect();
  const dx=(powerAnchor.x-0.5)*rect.width, dy=(powerAnchor.y-0.5)*rect.height;
  layer.style.setProperty('--px', dx.toFixed(1)+'px');
  layer.style.setProperty('--py', dy.toFixed(1)+'px');
  layer.style.setProperty('--ps', powerSize.toFixed(3));
  layer.style.setProperty('--pr', powerRot.toFixed(1)+'deg');
  const glow=$('handGlow');
  if(glow) glow.style.transform=`translate(calc(-50% + ${((glowAnchor.x-0.5)*rect.width).toFixed(1)}px),calc(-50% + ${((glowAnchor.y-0.5)*rect.height).toFixed(1)}px)) scale(${glowSize.toFixed(3)})`;
}
function resetFxTransform(){ targetAnchor={x:0.5,y:0.5}; targetSize=1; targetRot=0; applyFxTransform(); }
function animateFx(){
  if(!running)return;
  applyFxTransform();
  fxLast=Date.now();
  clearTimeout(fxTimer);
  fxRaf=requestAnimationFrame(()=>{fxRaf=0;animateFx()});
  fxTimer=setTimeout(()=>{
    if(running&&Date.now()-fxLast>=55){cancelAnimationFrame(fxRaf);fxRaf=0;animateFx()}
  },60);
}
function classify(l){
  if(!l) return 'none';
  const tips=[8,12,16,20],pips=[6,10,14,18];
  let ext=[false,false,false,false];
  for(let i=0;i<4;i++) ext[i]=l[tips[i]].y < l[pips[i]].y - 0.025;
  const [index,middle,ring,pinky]=ext;
  const count=ext.filter(Boolean).length;

  if(index && middle && !ring && !pinky) return 'two';           // Gojo Red / Domain on both hands
  if(!index && middle && ring && !pinky) return 'middleRing';    // Sukuna Malevolent Shrine
  if(index && !middle && !ring && !pinky) return 'index';        // Gojo Blue
  if(count>=4) return 'open';                                    // Dismantle / Black Hole
  if(count===0) return 'fist';                                   // cancel / blade control
  return 'other';
}

function clearPowers(){screenEl.classList.remove(...POWER_CLASSES)}
function releaseAll(msg){clearPowers();activePower='none';setPower('idle',{silent:true});if(msg)setText('activationRead',msg);resetFxTransform()}
function showToast(title,sub){
  $('toastTitle').textContent=title;$('toastSub').textContent=sub;
  $('toast').classList.add('show');clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$('toast').classList.remove('show'),1600);
}
function setPower(name,{silent=false}={}){
  if(name===activePower) return;
  clearPowers();
  activePower=name;
  const info=POWER_INFO[name]||POWER_INFO.idle;
  setText('powerType',info.type);
  setText('powerName',info.name);
  setText('powerDesc',info.desc);
  setText('mode',info.mode);
  setText('activationRead',name==='idle'?'Ready':(name==='purple'?'IMAGINARY MASS':name==='red'?'REVERSAL':'ACTIVE'));
  setColor('activationRead',info.color);
  document.documentElement.style.setProperty('--blue', info.color);
  document.documentElement.style.setProperty('--glow', info.color+'55');
  document.documentElement.style.setProperty('--glow-soft', info.color+'1a');
  const cls={blue:'power-blue',red:'power-red',purple:'power-purple',void:'power-void',shrine:'power-sukuna',dismantle:'power-dismantle',blackhole:'power-blackhole',blade:'power-blade'};
  if(cls[name]) screenEl.classList.add(cls[name]);
  if(!silent && name!=='idle') showToast(info.toast, info.sub);
}
function triggerBurst(name){
  // retrigger flash/ring animation by toggling a data attribute via class restart
  screenEl.classList.remove('bursting');
  void screenEl.offsetWidth;
  screenEl.classList.add('bursting');
  const now=Date.now();
  if(now-(cooldowns[name]||0) < 900) return false;
  cooldowns[name]=now;
  return true;
}
function activate(name){
  if(!triggerBurst(name)) { setPower(name,{silent:true}); return; }
  setPower(name);
}

function draw(results){
  canvas.width=video.videoWidth||640;canvas.height=video.videoHeight||480;
  ctx.clearRect(0,0,canvas.width,canvas.height);
  const raw=results.multiHandLandmarks||[];
  const found=smoothLandmarks(raw);  // smooth points for overlay and effects only
  const perHand = raw.map(classify); // detect from raw points so gestures stay crisp
  const n=raw.length;
  const bothOpen = n>=2 && perHand[0]==='open' && perHand[1]==='open';
  const bothTwo = n>=2 && perHand[0]==='two' && perHand[1]==='two';
  const bothFist = n>=2 && perHand[0]==='fist' && perHand[1]==='fist';
  const palmDist = n>=2 ? Math.hypot(raw[0][9].x-raw[1][9].x,raw[0][9].y-raw[1][9].y) : Infinity;
  const fistsTouching = bothFist && palmDist<0.18;

  // Cleave blade: touch both fists -> pull apart to summon -> both fists close to dismiss
  if(rodState==='active'){
    if(bothFist && !rodPrevFist){rodState='idle';releaseAll('Blade dismissed')}
  }else{
    if(rodState==='armed' && !bothFist) rodState='idle';
    if(fistsTouching && !rodPrevTouch && rodState==='idle') rodState='armed';
    if(rodState==='armed' && n>=2 && palmDist>0.28){rodState='active';activate('blade')}
  }
  rodPrevTouch=fistsTouching;
  rodPrevFist=bothFist;

  let gesture='none';
  if(rodState==='active') gesture='blade';
  else if(n>=2 && ((perHand[0]==='index'&&perHand[1]==='two')||(perHand[0]==='two'&&perHand[1]==='index')) && palmDist<0.42) gesture='purple';
  else if(bothTwo) gesture='void';
  else if(bothOpen && palmDist<0.30) gesture='blackhole';
  else if(bothOpen) gesture='dismantle';
  else if(perHand.includes('middleRing')) gesture='shrine';
  else if(n===0) gesture='none';
  else gesture=perHand[0];

  $('handRead').textContent=`${n} / 2`;
  $('handTag').textContent=n===0?'NO HAND':n===1?'1 HAND DETECTED':'2 HANDS DETECTED';
  const labels={index:'Index open (Gojo Blue)',two:'Index + middle (Gojo Red)',middleRing:'Middle + ring (Sukuna Shrine)',open:'Open palm',fist:'Fist (Release)',other:'Hand in view',none:'Waiting…',purple:'Blue + Red close (Hollow Purple)',void:'Both hands index + middle (Unlimited Void)',blackhole:'Both palms close (Black Hole)',dismantle:'Both palms apart (Dismantle)',shrine:'Middle + ring (Malevolent Shrine)',blade:'Cleave Blade (steer with open hands)'};
  $('gestureRead').textContent=labels[gesture]||'Hand in view';

  const palette = (g) => ({
    blue:['#dff2ff','#8ec8ff','rgba(120,185,255,.85)','#4aa6ff'],
    red:['#ffd8de','#ff6a7e','rgba(255,120,140,.9)','#ff4d6a'],
    purple:['#f2d9ff','#c77dff','rgba(214,150,255,.9)','#c86dff'],
    sukuna:['#ffd7da','#ff5a6a','rgba(255,110,120,.92)','#ff3a4f'],
    void:['#f2f5ff','#d0d9ff','rgba(210,220,255,.92)','#dbe6ff'],
    blackhole:['#f4f6ff','#b9c6ff','rgba(180,196,255,.9)','#8fa4ff'],
  }[g] || ['#dff2ff','#8ec8ff','rgba(120,185,255,.85)','#4aa6ff']);

  const handColorKey = (g) => {
    if(gesture==='purple' || gesture==='blackhole') return gesture;
    if(gesture==='void') return 'void';
    if(['shrine','dismantle','blade'].includes(gesture)) return 'sukuna';
    if(g==='index') return 'blue';
    if(g==='two' || g==='middleRing' || g==='fist') return 'red';
    return 'blue';
  };

  found.forEach((hand, idx) => {
    const g = perHand[idx] || 'other';
    const key = handColorKey(g);
    const [c0,c1,stroke,glow] = palette(key);
    const links=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
    ctx.lineWidth=3;ctx.strokeStyle=stroke;ctx.shadowColor=glow;ctx.shadowBlur=12;
    for(const [a,b] of links){ctx.beginPath();ctx.moveTo(hand[a].x*canvas.width,hand[a].y*canvas.height);ctx.lineTo(hand[b].x*canvas.width,hand[b].y*canvas.height);ctx.stroke()}
    ctx.shadowBlur=0;
    for(const [i,p] of hand.entries()){
      const core = [4,8,12,16,20].includes(i);
      ctx.beginPath();ctx.arc(p.x*canvas.width,p.y*canvas.height,core?5:3.5,0,Math.PI*2);
      ctx.fillStyle=core?c0:c1;ctx.fill();
    }
    // palm core glow for active gestures
    if(['index','two','middleRing','open'].includes(g) || ['purple','void','shrine','dismantle','blackhole','blade'].includes(gesture)){
      const palm = hand[9];
      const cx=palm.x*canvas.width, cy=palm.y*canvas.height;
      const r = (['purple','void','blackhole'].includes(gesture))?58:(g==='index'?30:46);
      const grad=ctx.createRadialGradient(cx,cy,0,cx,cy,r);
      if(key==='blackhole'){
        grad.addColorStop(0,'rgba(5,3,15,.98)');grad.addColorStop(.28,'rgba(26,11,58,.9)');grad.addColorStop(.5,'rgba(143,77,255,.55)');grad.addColorStop(1,'rgba(90,42,216,0)');
      } else if(key==='purple' || key==='void'){
        grad.addColorStop(0,'rgba(255,245,255,.98)');grad.addColorStop(.22,'rgba(220,150,255,.85)');grad.addColorStop(.5,'rgba(120,60,255,.35)');grad.addColorStop(1,'rgba(120,60,255,0)');
      } else if(key==='red' || key==='sukuna'){
        grad.addColorStop(0,'rgba(255,242,240,.96)');grad.addColorStop(.25,'rgba(255,120,120,.78)');grad.addColorStop(.55,'rgba(190,30,40,.3)');grad.addColorStop(1,'rgba(190,30,40,0)');
      } else {
        grad.addColorStop(0,'rgba(235,248,255,.95)');grad.addColorStop(.25,'rgba(120,190,255,.75)');grad.addColorStop(.55,'rgba(40,100,255,.28)');grad.addColorStop(1,'rgba(40,100,255,0)');
      }
      ctx.fillStyle=grad;ctx.beginPath();ctx.arc(cx,cy,r,0,Math.PI*2);ctx.fill();
      ctx.strokeStyle=stroke;ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(cx,cy,(r*0.62) + Math.sin(Date.now()/120)*3,0,Math.PI*2);ctx.stroke();
    }
  });

  // merged core for two-hand techniques
  if(found.length>=2 && ['purple','void','blackhole','blade'].includes(gesture)){
    const a=found[0][9], b=found[1][9];
    const cx=((a.x+b.x)/2)*canvas.width, cy=((a.y+b.y)/2)*canvas.height;
    const g=ctx.createRadialGradient(cx,cy,0,cx,cy,95);
    if(gesture==='purple'){ g.addColorStop(0,'#fff8ff'); g.addColorStop(.18,'rgba(235,170,255,.95)'); g.addColorStop(.45,'rgba(150,70,255,.45)'); g.addColorStop(1,'rgba(70,30,180,0)'); }
    else if(gesture==='void'){ g.addColorStop(0,'#ffffff'); g.addColorStop(.2,'rgba(225,235,255,.9)'); g.addColorStop(.45,'rgba(120,140,220,.35)'); g.addColorStop(1,'rgba(20,25,60,0)'); }
    else if(gesture==='blackhole'){ g.addColorStop(0,'#04020c'); g.addColorStop(.2,'rgba(26,11,58,.95)'); g.addColorStop(.48,'rgba(143,77,255,.45)'); g.addColorStop(1,'rgba(90,42,216,0)'); }
    else { g.addColorStop(0,'#fff0f2'); g.addColorStop(.2,'rgba(255,90,110,.9)'); g.addColorStop(.45,'rgba(190,20,50,.4)'); g.addColorStop(1,'rgba(100,10,30,0)'); }
    ctx.fillStyle=g;ctx.beginPath();ctx.arc(cx,cy,95,0,Math.PI*2);ctx.fill();
    ctx.strokeStyle='rgba(255,255,255,.75)';ctx.lineWidth=2;ctx.beginPath();ctx.arc(cx,cy,52+Math.sin(Date.now()/100)*5,0,Math.PI*2);ctx.stroke();
  }

  // posture control: move/rotate/scale effect based on hand posture (applies to all powers)
  const twoHandGesture = ['purple','void','blackhole','blade'].includes(gesture);
  if(found.length>=2 && twoHandGesture){ setFxFromLandmarks(found,'two'); }
  else if(found.length>=1 && gesture!=='none'){ setFxFromLandmarks([found[0]],'single'); }
  else { resetFxTransform(); }

  if(gesture===stable) stableFrames++; else {stable=gesture; stableFrames=1;}
  // require a short hold to avoid flicker
  if(stableFrames===8){
    if(gesture==='fist' && rodState!=='active') releaseAll('Released');
    else if(GESTURE_POWER[gesture]) activate(GESTURE_POWER[gesture]);
  }
  // release to idle when no hands
  if(gesture==='none' && stableFrames===12 && rodState!=='active' && activePower!=='none'){ releaseAll('Released'); }
}

async function loop(){
  if(!running)return;
  if(video.readyState>=2&&video.videoWidth>0&&!sending){
    sending=true;
    try{
      const ts=Math.max(performance.now(),lastTs+1);lastTs=ts;
      const res=handLandmarker.detectForVideo(video,ts);
      draw({multiHandLandmarks:filterHands(res.landmarks)});
    }catch(e){showDiag('Hand tracking failed: '+(e.message||e));console.error(e)}
    finally{sending=false}
  }
  raf=setTimeout(loop,30);
}
async function start(){
  try{
    $('startBtn').disabled=true;
    showDiag('Loading hand tracking model… (first load may take a moment)',true);
    if(!await ensureHands())throw new Error('Hand model could not load ('+loadError+'). Check your internet connection and reload.');
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('Camera unavailable: open this page over HTTPS or localhost (use serve_local.py on your phone).');
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:640},height:{ideal:480},frameRate:{ideal:30}},audio:false});
    video.srcObject=stream;await video.play();
    running=true;screenEl.classList.add('active');
    $('cameraTag').textContent='CAMERA LIVE';$('stopBtn').disabled=false;
    hideDiag();setStatus('Hand tracking is on (2 hands)',true);setText('activationRead','Ready');loop();animateFx();
  }catch(e){
    const msg=e.name==='NotAllowedError'?'Camera permission was denied':e.message||'Could not start camera';
    setStatus(msg,false);showDiag(msg);setText('activationRead','Check camera');console.error(e);
    $('startBtn').disabled=false;
  }
}
function stop(){
  running=false;sending=false;lastVideoTime=-1;hideDiag();clearTimeout(raf);cancelAnimationFrame(fxRaf);clearTimeout(fxTimer);fxRaf=0;
  if(stream)stream.getTracks().forEach(t=>t.stop());
  stream=null;video.srcObject=null;ctx.clearRect(0,0,canvas.width,canvas.height);
  clearPowers();activePower='none';stable='none';stableFrames=0;smoothHands=[];
  validFrames=0;emptyFrames=0;confirmedHands=[];
  rodState='idle';rodPrevTouch=false;rodPrevFist=false;
  powerAnchor={x:0.5,y:0.5};targetAnchor={x:0.5,y:0.5};glowAnchor={x:0.5,y:0.5};
  powerSize=1;targetSize=1;glowSize=1;powerRot=0;targetRot=0;
  applyFxTransform();
  screenEl.classList.remove('active','bursting');
  $('toast').classList.remove('show');
  $('cameraTag').textContent='CAMERA OFFLINE';$('handTag').textContent='NO HAND';
  $('startBtn').disabled=false;$('stopBtn').disabled=true;
  $('gestureRead').textContent='Waiting…';$('handRead').textContent='0 / 2';
  setText('activationRead','Ready');setColor('activationRead','var(--blue)');
  document.documentElement.style.setProperty('--blue','#70a9ff');
  document.documentElement.style.setProperty('--glow','#9ac8ff55');
  document.documentElement.style.setProperty('--glow-soft','#4a7dff1a');
  setPower('idle',{silent:true});setStatus('Camera is off');
}
$('startBtn').addEventListener('click',start);$('stopBtn').addEventListener('click',stop);window.addEventListener('beforeunload',stop);

