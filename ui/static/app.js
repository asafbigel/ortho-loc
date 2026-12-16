const $=id=>document.getElementById(id);
let META,X0,Y1,map,scanPts=null,pose=null,gt=null,prior=null,heat=null,layersOn={},marks=L.layerGroup(),qlayer=L.layerGroup(),batchLayer=L.layerGroup(),priorRect=null,lastTs=null,clickMode=null,scoreT=0;
const S=8; // metres per CRS unit (z0 = 8 m/px at 256 tiles, native z6 = 0.125 m)
const ll=(x,y)=>L.latLng(-(Y1-y)/S,(x-X0)/S), xy=p=>[p.lng*S+X0, Y1+p.lat*S];
const deg=r=>r*180/Math.PI, rad=d=>d*Math.PI/180;
async function J(u,b){const r=await fetch(u,b?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}:{});if(!r.ok)throw new Error(await r.text());return r.json()}
async function init(){
 META=await J('/api/meta');[X0,,,Y1]=META.bbox;
 map=L.map('map',{crs:L.CRS.Simple,minZoom:0,maxZoom:9,zoomSnap:0.25,attributionControl:false});
 L.tileLayer('/tiles/{z}/{x}/{y}.jpg',{maxNativeZoom:6,maxZoom:9,tileSize:256,noWrap:true,bounds:L.latLngBounds(ll(META.bbox[0],META.bbox[1]),ll(META.bbox[2],META.bbox[3]))}).addTo(map);
 map.fitBounds(L.latLngBounds(ll(META.bbox[0],META.bbox[1]),ll(META.bbox[2],META.bbox[3])));
 marks.addTo(map);qlayer.addTo(map);batchLayer.addTo(map);
 pose=L.marker([0,0],{draggable:true,icon:L.divIcon({className:'',html:'<div style="width:14px;height:14px;border-radius:50%;background:#a020f0;border:2px solid #fff;margin:-9px 0 0 -9px"></div>'})}).addTo(map);
 pose.on('drag',()=>{draw();liveScore()});
 map.on('move zoom resize',draw);
 map.on('click',e=>{if(clickMode==='prior'){const [x,y]=xy(e.latlng);$('px').value=x.toFixed(1);$('py').value=y.toFixed(1);clickMode=null;drawPrior()}});
 ['px','py','prad'].forEach(i=>$(i).onchange=drawPrior);
 $('split').onchange=fillTs;$('ts').onchange=()=>loadScan($('ts').value,true);
 $('rnd').onclick=randomTrial;$('togt').onclick=()=>{setPose(gt[0],gt[1],deg(gt[2]))};
 $('setprior').onclick=()=>{clickMode='prior'};$('run').onclick=()=>runLoc();$('refine').onclick=refine;$('brun').onclick=runBatch;
 $('myaw').oninput=()=>{pose.yaw=+$('myaw').value;draw();liveScore()};
 $('showheat').onchange=()=>{if(heat){$('showheat').checked?heat.addTo(map):heat.remove()}};
 $('showq').onchange=()=>{$('showq').checked?qlayer.addTo(map):qlayer.remove()};
 document.querySelectorAll('.ov').forEach(c=>c.onchange=()=>{const n=c.value;if(c.checked){layersOn[n]=L.imageOverlay('/overlay/'+n,L.latLngBounds(ll(META.bbox[0],META.bbox[1]),ll(META.bbox[2],META.bbox[3])),{opacity:.7}).addTo(map)}else{layersOn[n].remove()}});
 document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;const st=e.shiftKey?0.2:2;if(e.key.toLowerCase()==='q'){pose.yaw+=st}else if(e.key.toLowerCase()==='e'){pose.yaw-=st}else return;$('myaw').value=wrap(pose.yaw);draw();liveScore()});
 window.addEventListener('resize',draw);
 fillTs();
}
const wrap=d=>((d+180)%360+360)%360-180;
function fillTs(){const s=$('split').value;$('ts').innerHTML=META.queries[s].map(q=>`<option>${q.ts}</option>`).join('');qlayer.clearLayers();
 META.queries[s].forEach(q=>L.circleMarker(ll(q.x,q.y),{radius:2,color:'#fff',weight:1,fillOpacity:.6}).addTo(qlayer).on('click',()=>{$('ts').value=q.ts;loadScan(q.ts,true)}));
 loadScan(META.queries[s][0].ts,true)}
async function loadScan(ts,place){const s=$('split').value;const d=await J(`/api/scan/${s}/${ts}`);scanPts=d;gt=d.gt;lastTs=ts;$('ts').value=ts;
 marks.clearLayers();L.circleMarker(ll(gt[0],gt[1]),{radius:6,color:'#0c0',weight:3,fill:false}).addTo(marks).bindTooltip('GT');
 if(place){setPose(gt[0],gt[1],deg(gt[2]));$('px').value=gt[0].toFixed(1);$('py').value=gt[1].toFixed(1);$('pyaw').value=deg(gt[2]).toFixed(1);drawPrior();map.setView(ll(gt[0],gt[1]),5)}}
function setPose(x,y,yawd){pose.setLatLng(ll(x,y));pose.yaw=yawd;$('myaw').value=wrap(yawd);draw();liveScore()}
function drawPrior(){const x=+$('px').value,y=+$('py').value,r=+$('prad').value;if(priorRect)priorRect.remove();priorRect=L.rectangle([ll(x-r,y-r),ll(x+r,y+r)],{color:'#2b7cff',weight:2,fill:false,dashArray:'5 4',interactive:false}).addTo(map)}
function draw(){const c=$('scan'),w=c.clientWidth,h=c.clientHeight;c.width=w;c.height=h;const g=c.getContext('2d');if(!scanPts||!pose)return;
 const [px,py]=xy(pose.getLatLng()),a=rad(pose.yaw),ca=Math.cos(a),sa=Math.sin(a);const o=map.latLngToContainerPoint(ll(px,py));const z=map.latLngToContainerPoint(ll(px+1,py)).x-o.x; // px per metre
 const cols=['rgba(230,230,230,.35)','rgba(255,204,0,.8)','rgba(255,59,48,.9)','rgba(0,229,255,.9)'];const sz=Math.max(1.5,Math.min(4,z*0.25));
 const P=scanPts.xy,C=scanPts.cat;for(let k=0;k<4;k++){g.fillStyle=cols[k];for(let i=0;i<C.length;i++){if(C[i]!==k)continue;const x=P[2*i],y=P[2*i+1];const wx=ca*x-sa*y,wy=sa*x+ca*y;g.fillRect(o.x+wx*z-sz/2,o.y-wy*z-sz/2,sz,sz)}}
 g.strokeStyle='#a020f0';g.lineWidth=2;g.beginPath();g.moveTo(o.x,o.y);g.lineTo(o.x+ca*6*z,o.y-sa*6*z);g.stroke();
 g.strokeStyle='rgba(160,32,240,.5)';g.beginPath();g.arc(o.x,o.y,40*z,0,7);g.stroke()}
async function liveScore(){const now=Date.now();if(now-scoreT<80)return;scoreT=now;const [x,y]=xy(pose.getLatLng());
 const d=await J('/api/score',{split:$('split').value,ts:lastTs,x,y,yaw_deg:pose.yaw});
 $('minfo').textContent=`pose x=${x.toFixed(2)} y=${y.toFixed(2)} yaw=${wrap(pose.yaw).toFixed(1)}°\nscore=${d.score.toFixed(1)} (free ${d.per_channel.free.toFixed(0)}, high ${d.per_channel.high.toFixed(0)}, mark ${d.per_channel.mark.toFixed(0)})\nvs GT: ${d.err_m.toFixed(2)} m, ${d.err_deg.toFixed(1)}°`}
function priorObj(){return{x:+$('px').value,y:+$('py').value,radius:+$('prad').value,yaw_deg:+$('pyaw').value,yaw_range_deg:+$('pyr').value}}
async function runLoc(pr){pr=pr||priorObj();$('info').textContent='running...';
 const d=await J('/api/localize',{split:$('split').value,ts:lastTs,prior:pr,coarse_res:+$('cres').value});show(d);return d}
function show(d){if(heat)heat.remove();if(d.heat){const b=d.heat.bounds;heat=L.imageOverlay(d.heat.png,L.latLngBounds(ll(b[0],b[1]),ll(b[2],b[3])),{opacity:.75,interactive:false});if($('showheat').checked)heat.addTo(map)}
 marks.eachLayer(l=>{if(l.options.est)marks.removeLayer(l)});
 d.candidates.forEach((c,i)=>{if(i)L.circleMarker(ll(c.x,c.y),{radius:5,color:'#ff8c00',weight:2,est:1}).addTo(marks).bindTooltip(`#${i+1} score ${c.score.toFixed(1)} err ${c.err_m.toFixed(1)}m`)});
 L.circleMarker(ll(d.pose.x,d.pose.y),{radius:6,color:'#f00',weight:3,est:1}).addTo(marks).bindTooltip('estimate');
 setPose(d.pose.x,d.pose.y,d.pose.yaw_deg);
 $('info').innerHTML=`<span class="${d.ok?'ok':'bad'}">err ${d.err_m.toFixed(2)} m, ${d.err_deg.toFixed(2)}°  ${d.ok?'✓':'✗'}</span>\nscore ${d.score.toFixed(1)}  margin ${d.margin.toFixed(1)}\ntime ${(d.t_s*1000).toFixed(0)} ms (${META.device})\ncandidates: `+d.candidates.map(c=>c.err_m.toFixed(1)+'m').join(', ');
 const cv=$('yawc'),g=cv.getContext('2d');cv.width=cv.clientWidth;cv.height=cv.clientHeight;if(d.yaw_profile){const p=d.yaw_profile,mn=Math.min(...p.score),mx=Math.max(...p.score);g.strokeStyle='#36c';g.beginPath();p.score.forEach((s,i)=>{const X=i/(p.score.length-1)*cv.width,Y=cv.height-4-(s-mn)/(mx-mn+1e-9)*(cv.height-14);i?g.lineTo(X,Y):g.moveTo(X,Y)});g.stroke();g.fillStyle='#333';g.fillText(`yaw profile ${p.yaw_deg[0].toFixed(0)}°..${p.yaw_deg.at(-1).toFixed(0)}°`,4,10)}}
async function refine(){const [x,y]=xy(pose.getLatLng());await runLoc({x,y,radius:3,yaw_deg:pose.yaw,yaw_range_deg:3})}
function randomTrial(){const qs=META.queries[$('split').value],q=qs[Math.floor(Math.random()*qs.length)];const e=+$('nerr').value,ye=+$('nyaw').value;
 loadScan(q.ts,false).then(()=>{const u=()=>Math.random()*2-1;$('px').value=(q.x+u()*e).toFixed(1);$('py').value=(q.y+u()*e).toFixed(1);$('pyaw').value=(deg(q.yaw)+u()*ye).toFixed(1);drawPrior();
  setPose(+$('px').value,+$('py').value,+$('pyaw').value);map.setView(ll(q.x,q.y),4.5);runLoc()})}
async function runBatch(){$('bsum').textContent='running...';batchLayer.clearLayers();
 const d=await J('/api/batch',{split:$('split').value,n:+$('bn').value,seed:+$('bseed').value,ts:$('bfix').checked?lastTs:null,pos_err:+$('nerr').value,radius:+$('prad').value,yaw_err:+$('nyaw').value,yaw_range:+$('pyr').value,coarse_res:+$('cres').value});
 const s=d.summary;$('bsum').innerHTML=`<b>${s.ok_1m5}/${s.n}</b> &lt;1m/5° · ${s.ok_2m5}/${s.n} &lt;2m · gross ${s.gross} · median ${s.median_err_m.toFixed(2)} m · ${(s.median_t_s*1000).toFixed(0)} ms/scan`;
 $('btab').innerHTML=d.rows.map(r=>`<tr data-i="${r.i}" class="${r.ok?'ok':'bad'}"><td>${r.i}</td><td>${r.ts.slice(-6)}</td><td>${r.err_m.toFixed(2)}</td><td>${r.err_deg.toFixed(1)}</td><td>${r.margin.toFixed(1)}</td><td>${r.t_s.toFixed(2)}</td></tr>`).join('');
 d.rows.forEach(r=>{L.polyline([ll(r.gt.x,r.gt.y),ll(r.pose.x,r.pose.y)],{color:r.ok?'#0c0':'#f00',weight:2}).addTo(batchLayer);L.circleMarker(ll(r.pose.x,r.pose.y),{radius:3,color:r.ok?'#0c0':'#f00'}).addTo(batchLayer)});
 document.querySelectorAll('#btab tr').forEach(tr=>tr.onclick=async()=>{document.querySelectorAll('#btab tr').forEach(t=>t.classList.remove('sel'));tr.classList.add('sel');const r=d.rows[+tr.dataset.i];
  await loadScan(r.ts,false);const p=r.prior;$('px').value=p.x.toFixed(1);$('py').value=p.y.toFixed(1);$('prad').value=p.radius;$('pyaw').value=p.yaw_deg.toFixed(1);$('pyr').value=p.yaw_range_deg;drawPrior();map.setView(ll(r.gt.x,r.gt.y),4.5);runLoc(p)})}
init();
