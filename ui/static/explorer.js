// Ortho-Loc explorer. The prior ("hypothesis") is the single source of truth for the search grid:
// every localize call sends the prior fields, and every way of moving the hypothesis (⊕ drag, map click,
// field edit, linked scan drag / Q-E rotation) writes those fields first.
const $=id=>document.getElementById(id);
const S=8; // metres per CRS unit (z0 = 8 m/px at 256 tiles, native z6 = 0.125 m)
let VAR=null,batchRun=null,META,FR,X0,Y1,map,scanPts=null,pose=null,gt=null,lastTs=null,list=[],cur=0,clickMode=null;
let heat=null,mapWin=null,layersOn={},last=null,stale=false,runSeq=0,loadSeq=0,priorRect=null,priorHandle=null,autoT=0,batchData=null;
const G={marks:L.layerGroup(),cand:L.layerGroup(),fine:L.layerGroup(),gtline:L.layerGroup(),ndt:L.layerGroup(),q:L.layerGroup(),traj:L.layerGroup(),batch:L.layerGroup()};
const vis={scan:true,mapwin:false,heat:true,cand:true,fine:true,gtline:true,ndt:true};
const ll=(x,y)=>L.latLng(-(Y1-y)/S,(x-X0)/S), xy=p=>[p.lng*S+X0, Y1+p.lat*S];
const deg=r=>r*180/Math.PI, rad=d=>d*Math.PI/180, wrap=d=>((d+180)%360+360)%360-180;
const bnds=b=>L.latLngBounds(ll(b[0],b[1]),ll(b[2],b[3]));
// success criterion (user-selectable, client-side: applies to single runs, candidates and batch statistics)
const TH=Object.assign({m:1,deg:5,gross:5},JSON.parse(localStorage.getItem('ol_th')||'{}'));
const isOk=(m,d)=>m<TH.m&&d<TH.deg;
const thTxt=()=>`<${TH.m} m${TH.deg<180?'/'+TH.deg+'°':''}`;
// fft=true: statistics of the FFT-only result of a batch that ran with NDT (rows keep fft_err_m / fft_err_deg)
function batchStats(run,fft){const em=r=>fft?r.fft_err_m:r.err_m,ed=r=>fft?r.fft_err_deg:r.err_deg,rows=run.rows,n=rows.length,E=rows.map(em).sort((a,b)=>a-b);
 return {ok_th:rows.filter(r=>isOk(em(r),ed(r))).length,ok_loose:rows.filter(r=>em(r)<2*TH.m&&ed(r)<TH.deg).length,gross_th:rows.filter(r=>em(r)>TH.gross).length,median_m:E.length?E[Math.floor((n-1)/2)]:0}}
const hasNdt=run=>run.rows.length&&run.rows[0].fft_err_m!=null;
const f=(v,n=2)=>v==null||!isFinite(v)?'–':(+v).toFixed(n);
const SPN=['train','val'], SPC=['#3b82f6','#f59e0b'];
const unb64=(s,T)=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return new T(u.buffer)};

// ---------- status, errors ----------
const jobs=new Map();
function busy(key,msg){if(msg)jobs.set(key,msg);else jobs.delete(key);const m=[...jobs.values()];$('spin').classList.toggle('on',m.length>0);$('stxt').textContent=m.length?m.at(-1):'מוכן'}
function toast(msg,kind='err'){const t=document.createElement('div');t.className='toast '+kind;t.textContent=msg;t.onclick=()=>t.remove();$('toasts').appendChild(t);setTimeout(()=>t.remove(),kind==='err'?9000:3500)}
const STATIC=!!window.ORTHO_STATIC,BASE=window.ORTHO_BASE||'';
const AREA=new URLSearchParams(location.search).get('area')||(STATIC?window.ORTHO_DEFAULT_AREA:'')||'';
const dataUrl=(a,p)=>`${BASE}data/${a}/${p}`;
// static demo: every /api call is answered from files precomputed by tools/export_static_demo.py
async function SJ(u,b){const get=async p=>{const r=await fetch(dataUrl(AREA,p));if(!r.ok)throw new Error(`אין נתון מחושב מראש לבקשה זו (${p}, ${r.status})`);return r.json()};
 const path=u.split('?')[0],id=path.split('/').pop();
 if(path==='/api/meta')return get('meta.json');if(path==='/api/variants')return get('variants.json');
 if(path.startsWith('/api/scan/'))return get(`scan/${id}.json`);if(path.startsWith('/api/bev/'))return get(`bev/${id}.json`);
 if(path==='/api/localize'){const k=FR.ts.indexOf(b.ts),st=META.static.step,n=META.static.n,sn=v=>Math.max(-n,Math.min(n,Math.round(v/st)));
  const ix=sn(b.prior.x-FR.x[k]),iy=sn(b.prior.y-FR.y[k]),d=await get(`loc/${b.ts}_${ix}_${iy}.json`);d.snapped={dx:ix*st,dy:iy*st};return d}
 throw new Error('פעולה זו דורשת שרת חי (Codespaces או הרצה מקומית)')}
const withArea=u=>AREA&&u.startsWith('/api/')?u+(u.includes('?')?'&':'?')+'area='+encodeURIComponent(AREA):u;
async function J(u,b){if(STATIC)return SJ(u,b);if(b&&AREA&&b.area===undefined)b={...b,area:AREA};u=withArea(u);const r=await fetch(u,b?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}:{});
 if(!r.ok){let t=await r.text();try{const j=JSON.parse(t);t=typeof j.detail==='string'?j.detail:JSON.stringify(j.detail)}catch(e){}
  throw new Error(`${r.status}${r.status===403?' (חסום לפי הפרוטוקול)':''}: ${t}`)}return r.json()}
function setStage(id,state,body,meta){const e=$('st-'+id);if(!e)return;e.dataset.state=state;if(body!==undefined)e.querySelector('.sb').innerHTML=body;if(meta!==undefined)e.querySelector('em').textContent=meta;
 const p=document.querySelector(`.pill[data-st=${id}]`);if(p)p.dataset.state=state}
const RES_ST=['map','coarse','cand','fine','score','ndt','gt'];

// ---------- init ----------
const LEARN_HE={'fine-tuned':'אומן (fine-tuned)','partial':'למידה חלקית','pretrained-frozen':'מקורי, קפוא','none':'בלי למידה'};
const VDESC={oem:'OpenEarthMap SegFormer (מאומן מראש על 44 מדינות, בלי אימון על טורונטו/מינכן) במקום ה-UNet; אותן שכבות גאומטריות ואותה סריקה.',
 oemsem3:'OEM בצד התצ"א + מודל LiDAR מאומן מראש בצד הסריקה. FFT רב-ערוצי משוקלל: פנוי | מבנה (גג מורחב 1.75 m מול קירות) | עץ (צמרת מול גזע).',
 oemsem5:'כמו oemsem3 אבל הקרקע מפוצלת לכביש / מדרכה / צמחייה נמוכה.',
 oemsem53:'היברידי: חיפוש coarse עם 5 ערוצים (כביש|מדרכה|צמחייה נמוכה|מבנה|עץ; פחות gross), עידון fine עם 3 ערוצים (פנוי|מבנה|עץ; דיוק). נבחר אחרי צפייה בתוצאות val.',
 segsem3:'שכבות ה-UNet הקיים + סגמנטציית LiDAR בלבד (בידוד תרומת צד ה-LiDAR).',
 als:'Oracle: שכבות מ-ALS (ללא שגיאת סגמנטציית תצ"א). לבידוד מקור השגיאה בלבד.',
 alssem3:'Oracle: שכבות ALS + סגמנטציית LiDAR. מבודד את שגיאת סגמנטציית ה-LiDAR וה-matcher.',
 seg:'UNet (ResNet34) שעבר fine-tuning על תוויות ALS של train. זה המודל של ה-pipeline.',
 vec:'בניינים מקובץ קווי המתאר של העיר; עצים מה-UNet המאומן (P_tall).',
 imagenet:'ResNet34 המקורי של torchvision (ImageNet), קפוא — בלי צעד אימון. תכונות layer1+2 → k-means (על train) → לכל אשכול שבר הבניינים מקווי המתאר. אין תוויות ALS.',
 noml:'בלי שום למידה: בניינים מקווי המתאר של העיר בלבד, בלי עצים.'};
function dev(){return $('rdev').value||META.resources?.default_device||'cuda'}
function thr(){const n=+$('thr').value;return n>0?Math.round(n):null}
function devlabel(d){return d==='cuda'?'GPU':'CPU'}
function rlabel(r){return `${r.variant} · ${devlabel(r.device||META.resources?.default_device)}${(r.device==='cpu')?` ×${r.threads}`:''}${hasNdt(r)?' + NDT':''}`}
function showRinfo(){const R=META.resources;if(!R){$('rinfo').textContent='';return}
 $('rinfo').innerHTML=`GPU: <b>${R.gpu?R.gpu.name+' ('+R.gpu.mem_gb+' GB)':'אין'}</b> · CPU: <b>${R.cpu_count}</b> ליבות לוגיות · ברירת מחדל ${R.default_threads} threads · torch ${R.torch}. threads משפיע בעיקר על CPU; ב-GPU רוב החישוב על הכרטיס.`}
// ---------- Street View (Google) ----------
let svPick=null,svMark=null,svLast=null,svT=null;
function toLL(x,y){const g=META.geo;return g?[g.lat[0]*x+g.lat[1]*y+g.lat[2],g.lon[0]*x+g.lon[1]*y+g.lon[2]]:null}
function svPoint(){const s=$('svsrc').value;let x,y,yaw=pose?.yaw??0;
 if(s==='prior'){const p=priorObj();x=p.x;y=p.y;yaw=p.yaw_deg}else if(s==='pick'&&svPick){[x,y]=svPick;yaw=svPick[2]??yaw}else if(pose){[x,y]=xy(pose.getLatLng())}else return null;
 const g=toLL(x,y);if(!g)return null;const hdg=(((90-yaw)%360)+360)%360;return {x,y,lat:g[0],lon:g[1],hdg:$('svhead').checked?hdg:0}}
const r7=v=>v.toFixed(7);
function svUrls(p){return {
 tab:`https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${r7(p.lat)},${r7(p.lon)}&heading=${p.hdg.toFixed(0)}&pitch=0&fov=90`,
 map:`https://www.google.com/maps/@?api=1&map_action=map&center=${r7(p.lat)},${r7(p.lon)}&zoom=20&basemap=satellite`,
 embed:`https://www.google.com/maps/embed?origin=mfe&pb=!6m7!1m6!2m2!1d${r7(p.lat)}!2d${r7(p.lon)}!3f${p.hdg.toFixed(0)}!4f0!5f0.8`}}
function svUpdate(force){const p=svPoint();if(!p){$('svinfo').textContent='אין נקודה (בחרו סריקה או נקודה במפה).';return}
 $('svinfo').innerHTML=`<span class="ltr">${r7(p.lat)}, ${r7(p.lon)}</span> · heading ${p.hdg.toFixed(0)}° · local ${f(p.x,1)}, ${f(p.y,1)}`;
 if(!svMark){svMark=L.layerGroup().addTo(map)}svMark.clearLayers();
 const c=ll(p.x,p.y),a=(90-p.hdg)*Math.PI/180;L.circleMarker(c,{radius:6,color:'#111',weight:2,fillColor:'#facc15',fillOpacity:1,interactive:false}).addTo(svMark);
 if($('svhead').checked)L.polyline([c,ll(p.x+8*Math.cos(a),p.y+8*Math.sin(a))],{color:'#facc15',weight:3,interactive:false}).addTo(svMark);
 if($('svbox').hidden)return;if(!force&&!$('svfollow').checked)return;
 if(!force&&svLast&&Math.hypot(p.x-svLast.x,p.y-svLast.y)<2&&Math.abs(((p.hdg-svLast.hdg+540)%360)-180)<5)return;
 clearTimeout(svT);svT=setTimeout(()=>{svLast=p;$('svframe').src=svUrls(p).embed;$('svcap').textContent=`${p.lat.toFixed(5)}, ${p.lon.toFixed(5)} · ${p.hdg.toFixed(0)}°`},force?0:500)}
function svToggle(on){const b=$('svbox');b.hidden=on===undefined?!b.hidden:!on;$('svlive').classList.toggle('armed',!b.hidden);if(!b.hidden)svUpdate(true)}
function svOpen(kind){const p=svPoint();if(!p){toast('אין נקודה','info');return}window.open(svUrls(p)[kind],'_blank','noopener')}
function variant(){return $('variant').value||META.variant}
function vlabel(v){return VAR?.variants?.[v]?.label||v}
function vbadge(v){const l=VAR?.variants?.[v]?.learning||'?';return `<span class="lbadge ${l}">${LEARN_HE[l]||l}</span>`}
let SCAND=null;
const CHC={free:'#9ca3af',high:'#ef4444',building:'#ff3b30',tree:'#3cc83c',road:'#5a78aa',sidewalk:'#ffd200',lowveg:'#aaff96',building_edge:'#ff3b30',tree_edge:'#3cc83c'};
function isSem(v){return (VAR?.variants?.[v||variant()]?.scan||'geo')!=='geo'}
function lseg(){return isSem()?{lidar_model:$('lmodel').value,lidar_intensity:$('limode').value,lidar_source:$('lsrc').value}:{}}
function lsegQ(){const o=lseg();return Object.keys(o).length?'&variant='+variant()+'&'+new URLSearchParams(o):''}
function showVinfo(){const v=variant(),cov=VAR?.outline_coverage,usesOut=['vec','noml','imagenet'].includes(v),low=usesOut&&cov&&cov.val<0.05;
 const e=$('vinfo');e.className='vinfo'+(low?' warn':'');
 $('lsegrow').style.display=isSem(v)?'':'none';
 e.innerHTML=`<b>${vlabel(v)}</b>${vbadge(v)}<div class="muted">${VDESC[v]||''}</div>`+(isSem(v)?`<div class="muted">ערוצים: ${(VAR.variants[v].channels||[]).join(' | ')} · משקלות coarse ${JSON.stringify(VAR.variants[v].weights?.[0])}</div>`:'')+(low?`<div class="note">⚠ קובץ קווי המתאר של העיר מכסה רק ${(100*cov.train).toFixed(0)}% מפריימי train ו-${(100*cov.val).toFixed(0)}% מפריימי val. ${v==='noml'?'ב-val המפה ריקה ולכן הציון שטוח — התוצאה שם חסרת משמעות.':v==='vec'?'ב-val זה בפועל "עצים מה-UNet בלבד".':'תוויות האשכולות נלמדו מבנייני train בלבד.'}</div>`:'');
 updTag()}
function updTag(){$('dev').textContent=`${META.area} · ${devlabel(dev())}${dev()==='cpu'?' ×'+(thr()||META.resources?.default_threads):''} · ${variant()}`}
function showProv(){const p=VAR?.provenance,el=$('prov');if(!p){el.innerHTML='<span class="muted">אין results/model_provenance.json — הריצו tools/verify_models.py</span>';return}
 const o=p.original,ft=p.finetuned,x=p.exposure_test||{},ck=(ok,t)=>`<div class="ck"><b class="${ok?'ok':'bad'}">${ok?'✓':'✗'}</b><span>${t}</span></div>`;
 const blocks=Object.fromEntries(Object.entries(p.encoder_change||{}).map(([k,v])=>[k,v.mean_rel_l2])),mx=Math.max(...Object.values(blocks),1e-9),[nid,ntot]=(p.encoder_identical_tensors||'?/?').split('/');
 el.innerHTML=`<div class="${p.ok?'ok':'bad'}"><b>${p.ok?'✓ כל הבדיקות עברו':'✗ בדיקה נכשלה'}</b> <span class="muted">(${p.generated||''})</span></div>
 ${ck(o.hash_ok,`sha256 של הקובץ המקורי מתחיל ב-<code>${o.expected_prefix}</code> כמו בשם הקובץ הרשמי של torchvision`)}
 ${ck(o.older_than_finetune,'הקובץ המקורי ישן מאימון ה-fine-tuning (לא נכתב מחדש)')}
 ${ck(x.unchanged&&x.file_unchanged,`הרצת forward על ${x.crops} חיתוכי תצלום של טורונטו (${x.mode}) לא שינתה את המשקלות או את ה-sha256 של הקובץ`)}
 ${ck(+nid===0,`המודל המאומן שונה מהמקורי: ${nid}/${ntot} טנזורים זהים ב-encoder`)}
 ${ck(VAR.variants?.imagenet?.meta?.state_unchanged??false,'בבניית שכבות "ResNet34 מקורי" ה-state hash לפני ואחרי זהה')}
 ${Object.keys(blocks).length?`<div class="muted" style="margin-top:4px">שינוי יחסי (L2) של המאומן מול המקורי, לפי בלוק:</div><div class="bars">${Object.entries(blocks).map(([k,v])=>`<span>${k}</span><i style="width:${(100*v/mx).toFixed(0)}%"></i><span>${v.toFixed(2)}</span>`).join('')}</div>`:''}
 <div class="muted" style="margin-top:4px">מקורי: <code>${o.path||''}</code><br>מאומן: <code>${ft?.path||''}</code> (sha <code>${(ft?.sha256||'').slice(0,12)}…</code>)${ft?.report?.val?.iou_ground_low_bld_tall?` · val IoU ${ft.report.val.iou_ground_low_bld_tall.map(x=>x.toFixed(2)).join(' / ')}`:''}</div>
 <div class="hint">הבדיקה: <code>tools/verify_models.py</code> → <code>results/model_provenance.json</code>.</div>`}
function setupArea(){
 const AI=META.area_info||{},zs=!!AI.zero_shot;
 $('area').innerHTML=(META.areas||[{name:META.area,label:META.area}]).map(a=>`<option value="${a.name}">${a.label||a.name}</option>`).join('');
 $('area').value=META.area;
 $('area').onchange=()=>{const u=new URL(location.href);u.searchParams.set('area',$('area').value);location.href=u.toString()};
 document.title=`Ortho-Loc · ${AI.city||META.area}`;
 $('subt').textContent=`מיקום סריקת LiDAR על תצלום אווירי · ${AI.city||META.area}${zs?' · zero-shot':''}`;
 $('svcrs').textContent=META.geo?.crs||'';
 if(STATIC){
  $('sbanner').hidden=false;$('c-batch').hidden=true;$('auto').checked=false;
  $('sbanner').innerHTML=$('sbanner').innerHTML.replace('הזזת ההשערה מוצמדת לנקודה המחושבת הקרובה (רשת 5×5, צעד 10 מ׳ סביב ה-GT), וה-heatmap והמועמדים הם של הנקודה הזו.','אפשר לגרור בחופשיות. לחצו מקם כדי לטעון את התוצאה המחושבת הקרובה (צעד '+META.static.step+' מ׳, עד ±'+(META.static.n*META.static.step)+' מ׳ בכל ציר סביב ה-GT). הסריקה וההשערה נשארות במקום; מסגרת כתומה מציגה את חלון החיפוש המחושב בפועל.');
  $('c-prior').querySelector('.hint').textContent='הזיזו את ההשערה הכחולה או את הסריקה הסגולה. במצב סטטי החישוב זמין רק על רשת מוכנה, והמרכז המחושב מוצג בנפרד.';
  $('prad').value=META.static.radius;$('pyr').value=META.static.yaw_range_deg;
  ['prad','pyr','cres','fine','kc','variant','rdev','thr','refine'].forEach(id=>{$(id).disabled=true;$(id).title='קבוע בנתונים המחושבים מראש'});
  $('c-man').querySelector('.hint').textContent='גררו את הסריקה הסגולה או סובבו בסליידר. השגיאה מול GT מחושבת מקומית; ציון התאמה חי דורש שרת.';
  $('run').insertAdjacentHTML('afterend','<button id="showestimate" disabled>העבר סריקה להערכה</button>');
  $('showestimate').onclick=()=>{if(last&&!stale)setPose(last.pose.x,last.pose.y,last.pose.yaw_deg)};
 }
 if(zs){
  $('pool').innerHTML='<option value="val">כל הסריקות (zero-shot)</option>';$('qonly').checked=false;$('qonly').disabled=true;
  $('anote').hidden=false;
  $('anote').innerHTML=`<b>הכללה (zero-shot):</b> המודל אומן רק על טורונטו (<code>data/toronto/seg_model.pt</code>), ולא אומן ולא כויל על אזור זה. תצלום: ${AI.imagery||'?'}. LiDAR: ${AI.lidar||'?'}. אין כאן חלוקת train/val/test, ולכן כל הסריקות זמינות. ה-GT נלקח מה-georeference של ה-INS של הסקר, לכן השגיאה כוללת גם הסטת georeference בין ה-LiDAR לתצלום. מקום, שנה ותצלום שונים: 2016 מול DOP20 עדכני.`;
  $('trajhint').textContent='אפשר ללחוץ על המסלול במפה (כתום = סריקות האזור).';
  $('legtraj').innerHTML='מסלול: <span class="sw bar" style="background:#f59e0b"></span>סריקות האזור (zero-shot, אין test)';
  $('foot').textContent='באזור זה אין חלוקת test (הערכת הכללה בלבד; שום פרמטר לא כויל עליו). חסימת ה-test של טורונטו לא השתנתה.';
 }
}
function setupMobile(){
 const bar=document.createElement('div');bar.id='mobiletools';bar.setAttribute('aria-label','פעולות מפה');
 const buttons=[['◀','prev','סריקה קודמת'],['▶','next','סריקה הבאה'],['⊕ השערה','setprior','קביעת השערה בלחיצה'],['● סריקה','place','קביעת סריקה בלחיצה'],['מקם','run','הרצת לוקליזציה']];
 for(const [label,id,title] of buttons){const b=document.createElement('button');b.type='button';b.textContent=label;b.title=title;b.setAttribute('aria-label',title);if(id==='run')b.className='primary';b.onclick=()=>$(id).click();bar.append(b)}
 const cancel=document.createElement('button');cancel.type='button';cancel.textContent='✕';cancel.setAttribute('aria-label','בטל בחירת נקודה');cancel.onclick=()=>setMode(null);bar.append(cancel);
 $('mapwrap').append(bar);
 if(matchMedia('(max-width: 760px)').matches){$('legb').hidden=true;$('legx').textContent='+'}
}
function setupTH(){const P={'1 m / 5°':[1,5,5],'2 m / 5°':[2,5,10],'0.5 m / 2°':[.5,2,5],'5 m / 10°':[5,10,20],'מיקום בלבד (<1 m)':[1,180,5]};
 $('thp').innerHTML=Object.keys(P).map(k=>`<option>${k}</option>`).join('')+'<option value="">מותאם…</option>';
 const sync=()=>{$('thm').value=TH.m;$('thd').value=TH.deg;$('thg').value=TH.gross;const k=Object.keys(P).find(k=>P[k][0]===TH.m&&P[k][1]===TH.deg&&P[k][2]===TH.gross);$('thp').value=k||'';
  $('thtxt').textContent=`(${thTxt()} · gross >${TH.gross} m)`};
 const apply=()=>{localStorage.setItem('ol_th',JSON.stringify(TH));sync();if(last)show(last,false);if(batchData){const R=batchData.runs||[null];showCmp(batchData);showRun(Math.max(0,R.indexOf(batchRun)))}};
 $('thp').onchange=()=>{const p=P[$('thp').value];if(p){[TH.m,TH.deg,TH.gross]=p;apply()}};
 ['thm','thd','thg'].forEach(id=>$(id).onchange=()=>{const v=+$(id).value;if(!(v>0))return sync();TH[{thm:'m',thd:'deg',thg:'gross'}[id]]=v;apply()});sync()}
// ---------- NDT (3D refinement against the ALS map; Toronto only) ----------
const NDTP={fast:'5 it · 1500 נק\'',default:'15 it · 4000 נק\''};
function ndtOn(){return !$('ndt').disabled&&$('ndt').value!=='off'}
function setupNdt(){const N=META.ndt,ok=!!N?.available,sv=JSON.parse(localStorage.getItem('ol_ndt')||'{}');
 $('ndtbox').classList.toggle('dis',!ok);['ndt','ndtp','ndtpose','bndt'].forEach(i=>$(i).disabled=!ok);
 if(sv.mode&&ok)$('ndt').value=sv.mode;if(sv.preset)$('ndtp').value=sv.preset;$('bndt').value=ok?$('ndt').value:'off';
 const info=()=>{$('ndtinfo').innerHTML=!ok?`<span class="note">לא זמין: ${STATIC?'בדמו הסטטי (דורש מפת ALS בשרת)':(N?.reason||'—')}</span>`:
  `מפה: ${N.map||'ALS'} · תאים ${(N.sizes||[3,1.5]).join(' → ')} m${N.state&&N.state!=='ready'?` · <b>${N.state==='building'?'בונה מפה…':N.state}</b>`:''}<br>זמן טיפוסי (CPU): ndt1 ≈ ${$('ndtp').value==='fast'?'15–40':'60–220'} ms · ndt5 ≈ פי 5. val (n=1779, 1 m/5°): FFT 44.5% → ndt1 73.5% → ndt5 76.5%.`;$('bndtp').textContent=ok?`הגדרה: ${NDTP[$('ndtp').value]} (משלב 3)`:'(לא זמין באזור הזה)'};
 info();const save=()=>localStorage.setItem('ol_ndt',JSON.stringify({mode:$('ndt').value,preset:$('ndtp').value}));
 $('ndt').onchange=()=>{save();$('bndt').value=$('ndt').value;info();if(last){setStale(true);if($('auto').checked)runLoc()}};
 $('ndtp').onchange=()=>{save();info();if(last&&ndtOn()){setStale(true);if($('auto').checked)runLoc()}};
 $('ndtpose').onclick=ndtPose}
async function ndtPose(){if(!lastTs)return;const [x,y]=xy(pose.getLatLng()),ts=lastTs,seq=++runSeq;setStage('ndt','run');busy('ndt','NDT מהמיקום הנוכחי…');const t0=performance.now();
 try{const n=await J('/api/ndt',{ts,x,y,yaw_deg:pose.yaw,ndt_preset:$('ndtp').value});if(seq!==runSeq||ts!==lastTs)return;n.rtt=performance.now()-t0;
  if(last&&last.ts===ts){last.ndt=n;show(last,true)}else{showNdt(n);finalView({ndt:n,pose:n.tracks[0].init,err_m:n.tracks[0].init_err_m,err_deg:n.tracks[0].init_err_deg,noFFT:true},true)}}
 catch(e){if(seq===runSeq){setStage('ndt','err',`<span class="bad">${e.message}</span>`);toast(e.message)}}finally{busy('ndt')}}
function showNdt(n){G.ndt.clearLayers();
 if(!n){setStage('ndt','idle',`<span class="muted">${META.ndt?.available?'כבוי — בחרו "עידון NDT" בשלב 3 כדי להריץ גם עידון 3D בסוף.':'לא זמין באזור הזה.'}</span>`,'off');return}
 n.tracks.forEach(t=>{const b=t.i===n.best,c=b?'#0369a1':'#00b4d8';
  L.circleMarker(ll(t.init.x,t.init.y),{radius:6,color:c,weight:2,fill:false,dashArray:'2 2',interactive:false}).addTo(G.ndt);
  L.polyline([ll(t.init.x,t.init.y),ll(t.pose.x,t.pose.y)],{color:c,weight:b?3:2,interactive:false}).addTo(G.ndt);
  L.marker(ll(t.pose.x,t.pose.y),{icon:L.divIcon({className:'',html:`<div class="ndtn${b?' best':''}"><span>${n.mode==='pose'?'N':t.i+1}</span></div>`}),zIndexOffset:b?850:750}).addTo(G.ndt)
   .bindTooltip(`NDT ${n.mode==='pose'?'מהמיקום הידני':'ממועמד #'+(t.i+1)}${b?' (נבחר)':''} · ציון ${f(t.score,3)} · err ${f(t.err_m)} m (לפני ${f(t.init_err_m)})`).on('click',e=>{L.DomEvent.stop(e);setPose(t.pose.x,t.pose.y,t.pose.yaw_deg)})});
 const b=n.tracks[n.best],mv=Math.hypot(b.pose.x-b.init.x,b.pose.y-b.init.y),better=b.err_m<b.init_err_m;
 setStage('ndt','done',`<div class="kv"><span>מקור</span><span>${n.mode==='pose'?'המיקום הנוכחי של הסמן (בלי FFT)':n.mode==='best'?'המועמד הנבחר של ה-FFT (ndt1)':`כל ${n.tracks.length} המועמדים, נבחר הגבוה בציון NDT (ndt5)`}</span>
  <span>הגדרה</span><span>${n.iters} איטרציות לרמה · ${n.n_sample} נק' · תאים ${n.sizes.join('→')} m</span>
  <span>הזזה</span><span>${f(mv)} m · ${f(Math.abs(wrap(b.pose.yaw_deg-b.init.yaw_deg)),2)}°</span>
  <span>שגיאה</span><span>${f(b.init_err_m)} m → <b class="${isOk(b.err_m,b.err_deg)?'ok':'bad'}">${f(b.err_m)} m</b> · ${f(b.err_deg,2)}° <span class="${better?'ok':'bad'}">${better?'▼ השתפר':'▲ הורע'}</span></span>
  <span>גובה</span><span>z ${f(b.pose.z,1)} m${n.z_err!=null?` · Δz מול GT ${f(n.z_err,2)} m`:''} · חיישן ${f(n.sensor_h,2)} m מעל הקרקע</span></div>
  ${n.tracks.length>1?`<table><thead><tr><th>#</th><th>ציון NDT</th><th>לפני m</th><th>אחרי m</th><th>אחרי °</th><th>ms</th></tr></thead><tbody>${n.tracks.map(t=>`<tr data-i="${t.i}" class="${t.i===n.best?'sel':''}"><td>${t.i+1}${t.i===n.best?' ◆':''}</td><td>${f(t.score,3)}</td><td>${f(t.init_err_m)}</td><td class="${isOk(t.err_m,t.err_deg)?'ok':'bad'}">${f(t.err_m)}</td><td>${f(t.err_deg,1)}</td><td>${f(t.t*1000,0)}</td></tr>`).join('')}</tbody></table>`:''}
  <div class="hint">NDT 3D (Newton, voxel Gaussians) של הסריקה מול ענן ה-ALS של train+val; גובה התחלתי = DTM + גובה החיישן. במפה: עיגול תכלת = נקודת ההתחלה, קו = ההזזה, ◆ = התוצאה הנבחרת. הבחירה בין מועמדים לפי ציון NDT בלבד (בלי GT).</div>`,`${f(n.t*1000,0)} ms`);
 $('st-ndt').querySelectorAll('tbody tr').forEach(tr=>tr.onclick=()=>{const t=n.tracks[+tr.dataset.i];setPose(t.pose.x,t.pose.y,t.pose.yaw_deg)})}
function gtDir(fx,fy){const dx=gt[0]-fx,dy=gt[1]-fy,d=Math.hypot(dx,dy),a=Math.atan2(dy,dx)*180/Math.PI;
 return d<0.005?'בדיוק על ה-GT':`<span class="arrow" style="transform:rotate(${-a}deg)">➜</span> ה-GT נמצא ${f(d)} m מההערכה: ${f(Math.abs(dx))} m ${dx>=0?'מזרחה (+x)':'מערבה (−x)'}, ${f(Math.abs(dy))} m ${dy>=0?'צפונה (+y)':'דרומה (−y)'}`}
// KPI + GT stage for the final estimate (NDT if it ran, else FFT)
function finalView(d,movePose){const n=d.ndt,fin=n?{pose:n.pose,err_m:n.err_m,err_deg:n.err_deg}:d,ok=isOk(fin.err_m,fin.err_deg),mid=!ok&&fin.err_m<2*TH.m;
 G.gtline.clearLayers();L.polyline([ll(fin.pose.x,fin.pose.y),ll(gt[0],gt[1])],{color:'#ff6b6b',weight:2,dashArray:'5 4',interactive:false}).addTo(G.gtline);
 if(movePose)setPose(fin.pose.x,fin.pose.y,fin.pose.yaw_deg);
 const tm=(d.t_match??d.t_s??0)*1000,tn=n?n.t*1000:0;
 $('kpi').className='kpi';$('kpi').innerHTML=`<div class="${ok?'ok':'bad'}"><b>${f(fin.err_m)} m</b><small>שגיאת מיקום${n?' (אחרי NDT)':''}</small></div><div class="${fin.err_deg<TH.deg?'ok':'bad'}"><b>${f(fin.err_deg,1)}°</b><small>שגיאת yaw</small></div>
  <div title="match = חיפוש+עידון על המכשיר · NDT = עידון 3D על CPU · prep = דיסק+BEV · rtt = כולל רשת ו-heatmap">${d.noFFT?`<b>${f(tn,0)} ms</b><small>NDT בלבד · rtt ${f(n.rtt,0)}</small>`:`<b>${f(tm+tn,0)} ms</b><small>match ${f(tm,0)}${n?` + NDT ${f(tn,0)}`:''} · ${devlabel(d.device)}${d.device==='cpu'?' ×'+d.threads:''} · prep ${f((d.t_prep||0)*1000,0)} · rtt ${f(d.rtt,0)}</small>`}</div>
  ${n?`<div style="grid-column:1/-1" class="ndtline">${(()=>{const P=n.mode==='pose',e=P?n.tracks[0].init_err_m:d.err_m,g=P?n.tracks[0].init_err_deg:d.err_deg;return `${P?'מהמיקום הידני':'FFT'} <b class="${isOk(e,g)?'ok':'bad'}">${f(e)} m · ${f(g,1)}°</b>`})()} → NDT <b class="${ok?'ok':'bad'}">${f(n.err_m)} m · ${f(n.err_deg,1)}°</b></div>`:''}
  <div style="grid-column:1/-1" class="muted">GT (המיקום האמיתי): <b class="ltr">${f(gt[0],1)}, ${f(gt[1],1)} · ${f(wrap(deg(gt[2])),1)}°</b> · הערכה: <b class="ltr">${f(fin.pose.x,1)}, ${f(fin.pose.y,1)} · ${f(wrap(fin.pose.yaw_deg),1)}°</b></div>
  ${d.noFFT?'':`<div style="grid-column:1/-1" class="muted">מודל: <b>${vlabel(d.variant)}</b>${vbadge(d.variant)}${d.margin!=null&&Math.abs(d.margin)<1e-6&&d.candidates.length>1?' <span class="note">· ציון שטוח (כל המועמדים שווים) — המפה ריקה כאן</span>':''}</div>`}`;
 const near=d.candidates?.length?d.candidates.reduce((a,c,i)=>c.err_m<a[0]?[c.err_m,i]:a,[1e9,0]):null;
 setStage('gt',ok?'done':'err',`<div><span class="badge ${ok?'ok':mid?'mid':'bad'}">${ok?'✓ הצלחה':mid?'≈ קרוב':'✗ כשל'}</span> ${f(fin.err_m)} m · ${f(fin.err_deg,2)}° <small class="muted">(הצלחה = ${thTxt()})</small></div>
  <div style="margin:4px 0">${gtDir(fin.pose.x,fin.pose.y)}</div>
  <div class="kv"><span>GT (המיקום הנכון)</span><span>${f(gt[0])}, ${f(gt[1])} · ${f(wrap(deg(gt[2])),1)}°</span><span>ההערכה הסופית${n?' (NDT)':''}</span><span>${f(fin.pose.x)}, ${f(fin.pose.y)} · ${f(wrap(fin.pose.yaw_deg),1)}°</span>
  ${n&&n.mode==='pose'?`<span>נקודת ההתחלה (ידנית)</span><span>${f(n.tracks[0].init_err_m)} m · ${f(n.tracks[0].init_err_deg,1)}°</span>`:''}${n&&!d.noFFT&&n.mode!=='pose'?`<span>FFT בלבד</span><span>${f(d.err_m)} m · ${f(d.err_deg,1)}°</span>`:''}${near?`<span>המועמד הקרוב</span><span>#${near[1]+1} · ${f(near[0])} m</span>`:''}</div>
  <div class="row"><button id="gtzoom">📍 התמקד ב-GT</button><button id="gtput">הנח את הסריקה ב-GT</button></div>`,ok?'✓':'✗');
 $('gtzoom').onclick=()=>{map.setView(ll(gt[0],gt[1]),Math.max(map.getZoom(),6));const m=L.circleMarker(ll(gt[0],gt[1]),{radius:22,color:'#16c60c',weight:3,fill:false,interactive:false}).addTo(map);setTimeout(()=>m.remove(),1500)};
 $('gtput').onclick=()=>$('togt').click()}

async function init(){setupTH();
 busy('init','טוען מטא-דאטה…');
 META=await J('/api/meta');FR=META.frames;[X0,,,Y1]=META.bbox;setupArea();
 try{VAR=await J('/api/variants')}catch(e){VAR=null}
 const vs=META.variants||[META.variant];
 $('variant').innerHTML=vs.map(v=>`<option value="${v}">${vlabel(v)}</option>`).join('');$('variant').value=vs.includes(META.variant)?META.variant:vs[0];
 $('bvars').insertAdjacentHTML('beforeend',vs.map(v=>`<label class="chk"><input type="checkbox" class="bv" value="${v}"${v===$('variant').value?' checked':''}> ${v}</label>`).join(''));
 ['lmodel','limode','lsrc'].forEach(id=>$(id).onchange=()=>{if(lastTs&&SCAND)bevStage(lastTs,SCAND);if(last){setStale(true);if($('auto').checked)runLoc()}liveScore()});
 $('variant').onchange=()=>{showVinfo();if(lastTs&&SCAND)bevStage(lastTs,SCAND);if(last){setStale(true);if($('auto').checked)runLoc()}liveScore()};
 showVinfo();showProv();
 $('svres').textContent=META.geo?.max_residual_m??'?';
 {const R=META.resources||{devices:[META.device],default_device:META.device,default_threads:1,cpu_count:1};
  $('rdev').innerHTML=R.devices.map(d=>`<option value="${d}">${devlabel(d)}${d==='cuda'&&R.gpu?' · '+R.gpu.name:''}</option>`).join('');$('rdev').value=R.default_device;
  $('thr').max=R.cpu_count;$('thr').value=R.default_threads;$('thr').title=`1..${R.cpu_count}`;
  $('bdevs').insertAdjacentHTML('beforeend',R.devices.map(d=>`<label class="chk"><input type="checkbox" class="bd" value="${d}"${d===R.default_device?' checked':''}> ${devlabel(d)}</label>`).join(''));
  $('rdev').onchange=$('thr').onchange=()=>{updTag();if(last){setStale(true);if($('auto').checked)runLoc()}};showRinfo();updTag()}
 setupNdt();
 map=L.map('map',{crs:L.CRS.Simple,minZoom:-1,maxZoom:9,zoomSnap:0.25,attributionControl:false,preferCanvas:true,doubleClickZoom:false});
 L.tileLayer(STATIC?dataUrl(META.area,'tiles/{z}/{x}/{y}.jpg'):`/tiles/${META.area}/{z}/{x}/{y}.jpg`,{maxNativeZoom:META.zmax,maxZoom:9,minZoom:-1,tileSize:256,noWrap:true,bounds:bnds(META.bbox)}).addTo(map);
 map.fitBounds(bnds(META.bbox));
 map.createPane('heat').style.zIndex=420;
 if(META.test_polygon.length>2){L.polygon(META.test_polygon.map(p=>ll(p[0],p[1])),{color:'#888',weight:1,fillColor:'#000',fillOpacity:.45,interactive:false}).addTo(map);
  const c=META.test_polygon.reduce((a,p)=>[a[0]+p[0]/META.test_polygon.length,a[1]+p[1]/META.test_polygon.length],[0,0]);
  L.marker(ll(c[0],c[1]),{icon:L.divIcon({className:'',html:'<div class="tlab">אזור test — סריקות חסומות לפי הפרוטוקול<br>(התצלום מוצג; אין LiDAR/GT)</div>'}),interactive:false}).addTo(map)}
 Object.values(G).forEach(g=>g.addTo(map));
 drawTraj();
 pose=L.marker([0,0],{draggable:true,zIndexOffset:1000,title:'הסריקה — גררו להזזה',icon:L.divIcon({className:'pose-touch',iconSize:[36,36],iconAnchor:[18,18],html:'<div class="pose-dot"></div>'})}).addTo(map);
 pose.yaw=0;
 pose.on('dragstart',()=>{if(STATIC&&$('link').checked)invalidateStaticRun()});
 pose.on('drag',()=>{draw();liveScore();if($('link').checked)priorFromScan(false)});
 pose.on('dragend',()=>{svUpdate();if($('link').checked)priorFromScan(true)});
 priorHandle=L.marker([0,0],{draggable:true,zIndexOffset:900,title:'מרכז ההשערה — גררו להזזה',icon:L.divIcon({className:'prior-touch',iconSize:[36,36],iconAnchor:[18,18],html:'<div class="phandle">⊕</div>'})}).addTo(map);
 priorHandle.on('dragstart',()=>{pDrag=true;if(STATIC)invalidateStaticRun()});
 priorHandle.on('drag',()=>{const [x,y]=xy(priorHandle.getLatLng());$('px').value=x.toFixed(1);$('py').value=y.toFixed(1);drawPrior(false)});
 priorHandle.on('dragend',()=>{pDrag=false;priorChanged(true)});
 map.on('move zoom resize',draw);
 map.on('click',e=>{const [x,y]=xy(e.latlng);
  if(clickMode==='prior'){setMode(null);setPriorXY(x,y);priorChanged(true);return}
  if(clickMode==='place'){setMode(null);setPose(x,y,pose.yaw);if($('link').checked)priorFromScan(true);return}
  if(clickMode==='sv'){setMode(null);svPick=[x,y,pose?.yaw??0];$('svsrc').value='pick';svUpdate(true);return}
  const k=nearest(x,y,25/Math.max(1,2**(map.getZoom()-3))+4);if(k>=0)selectFrame(k,true)});
 ['px','py','pyaw','prad','pyr','cres'].forEach(i=>$(i).onchange=()=>priorChanged(true));
 $('fine').onchange=$('kc').onchange=()=>priorChanged(true);
 $('pool').onchange=$('qonly').onchange=()=>{buildList();drawTraj();G.batch.clearLayers();$('btab').innerHTML='';$('bsum').textContent='';$('bcmp').innerHTML='';$('bhist').hidden=true;$('pnote').textContent='';fitPool();selectIdx(0,true)};
 $('fslider').oninput=()=>selectIdx(+$('fslider').value,true);
 $('prev').onclick=()=>selectIdx(cur-1,true);$('next').onclick=()=>selectIdx(cur+1,true);
 $('rndf').onclick=()=>selectIdx(Math.floor(Math.random()*list.length),true);
 $('svpick').onclick=()=>setMode(clickMode==='sv'?null:'sv');$('svlive').onclick=()=>svToggle();$('svclose').onclick=()=>svToggle(false);
 $('svtab').onclick=()=>svOpen('tab');$('gmtab').onclick=()=>svOpen('map');$('svopen').onclick=()=>svOpen('tab');
 $('svsrc').onchange=$('svhead').onchange=()=>svUpdate(true);
 $('go').onclick=goTs;$('tsin').onkeydown=e=>{if(e.key==='Enter')goTs()};
 $('ptsmode').onchange=()=>{const off=$('ptsmode').value==='off';vis.scan=!off;document.querySelector('.pill[data-tog=scan]')?.classList.toggle('off',off);if(lastTs)loadScan(lastTs,false)};
 $('rnd').onclick=randomTrial;
 $('togt').onclick=()=>{if(!gt)return;setPose(gt[0],gt[1],deg(gt[2]));if($('link').checked)priorFromScan(true)};
 $('place').onclick=()=>setMode('place');$('setprior').onclick=()=>setMode('prior');
 $('prior2scan').onclick=()=>priorFromScan(true,true);
 $('prior2gt').onclick=()=>{if(!gt)return;setPriorXY(gt[0],gt[1],deg(gt[2]));priorChanged(true)};
 $('priornoise').onclick=()=>{if(!gt)return;noisyPrior();priorChanged(true)};
 $('run').onclick=()=>runLoc();$('refine').onclick=refine;$('brun').onclick=runBatch;$('bjson').onclick=dlBatch;
 $('myaw').oninput=()=>{pose.yaw=+$('myaw').value;draw();liveScore();svUpdate();if($('link').checked)priorFromScan(true)};
 $('heatop').oninput=()=>heat&&heat.setOpacity(+$('heatop').value);
 $('ovop').oninput=()=>Object.values(layersOn).forEach(l=>l.setOpacity(+$('ovop').value));
 $('showq').onchange=()=>tog(G.q,$('showq').checked);$('showtraj').onchange=()=>tog(G.traj,$('showtraj').checked);$('showbatch').onchange=()=>tog(G.batch,$('showbatch').checked);
 document.querySelectorAll('.ov').forEach(c=>c.onchange=()=>{const n=c.value;if(c.checked){layersOn[n]=L.imageOverlay(STATIC?dataUrl(META.area,n+'.png'):`/overlay/${n}?area=${META.area}`,bnds(META.layer_bbox),{opacity:+$('ovop').value}).addTo(map)}else{layersOn[n].remove();delete layersOn[n]}});
 document.querySelectorAll('.pill[data-tog]').forEach(p=>p.onclick=()=>{const k=p.dataset.tog;vis[k]=!vis[k];if(k==='scan'){const m=$('ptsmode');if(!vis.scan)m.value='off';else if(m.value==='off'){m.value='sub';if(lastTs)loadScan(lastTs,false)}}p.classList.toggle('off',!vis[k]);applyVis()});
 document.querySelector('.pill[data-tog=mapwin]').classList.add('off');
 document.querySelectorAll('.card h2').forEach(h=>h.onclick=()=>h.parentElement.classList.toggle('closed'));
 $('legx').onclick=()=>{const b=$('legb');b.hidden=!b.hidden;$('legx').textContent=b.hidden?'+':'–'};setupMobile();
 document.addEventListener('keydown',onKey);
 new ResizeObserver(()=>{map.invalidateSize({pan:false});draw()}).observe($('mapwrap'));
 const nq=FR.q.reduce((a,b)=>a+b,0),nt=FR.split.filter(s=>s===0).length;
 $('fstat').textContent=META.area_info?.zero_shot?`${FR.ts.length.toLocaleString()} סריקות להערכת zero-shot (אין חלוקת train/val/test)`:`${FR.ts.length.toLocaleString()} פריימים: train ${nt}, val ${FR.ts.length-nt} (מתוכם ${nq} queries של ה-benchmark)`;
 busy('init');
 buildList();const v=list.findIndex(k=>FR.q[k]&&FR.split[k]===1);selectIdx(v<0?0:v,true);
}
const tog=(l,on)=>on?l.addTo(map):l.remove();
function applyVis(){draw();if(heat)tog(heat,vis.heat);if(mapWin)tog(mapWin,vis.mapwin);tog(G.cand,vis.cand);tog(G.fine,vis.fine);tog(G.gtline,vis.gtline);tog(G.ndt,vis.ndt)}
function setMode(m){clickMode=m;const b=$('mode');b.hidden=!m;b.textContent=m==='prior'?'לחצו על המפה כדי לקבוע את מרכז ההשערה (Esc לביטול)':m==='place'?'לחצו על המפה כדי להניח את הסריקה (Esc לביטול)':m==='sv'?'לחצו על המפה כדי לבחור נקודה לתצוגת רחוב (Esc לביטול)':'';
 $('setprior').classList.toggle('armed',m==='prior');$('place').classList.toggle('armed',m==='place');$('svpick').classList.toggle('armed',m==='sv');map.getContainer().style.cursor=m?'crosshair':''}
function onKey(e){if(e.target.tagName==='INPUT'&&e.target.type!=='range'||e.target.tagName==='SELECT')return;const st=e.shiftKey?0.2:2,k=e.key.toLowerCase();
 if(k==='escape'){setMode(null);return}
 if(k==='r'&&!e.ctrlKey&&!e.metaKey){runLoc();return}
 if(k==='v'&&!e.ctrlKey&&!e.metaKey){svToggle();return}
 if(k==='arrowright'||k==='.'){selectIdx(cur+1,true);return}if(k==='arrowleft'||k===','){selectIdx(cur-1,true);return}
 if(k==='q')pose.yaw+=st;else if(k==='e')pose.yaw-=st;else return;
 $('myaw').value=wrap(pose.yaw);draw();liveScore();svUpdate();if($('link').checked)priorFromScan(true)}
function goTs(){const t=$('tsin').value.trim();if(!t)return;const k=FR.ts.findIndex(s=>s===t||s.endsWith(t));
 if(k<0){toast('ה-ts לא נמצא ב-train/val (פריימי test חסומים לפי הפרוטוקול)');return}selectFrame(k,true)}

// ---------- frames ----------
function inPool(k){const p=$('pool').value;return (p==='all'||SPN[FR.split[k]]===p)&&(!$('qonly').checked||FR.q[k])}
function fitPool(){if(!list.length)return;map.fitBounds(L.latLngBounds(list.map(k=>ll(FR.x[k],FR.y[k]))).pad(0.15))}
function drawTraj(){G.traj.clearLayers();G.q.clearLayers();const p=$('pool').value;
 // contiguous runs per split (frames are in time order); splits outside the pool are drawn thin grey and not clickable
 let run=[],sp=FR.split[0];const flush=()=>{if(run.length<2)return;const on=p==='all'||SPN[sp]===p;
  const pl=L.polyline(run,on?{color:SPC[sp],weight:4,opacity:.9}:{color:'#bbb',weight:1.5,opacity:.5,dashArray:'4 4',interactive:false}).addTo(G.traj);
  if(on)pl.on('click',e=>{L.DomEvent.stop(e);if(clickMode){map.fire('click',{latlng:e.latlng});return}const [x,y]=xy(e.latlng);const k=nearest(x,y,1e9);if(k>=0)selectFrame(k,true)})};
 for(let i=0;i<FR.ts.length;i++){const pt=ll(FR.x[i],FR.y[i]);const gap=i&&Math.hypot(FR.x[i]-FR.x[i-1],FR.y[i]-FR.y[i-1])>30;
  if(FR.split[i]!==sp||gap){flush();run=gap?[]:[run.at(-1)].filter(Boolean);sp=FR.split[i]}run.push(pt)}flush();
 G.traj.eachLayer(l=>{if(l.options.interactive!==false)l.bringToFront()});
 for(let i=0;i<FR.ts.length;i++)if(FR.q[i]&&inPool(i))L.circleMarker(ll(FR.x[i],FR.y[i]),{radius:3,color:'#fff',weight:1,fillColor:'#000',fillOpacity:.7}).addTo(G.q).on('click',e=>{L.DomEvent.stop(e);if(clickMode){map.fire('click',{latlng:e.latlng});return}selectFrame(i,true)})}
function nearest(x,y,maxd){let b=-1,bd=maxd*maxd;for(const k of list){const d=(FR.x[k]-x)**2+(FR.y[k]-y)**2;if(d<bd){bd=d;b=k}}return b}
function buildList(){const p=$('pool').value,q=$('qonly').checked;list=[];for(let k=0;k<FR.ts.length;k++){if((p==='all'||SPN[FR.split[k]]===p)&&(!q||FR.q[k]))list.push(k)}
 $('fslider').max=Math.max(0,list.length-1);if(!list.length)toast('המאגר ריק','info')}
function selectIdx(i,place){if(!list.length)return;cur=(i+list.length)%list.length;$('fslider').value=cur;return loadScan(FR.ts[list[cur]],place)}
function selectFrame(k,place){let i=list.indexOf(k);if(i<0){$('pool').value='all';$('qonly').checked=false;buildList();drawTraj();i=list.indexOf(k);$('pnote').textContent='הפריים מחוץ למאגר שנבחר — המאגר הוחלף ל-train+val'}else $('pnote').textContent='';return selectIdx(i,place)}
function clearResults(){clearTimeout(autoT);clearComputed();runSeq++;if(heat){heat.remove();heat=null}if(mapWin){mapWin.remove();mapWin=null}G.cand.clearLayers();G.fine.clearLayers();G.gtline.clearLayers();G.ndt.clearLayers();last=null;setStale(false);
 RES_ST.forEach(s=>setStage(s,'idle','',''));$('kpi').className='kpi empty';$('kpi').textContent='עוד לא הורץ לסריקה הזו. לחצו "מקם" (או R).';$('heatleg').hidden=true}
async function loadScan(ts,place){const seq=++loadSeq;const pm=$('ptsmode').value,n=pm==='all'?0:pm==='off'?1:8000;busy('scan','טוען סריקה…');setStage('bev','run');
 let d;try{d=await J(`/api/scan/${ts}?n=${n}`)}catch(e){busy('scan');setStage('bev','err',`<span class="bad">${e.message}</span>`);toast(e.message);return}
 if(seq!==loadSeq)return;busy('scan');
 const newScan=ts!==lastTs;scanPts={xy:unb64(d.xy,Float32Array),cat:unb64(d.cat,Uint8Array)};gt=d.gt;lastTs=ts;
 const k=FR.ts.indexOf(ts);$('tsin').value=ts;
 $('finfo').innerHTML=`<b>${cur+1}/${list.length}</b> · frame #${k} · <span style="color:${SPC[FR.split[k]]};font-weight:600">${d.split}</span>${d.query?' · <b>benchmark query</b>':''}<br>`+
  `<span class="ltr" style="display:inline-block">ts ${ts}</span> · ${pm==='off'?'':d.n.toLocaleString()+'/'}${d.total.toLocaleString()} נק'${pm==='off'?' (לא מוצגות)':''}`;
 G.marks.clearLayers();L.circleMarker(ll(gt[0],gt[1]),{radius:7,color:'#16c60c',weight:3,fill:false,interactive:false}).addTo(G.marks)
  .bindTooltip('GT',{permanent:true,direction:'top',offset:[0,-6],className:'gtlab'});
 if(newScan){clearResults();SCAND=d;bevStage(ts,d)}else setStage('bev','done');
 if(place){setPose(gt[0],gt[1],deg(gt[2]));const m=$('pinit').value;if(m==='gt')setPriorXY(gt[0],gt[1],deg(gt[2]));else if(m==='noise')noisyPrior();drawPrior(false);
  if(!map.getBounds().pad(-0.2).contains(ll(gt[0],gt[1]))||map.getZoom()<4)map.setView(ll(gt[0],gt[1]),Math.max(map.getZoom(),4.5))}else draw();
 return d}
async function bevStage(ts,d){const res=+$('cres').value;
 try{const b=await J(`/api/bev/${ts}?res=${res}${lsegQ()}`);if(ts!==lastTs)return;
  setStage('bev','done',`<div class="thumbs"><div class="thumb"><img src="${b.png}" title="BEV, מסגרת החיישן"><div class="ctr"></div></div><div class="kv">
  <span>גודל</span><span>${b.size_m} m @ ${b.res} m</span><span>נקודות</span><span>${d.total.toLocaleString()}</span>
  ${b.channels?b.channels.map(k=>`<span><i style="display:inline-block;width:10px;height:10px;background:${b.colors[k]}"></i> ${k}</span><span>${b.cells[k].toLocaleString()} תאים</span>`).join('')+`<span>LiDAR seg</span><span>${b.lidar.model} · ${b.lidar.imode==='zero'?'XYZ בלבד':'עם intensity'}</span>`:
  `<span>תאי free</span><span>${b.cells.free.toLocaleString()}</span><span>תאי high</span><span>${b.cells.high.toLocaleString()}</span>
  <span>mark</span><span>${b.cells.mark?b.cells.mark:'לא בשימוש (משקל 0)'}</span>`}</div></div>
  <div class="hint">${b.channels?'BEV סמנטי: ערוץ לכל מחלקה (מסגמנטציית LiDAR מאומנת מראש, משוקלל בוודאות הסיווג; רכבים/אנשים הוסרו).':'אפור = קרקע פנויה (free), אדום = מבנה גבוה (&gt;2 m).'} זה הקלט ל-FFT; במפה הסריקה מוצגת כנקודות סביב הסמן הסגול.</div>`,`${b.res} m`)}
 catch(e){setStage('bev','err',`<span class="bad">${e.message}</span>`)}}

// ---------- prior (hypothesis) ----------
function priorObj(){return{x:+$('px').value,y:+$('py').value,radius:Math.max(1,+$('prad').value),yaw_deg:+$('pyaw').value,yaw_range_deg:Math.min(180,Math.max(0,+$('pyr').value))}}
function setPriorXY(x,y,yawd){$('px').value=(+x).toFixed(1);$('py').value=(+y).toFixed(1);if(yawd!=null)$('pyaw').value=wrap(yawd).toFixed(1)}
function noisyPrior(){const u=()=>Math.random()*2-1,e=+$('nerr').value,ye=+$('nyaw').value;setPriorXY(gt[0]+u()*e,gt[1]+u()*e,deg(gt[2])+u()*ye)}
function priorFromScan(commit,force){const [x,y]=xy(pose.getLatLng());setPriorXY(x,y,pose.yaw);drawPrior(false);if(commit)priorChanged(true,force?undefined:false)}
let yawLine=null,pDrag=false,computedRect=null;
function clearComputed(){if(computedRect){computedRect.remove();computedRect=null}}
function invalidateStaticRun(){clearTimeout(autoT);runSeq++;busy('loc');if(last)setStale(true);else RES_ST.forEach(id=>{if($('st-'+id).dataset.state==='run')setStage(id,'idle')})}
function drawPrior(){const p=priorObj();if(!isFinite(p.x)||!isFinite(p.y))return;if(priorRect)priorRect.remove();if(yawLine)yawLine.remove();
 priorRect=L.rectangle([ll(p.x-p.radius,p.y-p.radius),ll(p.x+p.radius,p.y+p.radius)],{color:'#60a5fa',weight:2,fill:true,fillOpacity:.04,dashArray:'6 4',interactive:false}).addTo(map);
 if(priorHandle&&!pDrag)priorHandle.setLatLng(ll(p.x,p.y));
 const a=rad(p.yaw_deg),r=p.radius;
 yawLine=L.polyline([ll(p.x,p.y),ll(p.x+Math.cos(a)*r*.6,p.y+Math.sin(a)*r*.6)],{color:'#60a5fa',weight:2,interactive:false}).addTo(map);
 if(gt)$('pdelta').innerHTML=`ההשערה רחוקה מ-GT: <b class="ltr" style="display:inline-block">${f(Math.hypot(p.x-gt[0],p.y-gt[1]),1)} m, ${f(Math.abs(wrap(p.yaw_deg-deg(gt[2]))),1)}°</b> · ${Math.hypot(p.x-gt[0],p.y-gt[1])>p.radius*Math.SQRT2?'<span class="bad">GT מחוץ לאזור החיפוש</span>':Math.abs(p.x-gt[0])<=p.radius&&Math.abs(p.y-gt[1])<=p.radius?'<span class="ok">GT בתוך אזור החיפוש</span>':'<span class="bad">GT מחוץ לאזור החיפוש</span>'}`}
function setStale(s){stale=s;if(STATIC&&$('showestimate'))$('showestimate').disabled=s||!last;$('stale').hidden=!s;if(s&&last){RES_ST.forEach(id=>{const e=$('st-'+id);if(e.dataset.state==='done')setStage(id,'stale')});if(heat)heat.setOpacity(+$('heatop').value*.35)}}
// movePose=false keeps the scan where the user dragged it (linked scan drag), true jumps it to the estimate
function priorChanged(run,movePose){if(STATIC)invalidateStaticRun();drawPrior();if($('svsrc').value==='prior')svUpdate();if(last)setStale(true);
 if(run&&$('auto').checked&&lastTs){clearTimeout(autoT);autoT=setTimeout(()=>runLoc({movePose:movePose!==false}),250)}}

// ---------- scan drawing / live score ----------
function setPose(x,y,yawd){pose.setLatLng(ll(x,y));pose.yaw=yawd;$('myaw').value=wrap(yawd);draw();liveScore();svUpdate()}
function draw(){const c=$('scan'),w=c.clientWidth,h=c.clientHeight;c.width=w;c.height=h;const g=c.getContext('2d');if(!scanPts||!pose||!vis.scan)return;
 const [px,py]=xy(pose.getLatLng()),a=rad(pose.yaw),ca=Math.cos(a),sa=Math.sin(a);const o=map.latLngToContainerPoint(ll(px,py));const z=map.latLngToContainerPoint(ll(px+1,py)).x-o.x; // px per metre
 const cols=['rgba(230,230,230,.35)','rgba(255,204,0,.8)','rgba(255,59,48,.9)','rgba(0,229,255,.9)'];const full=scanPts.cat.length>20000;const sz=Math.max(full?1:1.5,Math.min(4,z*(full?0.12:0.25)));
 const P=scanPts.xy,C=scanPts.cat;for(let k=0;k<4;k++){g.fillStyle=cols[k];for(let i=0;i<C.length;i++){if(C[i]!==k)continue;const x=P[2*i],y=P[2*i+1];const wx=ca*x-sa*y,wy=sa*x+ca*y;g.fillRect(o.x+wx*z-sz/2,o.y-wy*z-sz/2,sz,sz)}}
 g.strokeStyle='#a020f0';g.lineWidth=2;g.beginPath();g.moveTo(o.x,o.y);g.lineTo(o.x+ca*6*z,o.y-sa*6*z);g.stroke();
 g.strokeStyle='rgba(160,32,240,.5)';g.beginPath();g.arc(o.x,o.y,40*z,0,7);g.stroke()}
let scoreBusy=false,scorePend=false;
async function liveScore(){if(!lastTs)return;if(STATIC){const [x,y]=xy(pose.getLatLng());const m=Math.hypot(x-gt[0],y-gt[1]),d=Math.abs(wrap(pose.yaw-deg(gt[2])));$('minfo').textContent=`מיקום ידני מול GT: ${f(m)} m · ${f(d,1)}° (ללא ציון התאמה חי)`;return}if(scoreBusy){scorePend=true;return}scoreBusy=true;const [x,y]=xy(pose.getLatLng()),yaw=pose.yaw,ts=lastTs;
 try{const d=await J('/api/score',{ts,x,y,yaw_deg:yaw,variant:variant(),device:dev(),threads:thr(),...lseg()});if(ts===lastTs)showScore(d,x,y,yaw)}catch(e){$('minfo').innerHTML=`<span class="bad">${e.message}</span>`}
 finally{scoreBusy=false;if(scorePend){scorePend=false;liveScore()}}}
function showScore(d,x,y,yaw){const ref=last?.score,pc=d.per_channel,mx=Math.max(...Object.values(pc).map(Math.abs),1);
 const bar=(v,c)=>`<div class="bar"><span style="width:${Math.min(100,Math.abs(v)/mx*100)}%;background:${c}"></span></div>`;
 const ok=isOk(d.err_m,d.err_deg);
 $('minfo').innerHTML=`<div class="kv"><span>מיקום</span><span>x ${f(x)} · y ${f(y)} · yaw ${f(wrap(yaw),1)}°</span>
 <span>ציון fine</span><span><b>${f(d.score,1)}</b>${ref!=null?` <small class="muted">(ההערכה: ${f(last.candidates[0]?.score,1)})</small>`:''}</span>
 </div>${(d.channels||['free','high']).filter(k=>k!=='mark').map(k=>`<div class="kv"><span>${k}</span><span>${f(pc[k],0)}</span></div>${bar(pc[k],CHC[k]||'#888')}`).join('')}
 <div>מול GT: <span class="badge ${ok?'ok':d.err_m<2*TH.m?'mid':'bad'}">${f(d.err_m)} m · ${f(d.err_deg,1)}°</span></div>`}

// ---------- localize ----------
async function runLoc(o={}){if(!lastTs){toast('אין סריקה נבחרת','info');return}clearTimeout(autoT);
 const pr=o.prior||priorObj();if(!isFinite(pr.x)||!isFinite(pr.y)){toast('מרכז ההשערה לא תקין');return}
 const seq=++runSeq,ts=lastTs;RES_ST.forEach(s=>setStage(s,'run'));busy('loc',ndtOn()?'מריץ localize + NDT…':'מריץ localize…');const t0=performance.now();
 try{const d=await J('/api/localize',{ts,variant:variant(),device:dev(),threads:thr(),...lseg(),prior:pr,coarse_res:+$('cres').value,fine:$('fine').checked,k:Math.max(1,+$('kc').value||5),...(ndtOn()?{ndt:$('ndt').value,ndt_preset:$('ndtp').value}:{})});
  if(seq!==runSeq||ts!==lastTs)return;d.rtt=performance.now()-t0;d.kind=o.kind||'loc';d.ts=ts;last=d;setStale(false);
  if(d.snapped){
   d.requestedPrior={...pr};clearComputed();const q=d.prior;
   computedRect=L.rectangle([ll(q.x-q.radius,q.y-q.radius),ll(q.x+q.radius,q.y+q.radius)],{color:'#f59e0b',weight:2,dashArray:'3 5',fill:false,interactive:false}).addTo(map);
   toast('דמו סטטי: תוצאה מחושבת במרחק '+f(Math.hypot(q.x-pr.x,q.y-pr.y),1)+' מ׳ מההשערה שביקשת. הסריקה לא הוזזה.','info');
  }
  show(d,!STATIC&&o.movePose!==false);return d}
 catch(e){if(seq===runSeq){RES_ST.forEach(s=>setStage(s,'err'));setStage('coarse','err',`<span class="bad">${e.message}</span>`);toast(e.message)}}
 finally{if(seq===runSeq)busy('loc')}}
function show(d,movePose){
 if(heat)heat.remove();heat=null;if(mapWin)mapWin.remove();mapWin=null;
 if(d.heat){heat=L.imageOverlay(d.heat.png,bnds(d.heat.bounds),{opacity:+$('heatop').value,interactive:false,pane:'heat'});if(vis.heat)heat.addTo(map);
  $('heatleg').hidden=false;$('hlo').textContent=`${f(d.heat.vmin,1)} (חציון)`;$('hhi').textContent=f(d.heat.vmax,1)}
 if(d.map_crop){mapWin=L.imageOverlay(d.map_crop.png,bnds(d.map_crop.bounds),{opacity:.85,interactive:false,pane:'heat'});if(vis.mapwin)mapWin.addTo(map)}
 G.cand.clearLayers();G.fine.clearLayers();G.gtline.clearLayers();
 d.candidates.forEach((c,i)=>{const best=i===0,col=best?'#ff2d2d':'#ff8c00';
  if(c.coarse){L.circleMarker(ll(c.coarse.x,c.coarse.y),{radius:6,color:'#ff8c00',weight:2,fill:false,dashArray:'3 2'}).addTo(G.cand).bindTooltip(`#${i+1} שיא coarse · ${f(c.coarse_score,1)}`);
   L.polyline([ll(c.coarse.x,c.coarse.y),ll(c.x,c.y)],{color:col,weight:2,interactive:false}).addTo(G.fine)}
  L.marker(ll(c.x,c.y),{icon:L.divIcon({className:'',html:`<div class="cnum${best?' best':''}">${i+1}</div>`}),zIndexOffset:best?800:700}).addTo(G.cand)
   .bindTooltip(`#${i+1}${best?' (נבחר)':''} · fine ${f(c.score,1)} · coarse ${f(c.coarse_score,1)} · err ${f(c.err_m,1)} m`).on('click',e=>{L.DomEvent.stop(e);setPose(c.x,c.y,c.yaw_deg)})});
 showNdt(d.ndt);applyVis();finalView(d,movePose);
 const g=d.grid,pr=d.prior;
 if(d.map_crop){const half=pr.radius+40,bx=(1-pr.radius/half)*50;
  setStage('map','done',`<div class="thumbs"><div class="thumb"><img src="${d.map_crop.png}"><div class="box" style="inset:${bx}%"></div><div class="ctr" style="background:#60a5fa"></div></div><div class="kv">
  <span>מרכז</span><span>${f(pr.x,1)}, ${f(pr.y,1)} (ההשערה)</span><span>חלון</span><span>${f(2*half,0)}×${f(2*half,0)} m @ ${d.map_crop.res} m</span><span>מודל</span><span>${d.variant}</span><span>ערוצים</span><span>${d.channels&&d.channels[0]!=='free'||d.channels?.length===3&&d.channels[1]==='building'?d.channels.join(' | '):'free (אפור), high (אדום)'}</span></div></div>
  <div class="hint">החלון משכבות המפה של המודל <b>${vlabel(d.variant)}</b> (הוכנו offline). הריבוע המקווקו = אזור החיפוש (רדיוס ${pr.radius} m); השוליים = רדיוס הסריקה (40 m). הצגה במפה: לחצו על "2 שכבות מפה" בסרגל העליון.</div>`,`${d.map_crop.res} m`)}
 if(g){const cells=g.nx*g.ny*g.nyaw;
  setStage('coarse','done',`<div class="kv"><span>גריד</span><span>${g.nx}×${g.ny} תאים @ ${g.res} m × ${g.nyaw} yaw (צעד ${g.yaw_step}°)</span>
  <span>מרכז הגריד</span><span>${f(g.cx,1)}, ${f(g.cy,1)} <b class="${Math.hypot(g.cx-pr.x,g.cy-pr.y)<=g.res?'ok':'bad'}">${Math.hypot(g.cx-pr.x,g.cy-pr.y)<=g.res?'= ההשערה ✓':'≠ ההשערה'}</b></span>
  <span>yaw</span><span>${f(pr.yaw_deg,1)}° ± ${f(pr.yaw_range_deg,0)}°</span><span>ציונים</span><span>${cells.toLocaleString()} (FFT)</span>
  <span>טווח heatmap</span><span>${f(d.heat?.vmin,1)} … ${f(d.heat?.vmax,1)}</span></div><div class="hint">heatmap = מקסימום הציון על כל ה-yaw בכל תא (turbo; מוצג רק מעל החציון).</div>`,`${f(d.times.coarse*1000,0)} ms`)}
 setStage('cand','done',`<table><thead><tr><th>#</th><th>coarse</th><th>fine</th><th>סה"כ</th><th>err m</th><th>err °</th></tr></thead><tbody>${d.candidates.map((c,i)=>
  `<tr data-i="${i}" class="${i===0?'sel':''}"><td>${i+1}${i===0?' ★':''}</td><td>${f(c.coarse_score,1)}</td><td>${f(c.score,1)}</td><td>${f(c.score+c.coarse_score,1)}</td><td class="${c.err_m<TH.m?'ok':'bad'}">${f(c.err_m)}</td><td>${f(c.err_deg,1)}</td></tr>`).join('')}</tbody></table>
  <div class="hint">שיאים מקומיים של ה-heatmap (NMS 8 m). לחיצה על שורה/מספר במפה מעבירה את הסריקה למועמד (ציון חי בשלב 5).</div>`,`k=${d.candidates.length}`);
 $('st-cand').querySelectorAll('tbody tr').forEach(tr=>tr.onclick=()=>{const c=d.candidates[+tr.dataset.i];setPose(c.x,c.y,c.yaw_deg);$('st-cand').querySelectorAll('tr').forEach(t=>t.classList.toggle('sel',t===tr))});
 const sh=d.candidates.filter(c=>c.coarse).map(c=>Math.hypot(c.x-c.coarse.x,c.y-c.coarse.y));
 const tf=(d.times.total-d.times.coarse)*1000;
 setStage('fine',g&&g.fine?'done':'idle',g&&g.fine?`<div class="kv"><span>שלב</span><span>${g.fine_res} m, yaw 0.5°, חלון ±3 m / ±3° סביב כל מועמד</span>
  <span>הזזה coarse→fine</span><span>${sh.length?`ממוצע ${f(sh.reduce((a,b)=>a+b,0)/sh.length)} m · נבחר ${f(sh[0])} m`:'–'}</span></div>
  <div class="hint">במפה: עיגול מקווקו = שיא coarse, קו = ההזזה, מספר = המיקום אחרי עידון. עידון NDT 3D — שלב 7 (בחירה בשלב 3).</div>`:'<span class="muted">כבוי — ההערכה היא שיא ה-coarse.</span>',g&&g.fine?`${f(tf,0)} ms`:'off');
 setStage('score','done',`<div class="kv"><span>ציון</span><span><b>${f(d.score,1)}</b> (fine + coarse)</span><span>margin</span><span>${d.margin==null?'– (מועמד יחיד)':f(d.margin,1)} <small class="muted">(לא מדד ביטחון אמין)</small></span>
  <span>הערכה</span><span>${f(d.pose.x)}, ${f(d.pose.y)} · ${f(wrap(d.pose.yaw_deg),1)}°</span></div><canvas class="chart" id="yawc"></canvas>`,`${f(d.times.total*1000,0)} ms`);
 drawYaw(d);
 if(d.requestedPrior){const p=d.requestedPrior,q=d.prior;$('kpi').insertAdjacentHTML('beforeend',`<div style="grid-column:1/-1" class="muted">דמו סטטי: חלון כתום = חיפוש מחושב מראש. פער מההשערה המבוקשת: ${f(Math.hypot(q.x-p.x,q.y-p.y),1)} m, ${f(Math.abs(wrap(q.yaw_deg-p.yaw_deg)),1)}°. התוצאות אינן חישוב חדש בנקודה המבוקשת.</div>`)}
 if(d.kind==='refine')$('kpi').insertAdjacentHTML('beforeend','<div style="grid-column:1/-1" class="muted">עידון מקומי מהמיקום הנוכחי (±3 m, ±3°)</div>')}
function drawYaw(d){const cv=$('yawc');if(!cv||!d.yaw_profile)return;const g=cv.getContext('2d'),W=cv.width=cv.clientWidth,H=cv.height=cv.clientHeight;
 const p=d.yaw_profile,a=p.yaw_deg,s=p.score,mn=Math.min(...s),mx=Math.max(...s),x0=a[0],x1=a.at(-1);
 const X=v=>8+(v-x0)/(x1-x0||1)*(W-16),Y=v=>H-14-(v-mn)/(mx-mn+1e-9)*(H-28);
 g.font='10px system-ui';g.fillStyle='#64748b';g.fillText(`פרופיל yaw בתא הנבחר: ${x0.toFixed(0)}°…${x1.toFixed(0)}°`,W-8-g.measureText(`פרופיל yaw בתא הנבחר: ${x0.toFixed(0)}°…${x1.toFixed(0)}°`).width,10);
 g.strokeStyle='#2563eb';g.lineWidth=1.5;g.beginPath();s.forEach((v,i)=>i?g.lineTo(X(a[i]),Y(v)):g.moveTo(X(a[i]),Y(v)));g.stroke();
 const vl=(v,c,lab)=>{let u=v;while(u<x0-180)u+=360;while(u>x1+180)u-=360;if(u<x0-1e-6||u>x1+1e-6)return;g.strokeStyle=c;g.setLineDash([3,2]);g.beginPath();g.moveTo(X(u),12);g.lineTo(X(u),H-12);g.stroke();g.setLineDash([]);g.fillStyle=c;g.fillText(lab,X(u)+2,H-2)};
 vl(d.prior.yaw_deg,'#60a5fa','prior');vl(deg(gt[2]),'#16a34a','GT');vl(d.pose.yaw_deg,'#ef4444','est')}
async function refine(){const [x,y]=xy(pose.getLatLng());await runLoc({prior:{x,y,radius:3,yaw_deg:pose.yaw,yaw_range_deg:3},kind:'refine'})}
async function randomTrial(){if(!list.length)return;cur=Math.floor(Math.random()*list.length);$('fslider').value=cur;const k=list[cur];
 const d=await loadScan(FR.ts[k],false);if(!d)return;noisyPrior();drawPrior();const p=priorObj();setPose(p.x,p.y,p.yaw_deg);map.setView(ll(FR.x[k],FR.y[k]),Math.max(map.getZoom(),4.5));runLoc()}

// ---------- batch ----------
async function runBatch(){const ev=$('bevery').checked&&!$('bfix').checked;G.batch.clearLayers();$('bjson').disabled=true;$('brun').disabled=true;
 const n=ev?list.length:+$('bn').value,nv=selVariants().length*selDevs().reduce((a,d)=>a+(d==='cpu'?(selThr()||[1]).length:1),0),t0=performance.now();$('bcmp').innerHTML='';const tick=setInterval(()=>{$('bsum').innerHTML=`<span class="muted">רץ… ${((performance.now()-t0)/1000).toFixed(0)} שנ' (${n.toLocaleString()} ניסויים × ${nv} מודלים, הגדרות${selDevs().includes('cpu')?' · CPU איטי פי ~10':''})</span>`},500);
 busy('batch',`אצווה: ${n} ניסויים${!$('bndt').disabled&&$('bndt').value!=='off'?' + NDT':''}…`);
 try{const d=await J('/api/batch',{split:$('pool').value,queries_only:$('qonly').checked,n:+$('bn').value,every:ev,seed:+$('bseed').value,ts:$('bfix').checked?lastTs:null,pos_err:+$('nerr').value,radius:+$('prad').value,yaw_err:+$('nyaw').value,yaw_range:+$('pyr').value,coarse_res:+$('cres').value,variants:selVariants(),devices:selDevs(),threads:thr(),threads_sweep:selThr(),workers:Math.max(1,+$('bwork').value||6),ndt:$('bndt').disabled?'off':$('bndt').value,ndt_preset:$('ndtp').value,...(selVariants().some(isSem)?{lidar_model:$('lmodel').value,lidar_intensity:$('limode').value,lidar_source:$('lsrc').value}:{})});
  batchData=d;showCmp(d);showRun(0)}
 catch(e){$('bsum').innerHTML=`<span class="bad">${e.message}</span>`;toast(e.message)}
 finally{clearInterval(tick);busy('batch');$('brun').disabled=false}}
function selDevs(){const v=[...document.querySelectorAll('.bd:checked')].map(e=>e.value);return v.length?v:[dev()]}
function selThr(){const v=$('bthr').value.split(/[ ,]+/).map(Number).filter(n=>n>0).map(Math.round);return v.length?[...new Set(v)]:null}
function selVariants(){const v=[...document.querySelectorAll('.bv:checked')].map(e=>e.value);return v.length?v:[variant()]}
function showCmp(d){const R=d.runs||[{variant:d.summary.variant,rows:d.rows,summary:d.summary}];
 if(R.length<2){$('bcmp').innerHTML='';return}
 R.forEach(r=>{r.st=batchStats(r)});const best=(k,lo)=>{const v=R.map(r=>r.summary[k]);return lo?Math.min(...v):Math.max(...v)},bst=k=>Math.max(...R.map(r=>r.st[k])),bstl=k=>Math.min(...R.map(r=>r.st[k])),pc=(s,k)=>(100*s[k]/R[0].summary.n).toFixed(1)+'%';
 const b1=bst('ok_th'),b2=bst('ok_loose'),bg=bstl('gross_th'),bm=bstl('median_m'),bt=best('median_t_match',1),bf=best('fps');
 $('bcmp').innerHTML=`<div class="muted">השוואת הגדרות · ${R[0].summary.n} ניסויים זהים · לחצו על שורה לפירוט</div><table><thead><tr><th>מודל · משאב</th><th>${thTxt()}</th><th>&lt;${2*TH.m} m</th><th>gross &gt;${TH.gross}</th><th>חציון m</th><th title="חציון זמן match (p90 בריחוף)">match ms</th><th title="חציון דיסק+BEV">prep ms</th><th title="סריקות לשנייה בפועל">fps</th>${R.some(hasNdt)?`<th title="אחוז ההצלחה של ה-FFT לבדו באותה ריצה (לפני NDT)">FFT בלבד</th><th>NDT ms</th>`:''}</tr></thead><tbody>${R.map((r,i)=>{const s=r.summary,fs=hasNdt(r)?batchStats(r,true):null;
  return `<tr data-i="${i}" class="${i===0?'sel':''}"><td style="text-align:right">${rlabel(r)} ${vbadge(r.variant)}${s.flat>s.n/2?' <span class="note" title="רוב הציונים שטוחים — המפה ריקה באזור">⚠</span>':''}</td><td class="${r.st.ok_th===b1?'best':''}">${pc(r.st,'ok_th')}</td><td class="${r.st.ok_loose===b2?'best':''}">${pc(r.st,'ok_loose')}</td><td class="${r.st.gross_th===bg?'best':''}">${pc(r.st,'gross_th')}</td><td class="${r.st.median_m===bm?'best':''}">${f(r.st.median_m)}</td><td class="${s.median_t_match===bt?'best':''}" title="p90 ${f((s.p90_t_match??0)*1000,0)} ms">${f((s.median_t_match??s.median_t_s)*1000,0)}</td><td>${f((s.median_t_prep??0)*1000,0)}</td><td class="${s.fps===bf?'best':''}">${f(s.fps??0,1)}</td>${R.some(hasNdt)?`<td>${fs?pc(fs,'ok_th'):'–'}</td><td>${fs?f(s.median_t_ndt*1000,0):'–'}</td>`:''}</tr>`}).join('')}</tbody></table>
  <div class="hint">⚠ = ציון שטוח ברוב הניסויים (אין כיסוי של קווי המתאר באזור). תוצאות val בלבד — preliminary.</div>`;
 $('bcmp').querySelectorAll('tbody tr').forEach(tr=>tr.onclick=()=>{$('bcmp').querySelectorAll('tr').forEach(t=>t.classList.toggle('sel',t===tr));showRun(+tr.dataset.i)})}
let batchIdx=0;
function showRun(i){const d=batchData,R=d.runs||[{variant:d.summary.variant,rows:d.rows,summary:d.summary}],run=R[i];batchRun=run;batchIdx=i;G.batch.clearLayers();
 {const s=run.summary,st=batchStats(run),pc=v=>(100*v/s.n).toFixed(1)+'%';
  $('bsum').innerHTML=`<div class="kpi"><div class="ok"><b>${pc(st.ok_th)}</b><small>${thTxt()} (${st.ok_th}/${s.n})</small></div><div><b>${pc(st.ok_loose)}</b><small>&lt;${2*TH.m} m</small></div><div class="${st.gross_th?'bad':'ok'}"><b>${pc(st.gross_th)}</b><small>gross &gt;${TH.gross} m</small></div>
   <div><b>${f(st.median_m)} m</b><small>חציון שגיאה</small></div><div><b>${f((s.median_t_match??s.median_t_s)*1000,0)} ms</b><small>match (p90 ${f((s.p90_t_match??0)*1000,0)})</small></div><div><b>${f((s.median_t_prep??0)*1000,0)} ms</b><small>prep (דיסק+BEV)</small></div><div><b>${f(s.wall_s,1)} s</b><small>זמן כולל · ${f(s.fps??0,1)} fps</small></div>
   ${hasNdt(run)?(()=>{const fs=batchStats(run,true);return `<div style="grid-column:1/-1" class="ndtline">FFT בלבד <b>${pc(fs.ok_th)}</b> (חציון ${f(fs.median_m)} m) → <b>אחרי NDT ${pc(st.ok_th)}</b> (חציון ${f(st.median_m)} m) · NDT ${d.params?.ndt==='all'?'ndt5':'ndt1'} חציון ${f(s.median_t_ndt*1000,0)} ms (p90 ${f(s.p90_t_ndt*1000,0)}) · השתפרו ${run.rows.filter(r=>isOk(r.err_m,r.err_deg)&&!isOk(r.fft_err_m,r.fft_err_deg)).length}, הורעו ${run.rows.filter(r=>!isOk(r.err_m,r.err_deg)&&isOk(r.fft_err_m,r.fft_err_deg)).length}</div>`})():''}
   <div style="grid-column:1/-1" class="muted">מודל: <b>${vlabel(run.variant)}</b>${vbadge(run.variant)} · משאב: <b>${devlabel(run.device||s.device)}${(run.device||s.device)==='cpu'?' ×'+(run.threads??s.threads)+' threads':''}</b> · ${s.workers??6} prefetch workers</div></div>`;
  const rows=run.rows,nd=hasNdt(run);hist(rows);$('bjson').disabled=false;
  document.querySelector('#btbl thead').innerHTML=`<tr><th>#</th><th>ts</th><th title="המיקום האמיתי (GT) של הסריקה, x,y במטרים">GT x,y</th><th title="ההערכה הסופית${nd?' (אחרי NDT)':''}">הערכה x,y${nd?' (NDT)':''}</th><th>err m</th><th>err °</th>${nd?'<th title="הערכת ה-FFT לבדו">FFT x,y</th><th title="שגיאת ה-FFT לבדו">FFT m</th>':''}<th>margin</th><th>ms</th></tr>`;
  const xy_=p=>`${f(p.x,1)}, ${f(p.y,1)}`;
  $('btab').innerHTML=rows.map(r=>`<tr data-i="${r.i}" class="${isOk(r.err_m,r.err_deg)?'ok':'bad'}"><td>${r.i}</td><td class="ltr">${r.split[0]}·${r.ts.slice(-6)}</td><td class="ltr">${xy_(r.gt)}</td><td class="ltr">${xy_(r.pose)}</td><td>${f(r.err_m)}</td><td>${f(r.err_deg,1)}</td>${nd?`<td class="ltr">${xy_(r.fft_pose)}</td><td class="${isOk(r.fft_err_m,r.fft_err_deg)?'ok':'bad'}">${f(r.fft_err_m)}</td>`:''}<td>${f(r.margin,1)}</td><td>${f(r.t_s*1000,0)}</td></tr>`).join('');
  rows.forEach(r=>{const o=isOk(r.err_m,r.err_deg),c=o?'#16c60c':'#f00',g=ll(r.gt.x,r.gt.y),e=ll(r.pose.x,r.pose.y);
   const tip=`#${r.i} · GT ${f(r.gt.x,1)}, ${f(r.gt.y,1)} · ${f(wrap(r.gt.yaw_deg),0)}°<br>הערכה${nd?' (NDT)':''} ${f(r.pose.x,1)}, ${f(r.pose.y,1)} · ${f(r.err_m)} m`+(nd?`<br>FFT ${f(r.fft_pose.x,1)}, ${f(r.fft_pose.y,1)} · ${f(r.fft_err_m)} m`:'');
   if(!o||rows.length<400)L.polyline([g,e],{color:c,weight:2}).addTo(G.batch);
   if(nd&&rows.length<400)L.polyline([ll(r.fft_pose.x,r.fft_pose.y),e],{color:'#0369a1',weight:1.5,dashArray:'3 3'}).addTo(G.batch);
   if(nd)L.circleMarker(ll(r.fft_pose.x,r.fft_pose.y),{radius:3,color:'#0369a1',fillOpacity:0,weight:1.5}).addTo(G.batch);
   L.circleMarker(e,{radius:3,color:c}).addTo(G.batch);
   if($('bgt').checked){const m=L.circleMarker(g,{radius:5,color:'#14532d',weight:2,fillColor:'#22c55e',fillOpacity:.9}).addTo(G.batch);m.bindTooltip(rows.length<=80?String(r.i):'',{permanent:rows.length<=80,direction:'top',className:'gtlab',offset:[0,-4]});m.bindPopup(tip)}
   else L.circleMarker(e,{radius:9,opacity:0,fillOpacity:0}).addTo(G.batch).bindPopup(tip)});
  document.querySelectorAll('#btab tr').forEach(tr=>tr.onclick=()=>openBatchRow(rows[+tr.dataset.i],tr));
  document.querySelectorAll('#btbl th').forEach((th,j)=>th.onclick=()=>sortBatch(j))}}
$('bgt')&&($('bgt').onchange=()=>{if(batchData)showRun(batchIdx)});
function hist(rows){const c=$('bhist');c.hidden=false;const W=c.width=c.clientWidth,H=c.height=c.clientHeight,g=c.getContext('2d');
 const B=[['<0.5',0,.5],['0.5–1',.5,1],['1–2',1,2],['2–5',2,5],['5–10',5,10],['>10',10,1e9]],cnt=B.map(b=>rows.filter(r=>r.err_m>=b[1]&&r.err_m<b[2]).length),mx=Math.max(...cnt,1),bw=W/B.length;
 g.font='10px system-ui';g.textAlign='center';B.forEach((b,i)=>{const h=(H-26)*cnt[i]/mx;g.fillStyle=b[1]<TH.m?'#16a34a':b[1]<TH.gross?'#d97706':'#dc2626';g.fillRect(i*bw+4,H-14-h,bw-8,h);g.fillStyle='#334155';g.fillText(b[0]+' m',i*bw+bw/2,H-3);g.fillText(cnt[i],i*bw+bw/2,H-17-h)})}
let sortDir=1;function sortBatch(j){if(!batchRun)return;const K=[r=>r.i,r=>r.ts,r=>r.gt.x,r=>r.pose.x,r=>r.err_m,r=>r.err_deg,...(hasNdt(batchRun)?[r=>r.fft_pose.x,r=>r.fft_err_m]:[]),r=>r.margin??-1e9,r=>r.t_s],key=K[j];sortDir=-sortDir;
 const tb=$('btab'),rows=[...tb.rows];rows.sort((a,b)=>{const A=key(batchRun.rows[+a.dataset.i]),Bv=key(batchRun.rows[+b.dataset.i]);return (A>Bv?1:A<Bv?-1:0)*sortDir});rows.forEach(r=>tb.appendChild(r))}
async function openBatchRow(r,tr){if(!$('ndt').disabled){$('ndt').value=r.fft_err_m!=null?(batchData.params?.ndt||'best'):'off'}if(r.variant&&r.variant!==variant()){$('variant').value=r.variant;showVinfo()}if(r.device){$('rdev').value=r.device;updTag();if(r.threads)$('thr').value=r.threads}document.querySelectorAll('#btab tr').forEach(t=>t.classList.remove('sel'));tr.classList.add('sel');
 const k=FR.ts.indexOf(r.ts);let i=list.indexOf(k);if(i>=0){cur=i;$('fslider').value=i}
 const d=await loadScan(r.ts,false);if(!d)return;const p=r.prior;setPriorXY(p.x,p.y,p.yaw_deg);$('prad').value=p.radius;$('pyr').value=p.yaw_range_deg;drawPrior();
 setPose(p.x,p.y,p.yaw_deg);map.setView(ll(r.gt.x,r.gt.y),Math.max(map.getZoom(),4.5));runLoc({prior:p})}
function dlBatch(){if(!batchData)return;const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(batchData,null,1)],{type:'application/json'}));
 a.download=`ortholoc_batch_${$('pool').value}_seed${$('bseed').value}.json`;a.click()}

init().catch(e=>{busy('init');toast('שגיאה באתחול: '+e.message)});
