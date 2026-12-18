/* Browse original measurements without normalizing unrelated study schemas. */
(()=>{
'use strict';
const el=id=>document.getElementById(id), PAGE=50;
let manifest, items=[], filtered=[], page=0, active=null, data=null, current=null, columns=[], tableRows=[], rowPage=0, request=0, trail=[];
const text=(tag,value)=>{const n=document.createElement(tag);n.textContent=value;return n};
const size=n=>n>=1e6?(n/1e6).toFixed(2)+' MB':n>=1e3?(n/1e3).toFixed(1)+' KB':n+' B';
function status(message){el('dataset-status').textContent=message}
function link(label,href,download=false){const a=text('a',label);a.href=href;if(download)a.download='';else{a.target='_blank';a.rel='noopener'}return a}
function parseExactJSON(raw){
 // Keep numeric tokens as their original text, including integers above 2^53.
 const parts=[];let i=0,start=0;
 while(i<raw.length){
  if(raw[i]==='"'){i++;while(i<raw.length){if(raw[i]==='\\'){i+=2;continue}if(raw[i++]==='"')break}continue}
  if(raw[i]==='-'||(raw[i]>='0'&&raw[i]<='9')){parts.push(raw.slice(start,i));const begin=i;while(i<raw.length&&/[0-9eE+.\-]/.test(raw[i]))i++;const token=raw.slice(begin,i);if(!/^-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+\-]?\d+)?$/.test(token))throw Error('Invalid JSON number');parts.push(JSON.stringify(token));start=i;continue}
  i++;
 }
 parts.push(raw.slice(start));return JSON.parse(parts.join(''));
}
function parseCSV(content,delimiter=','){
 const rows=[];let row=[],cell='',quoted=false;
 for(let i=0;i<content.length;i++){
  const c=content[i];
  if(c==='"'){if(quoted&&content[i+1]==='"'){cell+='"';i++}else if(quoted||cell===''){quoted=!quoted}else cell+=c}
  else if(c===delimiter&&!quoted){row.push(cell);cell=''}
  else if((c==='\n'||c==='\r')&&!quoted){if(c==='\r'&&content[i+1]==='\n')i++;row.push(cell);if(row.some(v=>v!==''))rows.push(row);row=[];cell=''}
  else cell+=c;
 }
 if(quoted)throw Error('Unterminated quoted CSV field');
 if(cell!==''||row.length){row.push(cell);rows.push(row)}
 return rows;
}
function filter(){const q=el('evidence-search').value.toLowerCase(),study=el('evidence-study').value,kind=el('evidence-kind').value;
 filtered=items.filter(e=>(!study||e.study===study)&&(!kind||e.kind===kind)&&[e.path,e.member||'',...(e.columns||[])].join(' ').toLowerCase().includes(q));page=0;renderList()}
function renderList(){el('evidence-count').textContent=`${filtered.length.toLocaleString()} matching files / records. Page ${page+1} of ${Math.max(1,Math.ceil(filtered.length/PAGE))}.`;
 el('evidence-files').replaceChildren(...filtered.slice(page*PAGE,(page+1)*PAGE).map(e=>{const tr=document.createElement('tr');const td=document.createElement('td');const button=text('button',e.member?e.path+' :: '+e.member:e.path);button.className='file-button';button.onclick=()=>open(e);td.append(button);tr.append(td,text('td',e.study),text('td',e.kind),text('td',size(e.bytes)),text('td',e.rows===undefined?'—':e.rows.toLocaleString()));return tr}));
 el('evidence-prev').disabled=page===0;el('evidence-next').disabled=(page+1)*PAGE>=filtered.length;
}
async function open(entry){const token=++request;active=entry;data=null;current=null;trail=[];el('record-search').value='';el('dataset-view').replaceChildren();el('dataset-title').textContent=entry.member?entry.path+' :: '+entry.member:entry.path;el('dataset-links').replaceChildren(link('Repository source',entry.source),text('span',' · Git blob SHA: '+entry.sha));
 if(!entry.local){status('This artifact is indexed. Open its repository source to view the original report, figure, code, log, or archive.');el('dataset-navigation').replaceChildren();el('record-pagination').hidden=true;return}
 el('dataset-links').append(text('span',' · '),link('Download original data',entry.local,true));status('Loading original data…');
 try{const r=await fetch(entry.local);if(!r.ok)throw Error('HTTP '+r.status);const raw=await r.text();if(token!==request)return;
  if(['.csv','.tsv'].includes(entry.extension)){const parsed=parseCSV(raw.replace(/^\uFEFF/,''),entry.extension==='.tsv'?'\t':',');columns=parsed.shift()||[];tableRows=parsed;data={csv:true};current=data;renderTable()}
  else{data=['.jsonl','.ndjson'].includes(entry.extension)?raw.split(/\r?\n/).filter(s=>s.trim()).map(s=>parseExactJSON(s)):parseExactJSON(raw);current=data;renderJSON()}
 }catch(error){if(token===request){status('Unable to preview: '+error.message+'. The repository source remains available.');el('dataset-view').replaceChildren()}}
}
function navigate(){const nav=el('dataset-navigation');nav.replaceChildren();if(trail.length){const b=text('button','Back to parent');b.onclick=()=>{trail.pop();current=data;for(const k of trail)current=current[k];el('record-search').value='';renderJSON()};nav.append(b)}nav.append(text('span','Location: root'+trail.map(k=>' / '+k).join('')))}
function cellValue(v){return v===null?'null':typeof v==='object'?JSON.stringify(v):String(v)}
function renderJSON(){navigate();rowPage=0;
 if(Array.isArray(current)){
  if(current.every(x=>x&&typeof x==='object'&&!Array.isArray(x))){columns=[...new Set(current.flatMap(x=>Object.keys(x)))];tableRows=current.map(x=>columns.map(k=>Object.hasOwn(x,k)?cellValue(x[k]):''))}
  else{columns=['Index','Value'];tableRows=current.map((x,i)=>[String(i),cellValue(x)])}
  renderTable();return;
 }
 if(current!==null&&typeof current==='object'){
  el('record-pagination').hidden=true;const q=el('record-search').value.toLowerCase();const keys=Object.keys(current).filter(k=>(k+' '+(typeof current[k]==='object'?'':String(current[k]))).toLowerCase().includes(q));status(`${keys.length} fields at this location. Open nested objects or arrays to inspect all records.`);
  const wrap=document.createElement('div');const table=document.createElement('table');table.append(Object.assign(document.createElement('thead'),{innerHTML:'<tr><th>Field</th><th>Value</th></tr>'}));const body=document.createElement('tbody');
  keys.forEach(k=>{const tr=document.createElement('tr');const v=current[k];tr.append(text('td',k));const td=document.createElement('td');if(v&&typeof v==='object'){const b=text('button',Array.isArray(v)?`Open array (${v.length} records)`:`Open object (${Object.keys(v).length} fields)`);b.onclick=()=>{trail.push(k);current=v;el('record-search').value='';renderJSON()};td.append(b)}else td.textContent=cellValue(v);tr.append(td);body.append(tr)});table.append(body);wrap.className='tablewrap';wrap.append(table);el('dataset-view').replaceChildren(wrap);return;
 }
 status('Scalar JSON value.');el('record-pagination').hidden=true;el('dataset-view').replaceChildren(text('pre',cellValue(current)));
}
function renderTable(){if(data?.csv)el('dataset-navigation').replaceChildren();const q=el('record-search').value.toLowerCase();const matched=tableRows.filter(r=>!q||r.some(v=>String(v).toLowerCase().includes(q)));rowPage=Math.max(0,Math.min(rowPage,Math.ceil(matched.length/PAGE)-1));status(`${matched.length.toLocaleString()} of ${tableRows.length.toLocaleString()} rows · ${columns.length} columns · page ${rowPage+1} of ${Math.max(1,Math.ceil(matched.length/PAGE))}. Values retain original source units and precision.`);
 const table=document.createElement('table'),head=document.createElement('thead'),tr=document.createElement('tr');columns.forEach(c=>tr.append(text('th',c)));head.append(tr);table.append(head);const body=document.createElement('tbody');matched.slice(rowPage*PAGE,(rowPage+1)*PAGE).forEach(row=>{const tr=document.createElement('tr');row.forEach(v=>tr.append(text('td',v)));body.append(tr)});table.append(body);const wrap=document.createElement('div');wrap.className='tablewrap';wrap.append(table);el('dataset-view').replaceChildren(wrap);el('record-pagination').hidden=false;el('record-prev').disabled=rowPage===0;el('record-next').disabled=(rowPage+1)*PAGE>=matched.length;
}
el('evidence-prev').onclick=()=>{page--;renderList()};el('evidence-next').onclick=()=>{page++;renderList()};el('record-prev').onclick=()=>{rowPage--;renderTable()};el('record-next').onclick=()=>{rowPage++;renderTable()};
['evidence-study','evidence-kind'].forEach(id=>el(id).onchange=filter);el('evidence-search').oninput=filter;
el('record-search').oninput=()=>{rowPage=0;if(data?.csv||Array.isArray(current))renderTable();else if(current!==null)renderJSON()};
fetch('data/inventory.json').then(r=>{if(!r.ok)throw Error('Coverage inventory is not built');return r.json()}).then(m=>{manifest=m;items=m.entries;const s=m.stats;el('coverage-summary').textContent=`${s.structured_files.toLocaleString()} structured files across ${s.studies} study directories; ${s.archive_members} structured members from ${s.archives} ZIP archives; ${s.tracked_files.toLocaleString()} tracked files indexed. Snapshot ${m.revision.slice(0,12)}.`;el('coverage-definition').textContent=m.coverage+' Exclusions: '+m.exclusions.join('; ')+'.';
 el('evidence-study').append(...[...new Set(items.map(x=>x.study))].sort().map(v=>new Option(v,v)));el('evidence-kind').append(...[...new Set(items.map(x=>x.kind))].sort().map(v=>new Option(v,v)));const tbody=el('coverage-studies');Object.entries(s.by_study).forEach(([study,count])=>{const tr=document.createElement('tr');tr.append(text('td',study),text('td',String(count)));tbody.append(tr)});el('inventory-download').href='data/inventory.json';filter();
}).catch(e=>{el('coverage-summary').textContent=e.message+'. Run python3 scripts/build_experiment_dashboard.py --output /tmp/phasemoe-dashboard from the repository root, then serve that output directory.'});
})();
