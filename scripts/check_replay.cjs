/* Offline component test. No server or data uploads. */
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict')
const html = fs.readFileSync('reports/replay.html','utf8')
class Node {
  constructor(){ this.children=[];this.style={};this.textContent='';this.attributes={} }
  append(n){this.children.push(n)}
  appendChild(n){this.append(n)}
  insertRow(){const row=new Node();this.append(row);return row}
  setAttribute(k,v){this.attributes[k]=v}
  add(n){this.append(n)}
  replaceChildren(){this.children=[]}
}
class Option extends Node {constructor(label,value){super();this.value=value;this.textContent=label}}
const elements={}
for(const item of html.matchAll(/ id="([^"]+)"/g)) elements[item[1]]=new Node()
elements.data.textContent=html.split('id="data">')[1].split('</script>')[0]
const sandbox={Node,Option,Image:Node,location:{},document:{getElementById:id=>elements[id],createElement:()=>new Node()}}
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],sandbox)
let visits=0
for(const b of elements.choices.children){
  if(b.disabled)continue
  b.onclick()
  for (const opt of elements.mode.children) {
    elements.mode.onchange({target:{value:opt.value}})
    for(const stage of elements.stages.children) stage.onclick()
    assert(elements.view.src.startsWith('data:image/png;base64,'))
    assert(elements.trace.textContent.includes('标准答案'))
    if(!elements.box.hidden)assert(elements.crop.children[0].src.startsWith('data:image/png;base64,'))
    visits++
  }
}
for(const b of elements.tabs.children){b.onclick();assert(elements.values.children[0].children.length>=4)}
for (const row of elements.draws.children[0].children.slice(1)) row.children[0].children[0].onclick()
assert.equal(sandbox.location.hash,'episodes')
assert(viewsSafe())
function viewsSafe(){return !/<script[^>]+src=|<iframe|https?:\/\/(?!www\.w3\.org)/i.test(html)}
console.log('Replay paths',visits,'tabs',elements.tabs.children.length,'training draws',elements.draws.children[0].children.length-1)
