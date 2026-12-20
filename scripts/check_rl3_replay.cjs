/* Offline component test. No server or data uploads. */
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict')
const html = fs.readFileSync('reports/rl3/replay.html','utf8')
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
const data = JSON.parse(elements.data.textContent)
assert.equal(elements.q.textContent,data.examples[Number(elements.pick.value)].task.question)
assert.equal(elements.pick.children.length, data.examples.length)
assert(data.examples.length > 0)
let visits=0, cropped=0
for (const opt of elements.pick.children) {
  elements.pick.onchange({target:{value:opt.value}})
  const sample=data.examples[opt.value]
  assert.equal(elements.q.textContent,sample.task.question)
  assert.equal(elements.modes.children.length,4)
  for(const [index,button] of elements.modes.children.entries()) {
    button.onclick()
    const r=sample.modes[['early','late','direct','forced'][index]]
    assert.equal(elements.full.src,data.assets[sample.preview])
    assert(elements.full.src.startsWith('data:image/png;base64,'))
    assert.equal(elements.rect.hidden,!r.call)
    assert(elements.verdict.textContent.includes('参考答案 '+sample.task.answer))
    assert(elements.raw.textContent.includes(sample.task.sample_id))
    if(r.call) {
      assert.equal(elements.crop.children.length,1)
      assert.equal(elements.crop.children[0].src,data.assets[r.photo])
      assert(elements.crop.children[0].src.startsWith('data:image/png;base64,'))
      for(const k of ['left','top','width','height']) {
        const value=parseFloat(elements.rect.style[k])
        assert(value>=0 && value<=100)
      }
      cropped++
    } else {
      assert.equal(elements.crop.children.length,0)
      assert.equal(elements.crop.textContent,'未执行放大')
    }
    visits++
  }
}
assert.equal(elements.splits.children.length,2)
for (const [index,b] of elements.splits.children.entries()){
  b.onclick()
  const gain=data.intervals.find(r=>r.split===['fresh','test'][index]&&r.comparison==='F200 avg vs F50 avg'&&r.metric==='actual')
  const choice=data.intervals.find(r=>r.split===['fresh','test'][index]&&r.comparison==='F200 vs random'&&r.metric==='chosen')
  assert(elements.gain.textContent.includes(gain.pp.toFixed(2)))
  assert(elements.choice.textContent.includes(choice.pp.toFixed(2)))
  const rows=elements.scores.children[0].children
  assert.equal(rows.length,10)
  const subset=data.results.filter(r=>r.split===['fresh','test'][index])
  for(const [i,t] of subset.entries()){
    const cells=rows[i+1].children
    assert.equal(cells.length,7)
    assert.equal(cells[0].textContent,t.model)
    assert.equal(cells[1].textContent,t.ok+' / '+t.n)
    assert.equal(cells[2].textContent,t.calls)
  }
}
assert(!/<script[^>]+src=|<iframe|https?:\/\/(?!www\.w3\.org)/i.test(html))
assert.equal((html.match(/<svg /g)||[]).length,4)
console.log('Verified',data.examples.length,'examples,',visits,'paths,',cropped,'crops, 2 score tables, 4 charts')
