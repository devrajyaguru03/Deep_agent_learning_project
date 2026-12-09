"""Exercise dashboard controls offline with a minimal DOM and mocked fetch."""

import re
import shutil
import subprocess

import pytest

from app.log_viewer import VIEWER_PATH


def test_dashboard_controls_and_connection_recovery():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to exercise the dashboard JavaScript")
    script = re.search(r"<script>(.*?)</script>", VIEWER_PATH.read_text(), re.DOTALL)[1]
    harness = r"""
const assert = require('node:assert/strict');
class Element {
  constructor() {this.children=[]; this.value=''; this.checked=true; this.textContent='';}
  append(...children) {this.children.push(...children);}
  replaceChildren(...children) {this.children=children;}
  insertRow() {const row=new Element(); this.append(row); return row;}
  insertCell() {const cell=new Element(); this.append(cell); return cell;}
  click() {this.clicked=true;}
}
const elements = {};
const document = {
  getElementById(id) {return elements[id] ||= new Element();},
  createElement() {return new Element();}
};
document.getElementById('level').value='ALL';
let tick, requests=0, fail=false;
const setInterval = fn => {tick=fn;};
const sample = [
  {timestamp:'now',level:'INFO',message:'request_completed',route:'/threads',request_id:'abc'},
  {timestamp:'now',level:'ERROR',message:'<img src=x onerror=alert(1)>',request_id:'xyz'}
];
const fetch = async () => {requests++; if(fail) throw Error('offline'); return {ok:true,json:async()=>({events:sample})};};
"""
    checks = r"""
(async () => {
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(el('events').children.length,2);
  el('pause').onclick();
  const count=requests; tick(); assert.equal(requests,count);
  assert.equal(el('pause').textContent,'Resume');
  el('level').value='ERROR'; el('level').onchange();
  assert.equal(shown.length,1);
  const summary=el('events').children[0].children[2].children[0].children[0];
  assert.equal(summary.textContent,sample[1].message);
  el('search').value='abc'; el('search').oninput(); assert.equal(shown.length,0);
  el('level').value='ALL'; el('level').onchange(); assert.equal(shown.length,1);
  let exported;
  URL.createObjectURL = blob => {exported=blob; return 'blob:test';};
  URL.revokeObjectURL = () => {};
  el('download').onclick();
  assert.deepEqual(JSON.parse(await exported.text()),[sample[0]]);
  fail=true; await refresh(); assert.match(el('status').textContent,/Unable to load/);
  fail=false; el('pause').onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.match(el('status').textContent,/Live/);
})().catch(error => {console.error(error); process.exitCode=1;});
"""
    result = subprocess.run(
        [node, "-e", harness + script + checks],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
