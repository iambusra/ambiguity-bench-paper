import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import vm from 'node:vm';
import test from 'node:test';
test('synthetic preview disables uploads and links only synthetic pairs',async()=>{
 const context={window:{}};vm.runInNewContext(await fs.readFile(new URL('../config.js',import.meta.url),'utf8'),context);
 const config=context.window.STUDY_CONFIG;
 assert.equal(config.collectionEnabled,false);assert.match(config.prolificCompletionCode,/^REPLACE_/);
 const items=JSON.parse(await fs.readFile(new URL('../'+config.itemsUrl,import.meta.url),'utf8'));
 const assignments=JSON.parse(await fs.readFile(new URL('../'+config.assignmentsUrl,import.meta.url),'utf8'));
 assert.equal(items.length,2);assert.equal(config.itemsPerParticipant,2);
 assert.ok(items.every(item=>item.source==='synthetic_demo'&&item.pair_id.startsWith('synthetic_')));
 assert.deepEqual(assignments.conditions[0].pair_ids,items.map(item=>item.pair_id));
 assert.ok(items.every(item=>item.interpretation_1!==item.interpretation_2));
});
