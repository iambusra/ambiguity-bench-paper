import assert from "node:assert/strict";
import fs from "node:fs/promises";
import test from "node:test";

const canonicalPath=process.env.AMBIGUITY_STUDY_ITEMS;
test("external canonical stimuli contain complete unique interpretation pairs",{
 skip:canonicalPath?false:"Set AMBIGUITY_STUDY_ITEMS to an external reviewed study-item JSON; dataset is not bundled."
},async()=>{
 const items=JSON.parse(await fs.readFile(canonicalPath,"utf8"));
 assert.ok(items.length>0);
 assert.equal(new Set(items.map(item=>item.pair_id)).size,items.length);
 for(const item of items){
  assert.ok(item.pair_id);assert.ok(item.text);assert.ok(item.interpretation_1);assert.ok(item.interpretation_2);
  assert.notEqual(item.interpretation_1,item.interpretation_2);
 }
});
