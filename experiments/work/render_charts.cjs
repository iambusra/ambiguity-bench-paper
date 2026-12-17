const sharp=require('sharp');
const fs=require('fs');const path=require('path');
(async()=>{for(const file of fs.readdirSync('outputs/sarcasm-analysis/figures').filter(x=>x.endsWith('.svg'))){const p=path.join('outputs/sarcasm-analysis/figures',file);await sharp(p,{density:150}).png().toFile(p.replace('.svg','.png'));}console.log('Rendered six charts.');})();
