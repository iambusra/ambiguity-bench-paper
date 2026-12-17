import http from 'node:http';
import {readFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const allowed=new Set(['index.html','styles.css','config.js','experiment.js','recording-trial.js','fixtures/synthetic-items.json','fixtures/synthetic-assignments.json']);
const mime={'.html':'text/html','.css':'text/css','.js':'text/javascript','.json':'application/json'};
const server=http.createServer(async(req,res)=>{
  if(req.method!=='GET'&&req.method!=='HEAD'){res.writeHead(405);res.end('Preview does not accept uploads');return;}
  const name=new URL(req.url,'http://localhost').pathname.slice(1)||'index.html';
  if(!allowed.has(name)){res.writeHead(404);res.end('Not found');return;}
  try{const data=await readFile(path.join(root,name));res.writeHead(200,{'Content-Type':mime[path.extname(name)]||'application/octet-stream','Cache-Control':'no-store'});res.end(req.method==='HEAD'?undefined:data);}
  catch{res.writeHead(404);res.end('Not found');}
});
server.listen(Number(process.env.PORT||8000),'127.0.0.1',()=>console.log(`Synthetic preview: http://127.0.0.1:${server.address().port}/?DEMO=1`));
for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>server.close());
