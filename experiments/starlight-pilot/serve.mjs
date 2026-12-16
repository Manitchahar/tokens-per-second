import fs from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const port = Number(process.env.PILOT_PORT || 4331);
if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new Error('PILOT_PORT must be a local user port.');
const root = fs.realpathSync(fileURLToPath(new URL('./dist/', import.meta.url)));
const base = '/tokens-per-second/';
const first = base+'docs-preview/press-enter/';
const live = 'https://manitchahar.github.io';
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json; charset=utf-8','.svg':'image/svg+xml','.wasm':'application/wasm','.woff2':'font/woff2'};
if (!fs.existsSync(path.join(root,'docs-preview','press-enter','index.html'))) throw new Error('The isolated pilot has not been built.');
const server=createServer((req,res)=>{
  if(req.method!=='GET'&&req.method!=='HEAD'){res.writeHead(405).end();return;}
  let request;
  try { request=new URL(req.url,'http://127.0.0.1:'+port); }
  catch { res.writeHead(400).end();return; }
  if (request.pathname==='/' || request.pathname===base.slice(0,-1) || request.pathname===base) {res.writeHead(302,{Location:first}).end();return;}
  if(request.pathname===first.slice(0,-1)){res.writeHead(308,{Location:first}).end();return;}
  if(!request.pathname.startsWith(base)){res.writeHead(404).end('Pilot route not found.');return;}
  let rel;
  try {rel=decodeURIComponent(request.pathname.slice(base.length));}
  catch {res.writeHead(400).end();return;}
  if(rel.includes('..')||rel.includes('\\')||rel.includes(':')){res.writeHead(400).end();return;}
  if(rel.endsWith('/')) rel+='index.html';
  const f=path.resolve(root,rel);
  const mayServe = f.startsWith(root + path.sep) && fs.existsSync(f);
  const asset = mayServe ? fs.realpathSync(f) : null;
  if (asset && !asset.startsWith(root + path.sep)) { res.writeHead(404).end(); return; }
  if (asset && fs.statSync(asset).isFile()) {
    res.writeHead(200,{'Content-Type':types[path.extname(asset)]||'application/octet-stream','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});
    if(req.method==='HEAD'){res.end();return;}
    fs.createReadStream(asset).pipe(res);
    return;
  }
  if (/^(learn|labs|cheatsheets|tools|glossary|notes)(\/|$)/.test(rel)){
    res.writeHead(302,{Location:live+request.pathname}).end();
    return;
  }
  res.writeHead(404).end('This route is not part of the local pilot.');
});
server.listen(port,'127.0.0.1',()=>console.log('PILOT http://127.0.0.1:'+port+first));
