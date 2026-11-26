// Development preview only. The shared HTML does not require a server.
const http=require('node:http'),fs=require('node:fs'),path=require('node:path');
const root=__dirname,port=Number(process.argv[2]||8766);
const mime={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json','.jpg':'image/jpeg'};
http.createServer((req,res)=>{
  let route;try{route=decodeURIComponent(new URL(req.url,'http://localhost').pathname);}catch{res.writeHead(400);res.end();return;}
  if(route==='/')route='/index.html';
  const filename=path.resolve(root,'.'+route);
  if(!filename.startsWith(root+path.sep)){res.writeHead(403);res.end();return;}
  fs.stat(filename,(err,stat)=>{
    if(err||!stat.isFile()){res.writeHead(404);res.end('Not found');return;}
    res.writeHead(200,{'Content-Type':mime[path.extname(filename)]||'application/octet-stream','Cache-Control':'no-store'});
    fs.createReadStream(filename).pipe(res);
  });
}).listen(port,'127.0.0.1',()=>console.log(`Lab preview: http://127.0.0.1:${port}/`));
